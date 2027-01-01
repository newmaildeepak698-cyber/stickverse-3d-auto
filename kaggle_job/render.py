import gc
import json
import os
import subprocess
from pathlib import Path
import torch
from PIL import Image
from diffusers import (
    StableDiffusionXLPipeline,
    EulerAncestralDiscreteScheduler,
    LTXImageToVideoPipeline,
)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

INPUT_DIR = Path("/kaggle/input/stickverse-daily-input")
ASSETS_DIR = Path("/kaggle/input/stickverse-assets")
WORK_DIR = Path("/kaggle/working")
FRAMES_DIR = WORK_DIR / "frames"
CLIPS_DIR = WORK_DIR / "clips"

FRAMES_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

NEGATIVE_PROMPT = (
    "comic, manga, panel, comic strip, split screen, multiple views, border, frame, "
    "anime, 3d render, photorealistic, photo, blurry, lowres, text, watermark, speech bubble, logo"
)

def get_audio_duration(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ]).decode().strip()
    return float(out)

def make_ass(beats, shot_dur, ass_path):
    def fmt(sec):
        h = int(sec // 3600)
        m = int((sec % 3600) // 60)
        s = int(sec % 60)
        cs = int((sec - int(sec)) * 100)
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

    # PlayRes 1080x1920 -> 70.3% height = y=1350 (MarginV=570 from bottom)
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,68,&H00FFFFFF,&H000000FF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,8,2,2,40,40,570,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    t = 0.0
    for b in beats:
        text = b.get("narration", "").strip().replace("\n", " ")
        if text:
            lines.append(f"Dialogue: 0,{fmt(t)},{fmt(t + shot_dur)},Default,,0,0,0,,{text}")
        t += shot_dur
    ass_path.write_text("\n".join(lines), encoding="utf-8")

def main():
    film = json.loads((INPUT_DIR / "film.json").read_text(encoding="utf-8"))
    vo_path = INPUT_DIR / "vo.mp3"
    beats = film["beats"]
    n_beats = len(beats)

    total_sec = get_audio_duration(vo_path)
    shot_dur = max(0.9, total_sec / n_beats)

    # ── PHASE 1: Generate clean full-frame 2D keyframes with SDXL ──
    print(f"[Phase 1] Loading Animagine XL 3.1 for {n_beats} keyframes...")
    img_pipe = StableDiffusionXLPipeline.from_pretrained(
        "cagliostrolab/animagine-xl-3.1",
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    img_pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(img_pipe.scheduler.config)
    img_pipe.to("cuda")
    if hasattr(img_pipe, "enable_vae_tiling"):
        img_pipe.enable_vae_tiling()

    for i, b in enumerate(beats):
        img_path = FRAMES_DIR / f"shot_{i:03d}.png"
        prompt = (
            f"single full frame, flat 2d cartoon illustration, hand-drawn ink stickman, "
            f"bold black outlines, simple cel shading, {b['image_prompt']}"
        )
        print(f"  [{i+1}/{n_beats}] Keyframe: {b.get('narration', '')}")
        img = img_pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            width=512,
            height=896,
            num_inference_steps=18,
            guidance_scale=6.5,
            generator=torch.Generator("cuda").manual_seed(42 + i),
        ).images[0]
        img.save(img_path)

    # Free ALL VRAM before loading LTX-Video
    del img_pipe
    gc.collect()
    torch.cuda.empty_cache()
    print("[Phase 1] Unloaded SDXL. VRAM cleared.")

    # ── PHASE 2: Animate every keyframe with LTX-Video (2B) on T4 ──
    print(f"[Phase 2] Loading Lightricks/LTX-Video (I2V) on T4...")
    vid_pipe = LTXImageToVideoPipeline.from_pretrained(
        "Lightricks/LTX-Video",
        torch_dtype=torch.bfloat16,
    )
    vid_pipe.enable_sequential_cpu_offload()
    if hasattr(vid_pipe, "vae") and hasattr(vid_pipe.vae, "enable_tiling"):
        vid_pipe.vae.enable_tiling()

    num_frames = 33  # must be (8*k + 1); 33 frames @ 24fps ≈ 1.37s
    for i, b in enumerate(beats):
        img_path = FRAMES_DIR / f"shot_{i:03d}.png"
        raw_clip = CLIPS_DIR / f"raw_{i:03d}.mp4"
        final_clip = CLIPS_DIR / f"clip_{i:03d}.mp4"
        motion_prompt = (
            f"2d hand-drawn cartoon animation, smooth expressive movement, blinking eyes, "
            f"subtle body motion, {b['image_prompt']}"
        )
        print(f"  [{i+1}/{n_beats}] Animating with LTX-Video: {b.get('narration', '')}")
        init_img = Image.open(img_path).convert("RGB").resize((512, 896))

        video_frames = vid_pipe(
            image=init_img,
            prompt=motion_prompt,
            negative_prompt=NEGATIVE_PROMPT,
            width=512,
            height=896,
            num_frames=num_frames,
            num_inference_steps=20,
            guidance_scale=3.0,
            generator=torch.Generator("cpu").manual_seed(100 + i),
        ).frames[0]

        # Save raw frames via FFmpeg at 24fps, then scale to 1080x1920 @ 30fps and trim to shot_dur
        frame_dir = WORK_DIR / f"tmp_f_{i:03d}"
        frame_dir.mkdir(exist_ok=True)
        for fi, frame in enumerate(video_frames):
            frame.save(frame_dir / f"{fi:04d}.png")

        subprocess.run([
            "ffmpeg", "-y", "-framerate", "24", "-i", str(frame_dir / "%04d.png"),
            "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30",
            "-t", f"{shot_dur:.3f}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast",
            str(final_clip)
        ], check=True)

        # Clean temp frames to save disk
        for f in frame_dir.glob("*.png"):
            f.unlink()
        frame_dir.rmdir()
        del video_frames
        gc.collect()
        torch.cuda.empty_cache()

    # ── PHASE 3: Concat + Burn-in .ass Captions + Audio ──
    concat_file = WORK_DIR / "concat.txt"
    concat_file.write_text(
        "\n".join(f"file '{CLIPS_DIR / f'clip_{i:03d}.mp4'}'" for i in range(n_beats)),
        encoding="utf-8"
    )
    silent_video = WORK_DIR / "silent.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
        "-c", "copy", str(silent_video)
    ], check=True)

    ass_path = WORK_DIR / "captions.ass"
    make_ass(beats, shot_dur, ass_path)

    bgm_path = ASSETS_DIR / "bgm.mp3"
    output_mp4 = WORK_DIR / "output.mp4"

    if bgm_path.exists():
        subprocess.run([
            "ffmpeg", "-y", "-i", str(silent_video), "-i", str(vo_path), "-stream_loop", "-1", "-i", str(bgm_path),
            "-filter_complex",
            f"[0:v]ass={ass_path}[v];[2:a]volume=0.20[bgm];[1:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(output_mp4)
        ], check=True)
    else:
        subprocess.run([
            "ffmpeg", "-y", "-i", str(silent_video), "-i", str(vo_path),
            "-vf", f"ass={ass_path}",
            "-map", "0:v", "-map", "1:a",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(output_mp4)
        ], check=True)

    print(f"Done! Saved animated Short with captions to {output_mp4}")

if __name__ == "__main__":
    main()
