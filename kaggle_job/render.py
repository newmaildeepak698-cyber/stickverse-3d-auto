import gc
import json
import os
import subprocess
from pathlib import Path
import torch
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

INPUT_DIR = Path("/kaggle/input/stickverse-daily-input")
ASSETS_DIR = Path("/kaggle/input/stickverse-assets")
WORK_DIR = Path("/kaggle/working")
FRAMES_DIR = WORK_DIR / "frames"
CLIPS_DIR = WORK_DIR / "clips"

FRAMES_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

NEGATIVE_PROMPT = (
    "3d render, photorealistic, realistic skin, photo, photography, blurry, lowres, "
    "bad anatomy, bad hands, extra digits, text, watermark, speech bubble, logo, nsfw"
)

def get_audio_duration(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ]).decode().strip()
    return float(out)

def make_srt(beats, shot_dur, srt_path):
    def fmt(sec):
        h = int(sec // 3600)
        m = int((sec % 3600) // 60)
        s = int(sec % 60)
        ms = int((sec - int(sec)) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    lines = []
    t = 0.0
    for i, b in enumerate(beats, 1):
        text = b.get("narration", "").strip()
        if text:
            lines.append(f"{i}\n{fmt(t)} --> {fmt(t + shot_dur)}\n{text}\n")
        t += shot_dur
    srt_path.write_text("\n".join(lines), encoding="utf-8")

def main():
    film = json.loads((INPUT_DIR / "film.json").read_text(encoding="utf-8"))
    vo_path = INPUT_DIR / "vo.mp3"
    beats = film["beats"]
    n_beats = len(beats)

    total_sec = get_audio_duration(vo_path)
    shot_dur = max(0.8, total_sec / n_beats)
    fps = 30
    frames_per_shot = max(1, int(round(shot_dur * fps)))

    print(f"Loading Animagine XL 3.1 (SDXL fp16) on T4 for {n_beats} shots ({total_sec:.1f}s total)...")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "cagliostrolab/animagine-xl-3.1",
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.to("cuda")
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()

    for i, b in enumerate(beats):
        img_path = FRAMES_DIR / f"shot_{i:03d}.png"
        prompt = f"masterpiece, best quality, very aesthetic, {b['image_prompt']}"
        print(f"[{i+1}/{n_beats}] Generating: {b['narration']}")

        img = pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            width=832,
            height=1216,
            num_inference_steps=20,
            guidance_scale=7.0,
            generator=torch.Generator("cuda").manual_seed(42 + i),
        ).images[0]
        img.save(img_path)
        del img
        gc.collect()
        torch.cuda.empty_cache()

        motion = b.get("motion", "zoom_in")
        if motion == "zoom_out":
            zp = "z='if(lte(zoom,1.0),1.12,max(1.001,zoom-0.002))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        elif motion == "pan_left":
            zp = f"z='1.10':x='max(0,(iw-iw/zoom)*(1-on/{frames_per_shot}))':y='ih/2-(ih/zoom/2)'"
        elif motion == "pan_right":
            zp = f"z='1.10':x='min(iw-iw/zoom,(iw-iw/zoom)*(on/{frames_per_shot}))':y='ih/2-(ih/zoom/2)'"
        else:
            zp = "z='min(zoom+0.002,1.12)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"

        vf = f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,zoompan={zp}:d={frames_per_shot}:s=1080x1920:fps={fps}"
        clip_path = CLIPS_DIR / f"clip_{i:03d}.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-loop", "1", "-i", str(img_path),
            "-vf", vf, "-t", f"{shot_dur:.3f}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast",
            str(clip_path)
        ], check=True)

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

    # Captions per SKILL_2.md: White bold sans, thick black stroke, centered at 70.3% height
    srt_path = WORK_DIR / "captions.srt"
    make_srt(beats, shot_dur, srt_path)
    style = "FontName=DejaVu Sans,FontSize=22,Bold=1,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=3,Shadow=1,Alignment=2,MarginV=570"

    bgm_path = ASSETS_DIR / "bgm.mp3"
    output_mp4 = WORK_DIR / "output.mp4"

    if bgm_path.exists():
        subprocess.run([
            "ffmpeg", "-y", "-i", str(silent_video), "-i", str(vo_path), "-stream_loop", "-1", "-i", str(bgm_path),
            "-filter_complex",
            f"[0:v]subtitles={srt_path}:force_style='{style}'[v];[2:a]volume=0.20[bgm];[1:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(output_mp4)
        ], check=True)
    else:
        subprocess.run([
            "ffmpeg", "-y", "-i", str(silent_video), "-i", str(vo_path),
            "-vf", f"subtitles={srt_path}:force_style='{style}'",
            "-map", "0:v", "-map", "1:a",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(output_mp4)
        ], check=True)

    print(f"Done! Saved final Short to {output_mp4}")

if __name__ == "__main__":
    main()
