import json
import os
import subprocess
import sys

# Install latest diffusers with ZImagePipeline support
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q",
     "git+https://github.com/huggingface/diffusers.git",
     "transformers", "accelerate", "safetensors", "huggingface_hub"],
    check=True
)

import torch
from diffusers import ZImagePipeline

def find_file_ci(folder, stem, exts=(".mp3", ".wav")):
    if not os.path.isdir(folder):
        return None
    stem_l = stem.lower()
    for f in os.listdir(folder):
        name, ext = os.path.splitext(f)
        if name.lower() == stem_l and ext.lower() in exts:
            return os.path.join(folder, f)
    return None

# Locate datasets
ASSETS_ROOT = "/kaggle/input/stickverse-assets"
if not os.path.isdir(os.path.join(ASSETS_ROOT, "sfx")) and os.path.isdir(ASSETS_ROOT):
    for sub in os.listdir(ASSETS_ROOT):
        cand = os.path.join(ASSETS_ROOT, sub)
        if os.path.isdir(os.path.join(cand, "sfx")):
            ASSETS_ROOT = cand
            break

SFX_DIR = os.path.join(ASSETS_ROOT, "sfx")
DAILY_ROOT = "/kaggle/input/stickverse-daily-input"

with open(os.path.join(DAILY_ROOT, "film.json"), "r", encoding="utf-8") as f:
    film = json.load(f)

vo_path = os.path.join(DAILY_ROOT, "vo.mp3")
res = subprocess.run(
    ["ffprobe", "-v", "error", "-show_entries", "format=duration",
     "-of", "default=noprint_wrappers=1:nokey=1", vo_path],
    capture_output=True, text=True
)
total_sec = float(res.stdout.strip()) if res.stdout.strip() else 28.0
beats = film.get("beats", [])
n_beats = max(1, len(beats))
beat_dur = total_sec / n_beats
fps = 30
frames_per_beat = int(round(beat_dur * fps))

print(f"Loading Z-Image-Turbo on T4 GPU for {n_beats} beats ({total_sec:.1f}s total)...")
pipe = ZImagePipeline.from_pretrained(
    "Tongyi-MAI/Z-Image-Turbo",
    torch_dtype=torch.bfloat16,
)
pipe.enable_model_cpu_offload()

os.makedirs("/tmp/frames", exist_ok=True)
clip_paths = []

for i, b in enumerate(beats):
    prompt = b.get("image_prompt", b.get("narration", ""))
    img_path = f"/tmp/frames/beat_{i:02d}.png"
    print(f"Generating beat {i+1}/{n_beats}: {prompt[:80]}...")

    image = pipe(
        prompt=prompt,
        height=1344,
        width=768,
        num_inference_steps=9,
        guidance_scale=0.0,
        generator=torch.Generator("cpu").manual_seed(42 + i),
    ).images[0]
    image.save(img_path)

    # Smooth Ken Burns motion -> 1080x1920 vertical clip
    motion = b.get("motion", "zoom_in")
    if motion == "zoom_out":
        zp = f"zoompan=z='if(eq(on,1),1.15,max(1.0,zoom-0.0012))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames_per_beat}:s=1080x1920:fps={fps}"
    elif motion == "pan_left":
        zp = f"zoompan=z='1.12':x='max(0,(iw-iw/zoom)*(1-on/{frames_per_beat}))':y='ih/2-(ih/zoom/2)':d={frames_per_beat}:s=1080x1920:fps={fps}"
    elif motion == "pan_right":
        zp = f"zoompan=z='1.12':x='min(iw-iw/zoom,(iw-iw/zoom)*(on/{frames_per_beat}))':y='ih/2-(ih/zoom/2)':d={frames_per_beat}:s=1080x1920:fps={fps}"
    else:  # zoom_in
        zp = f"zoompan=z='min(zoom+0.0012,1.15)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames_per_beat}:s=1080x1920:fps={fps}"

    clip_path = f"/tmp/frames/clip_{i:02d}.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loop", "1", "-i", img_path,
        "-vf", f"scale=1200:-1,{zp},format=yuv420p",
        "-t", f"{beat_dur:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        clip_path
    ], check=True)
    clip_paths.append(clip_path)

# Concatenate all beat clips
concat_list = "/tmp/frames/concat.txt"
with open(concat_list, "w", encoding="utf-8") as f:
    for c in clip_paths:
        f.write(f"file '{c}'\n")

raw_video = "/tmp/raw_ai_video.mp4"
subprocess.run([
    "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list,
    "-c", "copy", raw_video
], check=True)

# Mix VO + BGM + per-beat SFX
bgm_path = find_file_ci(SFX_DIR, "bgm")
final_mp4 = "/kaggle/working/output.mp4"

inputs = ["-i", raw_video, "-i", vo_path]
filter_parts = ["[1:a]volume=1.0[vo]"]
mix_labels = ["[vo]"]
idx = 2

if bgm_path:
    inputs += ["-stream_loop", "-1", "-i", bgm_path]
    filter_parts.append(f"[{idx}:a]volume=0.14[bgm]")
    mix_labels.append("[bgm]")
    idx += 1

for i, b in enumerate(beats):
    sfx_name = b.get("sfx", "none")
    if sfx_name and sfx_name != "none":
        s_path = find_file_ci(SFX_DIR, sfx_name)
        if s_path:
            delay_ms = int(i * beat_dur * 1000)
            inputs += ["-i", s_path]
            filter_parts.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms},volume=0.55[s{i}]")
            mix_labels.append(f"[s{i}]")
            idx += 1

filter_parts.append(f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first[aout]")

subprocess.run(
    ["ffmpeg", "-y"] + inputs + [
        "-filter_complex", ";".join(filter_parts),
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-shortest", final_mp4
    ],
    check=True
)

print(f"Done! Saved {final_mp4}")
