import json
import os
import subprocess

BLENDER_URL = "https://download.blender.org/release/Blender5.3/blender-5.3.1-linux-x64.tar.xz"
BLENDER_BIN = "/tmp/blender/blender"

if not os.path.exists(BLENDER_BIN):
    print("Downloading Blender 5.3.1...")
    os.makedirs("/tmp/blender", exist_ok=True)
    subprocess.run(
        f"wget -q {BLENDER_URL} -O /tmp/blender.tar.xz && "
        f"tar -xf /tmp/blender.tar.xz -C /tmp/blender --strip-components=1",
        shell=True, check=True
    )

BUILD_SCRIPT = r'''
import json, math, os, subprocess
import bpy
from mathutils import Vector

def find_file_ci(folder, stem, exts=(".fbx", ".glb", ".gltf", ".hdr", ".mp3", ".wav")):
    if not os.path.isdir(folder):
        return None
    stem_l = stem.lower()
    for f in os.listdir(folder):
        name, ext = os.path.splitext(f)
        if name.lower() == stem_l and ext.lower() in exts:
            return os.path.join(folder, f)
    return None

ASSETS_ROOT = "/kaggle/input/stickverse-assets"
# Support nested stickverse_assets folder if Kaggle kept the wrapper directory
if not os.path.isdir(os.path.join(ASSETS_ROOT, "characters")):
    for sub in os.listdir(ASSETS_ROOT):
        cand = os.path.join(ASSETS_ROOT, sub)
        if os.path.isdir(os.path.join(cand, "characters")):
            ASSETS_ROOT = cand
            break

DAILY_ROOT = "/kaggle/input/stickverse-daily-input"
HDR_DIR = os.path.join(ASSETS_ROOT, "hdr")
CHAR_DIR = os.path.join(ASSETS_ROOT, "characters")
PROP_DIR = os.path.join(ASSETS_ROOT, "props")
SFX_DIR = os.path.join(ASSETS_ROOT, "sfx")

with open(os.path.join(DAILY_ROOT, "film.json"), "r", encoding="utf-8") as f:
    film = json.load(f)

vo_path = os.path.join(DAILY_ROOT, "vo.mp3")
res = subprocess.run(
    ["ffprobe", "-v", "error", "-show_entries", "format=duration",
     "-of", "default=noprint_wrappers=1:nokey=1", vo_path],
    capture_output=True, text=True
)
total_sec = float(res.stdout.strip()) if res.stdout.strip() else 25.0
fps = 30
total_frames = int(total_sec * fps)
beats = film.get("beats", [])
n_beats = max(1, len(beats))
beat_len = total_frames // n_beats

# --- Clean Scene & Studio Render Settings ---
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = 1080
scene.render.resolution_y = 1920
scene.render.resolution_percentage = 100
scene.render.fps = fps
scene.frame_start = 1
scene.frame_end = total_frames

# Color Management (AgX cinematic look)
try:
    scene.view_settings.view_transform = 'AgX'
except Exception:
    pass
scene.view_settings.exposure = 0.0
scene.render.use_motion_blur = True

# --- World HDRI Lighting ---
world = bpy.data.worlds.new("StudioWorld")
scene.world = world
world.use_nodes = True
wnodes = world.node_tree.nodes
wlinks = world.node_tree.links
wnodes.clear()
bg = wnodes.new("ShaderNodeBackground")
bg.inputs["Color"].default_value = (0.04, 0.14, 0.18, 1.0)
bg.inputs["Strength"].default_value = 0.85
out = wnodes.new("ShaderNodeOutputWorld")
hdr_path = find_file_ci(HDR_DIR, "studio", (".hdr", ".exr"))
if hdr_path:
    env = wnodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(hdr_path)
    wlinks.new(env.outputs["Color"], bg.inputs["Color"])
wlinks.new(bg.outputs["Background"], out.inputs["Surface"])

# --- Studio Floor & Key/Rim Lights ---
bpy.ops.mesh.primitive_plane_add(size=24, location=(0, 0, 0))
floor = bpy.context.active_object
fmat = bpy.data.materials.new("StudioFloor")
fmat.use_nodes = True
bsdf = fmat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.05, 0.22, 0.26, 1.0)
bsdf.inputs["Roughness"].default_value = 0.25
floor.data.materials.append(fmat)

bpy.ops.object.light_add(type='AREA', location=(3.5, -3.5, 4.5))
key = bpy.context.active_object
key.data.energy = 450
key.data.size = 3.0
key.rotation_euler = (math.radians(52), 0, math.radians(45))

bpy.ops.object.light_add(type='AREA', location=(-3.2, 2.5, 3.2))
rim = bpy.context.active_object
rim.data.energy = 280
rim.data.color = (0.4, 0.85, 1.0)
rim.data.size = 2.0
rim.rotation_euler = (math.radians(-60), 0, math.radians(-140))

# --- Camera with Depth of Field ---
bpy.ops.object.camera_add(location=(0, -4.6, 1.45), rotation=(math.radians(82), 0, 0))
cam = bpy.context.active_object
cam.data.lens = 42
cam.data.dof.use_dof = True
cam.data.dof.focus_distance = 4.6
cam.data.dof.aperture_fstop = 4.0
scene.camera = cam

# --- Import Base Mixamo Character (Idle.fbx With Skin) ---
idle_fbx = find_file_ci(CHAR_DIR, "idle", (".fbx",))
char_arm = None
if idle_fbx:
    bpy.ops.import_scene.fbx(filepath=idle_fbx)
    for obj in bpy.context.selected_objects:
        if obj.type == 'ARMATURE':
            char_arm = obj
            char_arm.location = (-0.55, 0, 0)
            char_arm.scale = (1.0, 1.0, 1.0)
            break

# Helper to load prop cleanly & scale to ~1.2m max dimension
def load_prop(prop_name, start_f, end_f):
    p_path = find_file_ci(PROP_DIR, prop_name, (".glb", ".gltf", ".fbx"))
    if not p_path:
        return
    before = set(bpy.data.objects)
    if p_path.lower().endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=p_path)
    else:
        bpy.ops.import_scene.gltf(filepath=p_path)
    new_objs = [o for o in bpy.data.objects if o not in before]
    parent = bpy.data.objects.new(f"Prop_{prop_name}", None)
    bpy.context.collection.objects.link(parent)
    parent.location = (0.75, 0.1, 1.25)
    for o in new_objs:
        if o.parent is None:
            o.parent = parent
    # Keyframe visibility & slow studio spin
    for f, vis in [(1, True), (start_f - 1, True), (start_f, False), (end_f, False), (end_f + 1, True)]:
        if 1 <= f <= total_frames:
            parent.hide_render = vis
            parent.keyframe_insert(data_path="hide_render", frame=f)
    parent.rotation_euler = (0, 0, 0)
    parent.keyframe_insert(data_path="rotation_euler", frame=start_f)
    parent.rotation_euler = (0, 0, math.radians(160))
    parent.keyframe_insert(data_path="rotation_euler", frame=end_f)

# Helper to create floating 3D callout text
def add_label(text, start_f, end_f):
    if not text:
        return
    bpy.ops.object.text_add(location=(0.75, -0.1, 2.25), rotation=(math.radians(90), 0, 0))
    t = bpy.context.active_object
    t.data.body = text.upper()
    t.data.align_x = 'CENTER'
    t.data.size = 0.24
    t.data.extrude = 0.03
    mat = bpy.data.materials.new(f"LabelMat_{start_f}")
    mat.use_nodes = True
    bsdf_t = mat.node_tree.nodes["Principled BSDF"]
    bsdf_t.inputs["Base Color"].default_value = (1.0, 0.85, 0.1, 1.0)
    bsdf_t.inputs["Emission Color"].default_value = (1.0, 0.85, 0.1, 1.0)
    bsdf_t.inputs["Emission Strength"].default_value = 1.8
    t.data.materials.append(mat)
    for f, vis in [(1, True), (start_f - 1, True), (start_f, False), (end_f, False), (end_f + 1, True)]:
        if 1 <= f <= total_frames:
            t.hide_render = vis
            t.keyframe_insert(data_path="hide_render", frame=f)

# --- Assemble Beats (Props, 3D Labels, Camera Cuts) ---
cam_presets = {
    "wide":      ((0.0, -5.0, 1.5),  (83, 0, 0)),
    "close_up":  ((0.35, -3.2, 1.45), (84, 0, 6)),
    "whip_pan":  ((-0.9, -4.1, 1.45), (83, 0, -14)),
    "orbit":     ((1.1, -4.2, 1.65), (79, 0, 16)),
    "low_angle": ((0.0, -3.8, 0.85), (94, 0, 0)),
}

for i, b in enumerate(beats):
    sf = i * beat_len + 1
    ef = total_frames if i == n_beats - 1 else (i + 1) * beat_len
    load_prop(b.get("prop", "brain"), sf, ef)
    add_label(b.get("label", ""), sf, ef)

    loc, rot = cam_presets.get(b.get("camera", "wide"), cam_presets["wide"])
    cam.location = loc
    cam.rotation_euler = tuple(math.radians(a) for a in rot)
    cam.keyframe_insert(data_path="location", frame=sf)
    cam.keyframe_insert(data_path="rotation_euler", frame=sf)
    # Gentle push-in across each beat
    cam.location = (loc[0], loc[1] + 0.35, loc[2])
    cam.keyframe_insert(data_path="location", frame=ef)

# --- Render Video Frames to Raw MP4 ---
raw_video = "/tmp/raw_render.mp4"
scene.render.image_settings.file_format = 'FFMPEG'
scene.render.ffmpeg.format = 'MPEG4'
scene.render.ffmpeg.codec = 'H264'
scene.render.ffmpeg.constant_rate_crf = 'HIGH'
scene.render.filepath = raw_video
bpy.ops.render.render(animation=True)

# --- Mix Audio (VO + BGM + SFX) with FFmpeg ---
bgm_path = find_file_ci(SFX_DIR, "bgm", (".mp3", ".wav"))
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
        s_path = find_file_ci(SFX_DIR, sfx_name, (".mp3", ".wav"))
        if s_path:
            delay_ms = int((i * beat_len / fps) * 1000)
            inputs += ["-i", s_path]
            filter_parts.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms},volume=0.55[s{i}]")
            mix_labels.append(f"[s{i}]")
            idx += 1

amix = f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first[aout]"
filter_parts.append(amix)

cmd = ["ffmpeg", "-y"] + inputs + [
    "-filter_complex", ";".join(filter_parts),
    "-map", "0:v", "-map", "[aout]",
    "-c:v", "copy", "-c:a", "aac", "-shortest", final_mp4
]
subprocess.run(cmd, check=True)
print(f"Done! Saved {final_mp4}")
'''

with open("/tmp/build_scene.py", "w", encoding="utf-8") as f:
    f.write(BUILD_SCRIPT)

subprocess.run([BLENDER_BIN, "--background", "--python", "/tmp/build_scene.py"], check=True)
