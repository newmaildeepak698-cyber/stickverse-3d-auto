import os
import subprocess

BLENDER_VER = "5.3.1"
BLENDER_URL = f"https://download.blender.org/release/Blender5.3/blender-{BLENDER_VER}-linux-x64.tar.xz"
BLENDER_DIR = f"/tmp/blender-{BLENDER_VER}-linux-x64"
BLENDER_BIN = f"{BLENDER_DIR}/blender"

# 1. Download & unpack Blender headless (only takes ~15 seconds on Kaggle)
if not os.path.exists(BLENDER_BIN):
    print("Downloading Blender...")
    subprocess.run(["wget", "-q", "-O", "/tmp/blender.tar.xz", BLENDER_URL], check=True)
    subprocess.run(["tar", "-xf", "/tmp/blender.tar.xz", "-C", "/tmp"], check=True)

# 2. Write the internal Blender Python scene script
scene_script = r"""
import bpy
import math

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# Render settings: 9:16 vertical, 30 fps, EEVEE studio look
scene.render.engine = 'BLENDER_EEVEE_NEXT'
scene.render.resolution_x = 1080
scene.render.resolution_y = 1920
scene.render.fps = 30
scene.frame_start = 1
scene.frame_end = 150  # 5-second test render first

scene.render.image_settings.file_format = 'FFMPEG'
scene.render.ffmpeg.format = 'MPEG4'
scene.render.ffmpeg.codec = 'H264'
scene.render.ffmpeg.constant_rate_factor = 'HIGH'
scene.render.filepath = '/kaggle/working/output.mp4'

# Studio teal backdrop
world = bpy.data.worlds.new("StudioWorld")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
bg.inputs[0].default_value = (0.08, 0.36, 0.45, 1.0)
bg.inputs[1].default_value = 1.1

# Floor
bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0))
floor = bpy.context.active_object
floor_mat = bpy.data.materials.new("FloorMat")
floor_mat.use_nodes = True
floor_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.06, 0.28, 0.36, 1.0)
floor_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.65
floor.data.materials.append(floor_mat)

# Key light
bpy.ops.object.light_add(type='AREA', location=(3.5, -3.5, 5.5))
key = bpy.context.active_object
key.data.energy = 600
key.data.size = 3.0

# Hero object (replace with Mixamo GLB later)
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.8, location=(0, 0, 1.2))
hero = bpy.context.active_object
hero_mat = bpy.data.materials.new("HeroMat")
hero_mat.use_nodes = True
hero_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.84, 0.15, 0.24, 1.0)
hero_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.2
hero.data.materials.append(hero_mat)

# Animate hero bobbing
for f in (1, 75, 150):
    z = 1.2 + (0.25 if f == 75 else 0.0)
    hero.location.z = z
    hero.keyframe_insert(data_path="location", frame=f)

# Camera with gentle push-in
bpy.ops.object.camera_add(location=(0, -6.5, 2.0), rotation=(math.radians(82), 0, 0))
cam = bpy.context.active_object
cam.data.lens = 50
scene.camera = cam

cam.location.y = -6.5
cam.keyframe_insert(data_path="location", frame=1)
cam.location.y = -4.8
cam.keyframe_insert(data_path="location", frame=150)

bpy.ops.render.render(animation=True)
"""

with open("/tmp/build_scene.py", "w") as f:
    f.write(scene_script)

# 3. Run Blender headless
subprocess.run([BLENDER_BIN, "--background", "--python", "/tmp/build_scene.py"], check=True)
print("Done! Saved /kaggle/working/output.mp4")
