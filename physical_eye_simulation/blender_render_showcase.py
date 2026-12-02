"""Render a display-only video of a scenario.blend: the MRI eye, shaded and lit
like the IR camera sees it, moving along a smooth gaze path.

This is for looking at, not for scoring. The analysis frames stay flat
(emission materials, dark pupil on a light eye) so the ellipse fit is
untouched; this script only changes a copy of the scene in memory.

Run with Blender headless::

    Blender -b outputs/.../scenario.blend --python \\
      physical_eye_simulation/blender_render_showcase.py -- \\
      --frames 360 --yaw-amp 50 --pitch-amp 35      # -> showcase.mp4 next to the .blend
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bmesh
import bpy

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="showcase.mp4",
                   help="output video, relative to the .blend folder (H.264 .mp4)")
    p.add_argument("--frames", type=int, default=360)
    p.add_argument("--yaw-amp", type=float, default=50.0, help="degrees")
    p.add_argument("--pitch-amp", type=float, default=35.0, help="degrees")
    p.add_argument("--led-offset-mm", type=float, default=4.0,
                   help="horizontal offset of each IR LED from the camera")
    p.add_argument("--led-energy", type=float, default=0.012, help="watts per LED")
    p.add_argument("--smooth", action="store_true", default=True,
                   help="voxel-remesh + smooth the MRI surface for display (default on)")
    p.add_argument("--no-smooth", dest="smooth", action="store_false")
    return p.parse_args(argv)


def _yaw_pitch_quat(yaw_deg: float, pitch_deg: float):
    # Same convention as the scene builder (rotation applied to the pivot).
    from physical_eye_simulation.blender_build_scenario import _yaw_pitch_quat as q

    return q(yaw_deg, pitch_deg)


def _shaded_material():
    mat = bpy.data.materials.new("eye_showcase")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.55, 0.52, 0.48, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.25
    return mat


def _prepare_mesh(obj, smooth: bool) -> None:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    if smooth:
        rm = obj.modifiers.new("display_remesh", "REMESH")
        rm.mode = "VOXEL"
        rm.voxel_size = 0.00012  # metres (0.12 mm)
        sm = obj.modifiers.new("display_smooth", "CORRECTIVE_SMOOTH")
        sm.iterations = 15
        sm.smooth_type = "LENGTH_WEIGHTED"
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.clear()
    obj.data.materials.append(_shaded_material())
    obj.hide_render = False


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv or sys.argv)
    scene = bpy.context.scene
    blend = Path(bpy.data.filepath).resolve()
    out_file = blend.parent / args.out

    scene.view_settings.view_transform = "Standard"
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.01, 0.01, 0.01, 1)

    for obj in bpy.data.objects:
        if obj.type == "MESH" and "pupil" not in obj.name.lower():
            _prepare_mesh(obj, args.smooth)
        elif "pupil" in obj.name.lower():
            obj.hide_render = False

    # Two IR LEDs beside the camera (camera at the origin, looking +Z).
    off = args.led_offset_mm * 0.001
    for dx in (-off, off):
        light = bpy.data.lights.new("IR_LED", "POINT")
        light.energy = args.led_energy
        light.shadow_soft_size = 0.0003
        led = bpy.data.objects.new("IR_LED", light)
        led.location = (dx, 0.002, 0.0)
        scene.collection.objects.link(led)

    pivot = bpy.data.objects["Pivot"]
    pivot.animation_data_clear()
    pivot.rotation_mode = "QUATERNION"
    n = max(int(args.frames), 2)
    scene.frame_start, scene.frame_end = 0, n - 1
    for i in range(n):
        t = 2.0 * math.pi * i / n
        yaw = args.yaw_amp * math.sin(t)
        pitch = args.pitch_amp * math.sin(2.0 * t + math.pi / 4.0)
        pivot.rotation_quaternion = _yaw_pitch_quat(yaw, pitch)
        pivot.keyframe_insert(data_path="rotation_quaternion", frame=i)

    from physical_eye_simulation.blender_render_frames import set_preview_video

    set_preview_video(scene, out_file)
    print(f"Rendering {n} showcase frames → {out_file}")
    bpy.ops.render.render(animation=True)
    print("Done.")


if __name__ == "__main__":
    main()
