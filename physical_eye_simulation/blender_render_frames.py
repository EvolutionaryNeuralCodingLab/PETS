"""Render all frames of a scenario.blend (mesh + pupil, or pupil-only).

By default the frames go into one **lossless video** (FFV1 in Matroska,
``<out-subdir>.mkv`` next to the .blend): every pixel is kept exactly, so the
sub-pixel pupil fit is unaffected, at a small fraction of the disk space of a
PNG per frame. ``--png`` restores the old numbered-PNG folder.

Usage::

    Blender -b outputs/.../scenario.blend --python \\
      physical_eye_simulation/blender_render_frames.py -- \\
      --out-subdir frames_mesh --show-mesh
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy


def _parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    p = argparse.ArgumentParser()
    p.add_argument("--out-subdir", default="frames_mesh")
    p.add_argument(
        "--show-mesh",
        action="store_true",
        help="Include the eye mesh in the render (default: hide mesh).",
    )
    p.add_argument("--png", action="store_true", help="Write numbered PNGs instead of a video.")
    return p.parse_args(argv)


def set_lossless_video(scene, out_file: Path) -> None:
    """Configure ``scene`` to render one FFV1 (lossless) .mkv at ``out_file``."""
    settings = scene.render.image_settings
    if hasattr(settings, "media_type"):  # Blender 4.5+
        settings.media_type = "VIDEO"
    settings.file_format = "FFMPEG"
    settings.color_mode = "RGB"
    ff = scene.render.ffmpeg
    ff.format = "MKV"
    ff.codec = "FFV1"
    # Blender dithers by default (random +-1 level per pixel against banding);
    # it is pure noise for analysis frames and makes them incompressible.
    scene.render.dither_intensity = 0.0
    scene.render.use_file_extension = False
    scene.render.filepath = str(out_file)


def set_preview_video(scene, out_file: Path) -> None:
    """Configure ``scene`` to render one high-quality H.264 .mp4 (for viewing)."""
    settings = scene.render.image_settings
    if hasattr(settings, "media_type"):
        settings.media_type = "VIDEO"
    settings.file_format = "FFMPEG"
    settings.color_mode = "RGB"
    ff = scene.render.ffmpeg
    ff.format = "MPEG4"
    ff.codec = "H264"
    ff.constant_rate_factor = "HIGH"
    ff.ffmpeg_preset = "GOOD"
    scene.render.fps = 30
    scene.render.use_file_extension = False
    scene.render.filepath = str(out_file)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv or sys.argv)
    scene = bpy.context.scene
    blend = Path(bpy.data.filepath).resolve()

    for obj in bpy.data.objects:
        name = obj.name.lower()
        if "pupil" in name:
            obj.hide_render = False
        elif "mesh" in name:
            obj.hide_render = not args.show_mesh

    if args.png:
        out = blend.parent / args.out_subdir
        out.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(out / "frame_")
        scene.render.use_file_extension = True
        if hasattr(scene.render.image_settings, "media_type"):
            scene.render.image_settings.media_type = "IMAGE"
        scene.render.image_settings.file_format = "PNG"
    else:
        out = blend.parent / f"{args.out_subdir}.mkv"
        set_lossless_video(scene, out)
    print(
        f"Rendering frames {scene.frame_start}..{scene.frame_end} → {out} "
        f"(mesh={'on' if args.show_mesh else 'off'})"
    )
    bpy.ops.render.render(animation=True)
    print("Done.")


if __name__ == "__main__":
    main()
