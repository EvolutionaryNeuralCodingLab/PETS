"""Coordinate frames for the MRI eye meshes.

The decimated eye meshes are stored as OBJ files, which are Y-up. Blender's
OBJ importer (``wm.obj_import``, defaults ``forward_axis='NEGATIVE_Z'``,
``up_axis='Y'``) maps every OBJ point ``(x, y, z)`` to ``(x, -z, y)`` in the
Z-up scene. The landmarks in the annotation ``.blend`` (and therefore every
``eye_geometry_*.json``) were placed on that imported mesh, so they live in
the Blender frame.

Anything that reads OBJ vertices directly (or derives quantities from them,
such as the sclera-sphere fit in the prep step) must apply the same map before
it is combined with the landmarks. Skipping it moved the MRI mesh about 18 mm
off camera in the scenario renders, and put the sclera-sphere pivot about
20 mm outside the eye.
"""

from __future__ import annotations

import numpy as np


def obj_yup_to_blender_zup(points) -> np.ndarray:
    """Map OBJ (Y-up) coordinates to Blender's imported Z-up frame.

    Works for points and for direction vectors (the map is a proper rotation:
    90° about +X), and for any array whose last axis has length 3.
    """
    p = np.asarray(points, dtype=float)
    if p.shape[-1] != 3:
        raise ValueError(f"expected last axis of length 3, got shape {p.shape}")
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], axis=-1)
