"""Where the large local inputs of the simulation live (never in git).

``cache/`` holds the decimated MRI meshes and their prep JSON;
``annotations/`` holds the landmark ``.blend`` files. The default folder is
``physical_eye_simulation/local/``; set ``PETS_EYE_LOCAL_DIR`` to use another.
"""

from __future__ import annotations

import os
from pathlib import Path

LOCAL_DIR = Path(
    os.environ.get("PETS_EYE_LOCAL_DIR") or Path(__file__).resolve().parent / "local"
)
MESH_CACHE = LOCAL_DIR / "cache"
ANNOTATIONS_DIR = LOCAL_DIR / "annotations"
