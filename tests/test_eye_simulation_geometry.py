"""Frame consistency of the Pogona eye geometry and the MRI mesh.

Guards against the OBJ (Y-up) vs Blender (Z-up) mix-up that once placed the
sclera-sphere pivot ~20 mm outside the eye and the MRI mesh off camera.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from physical_eye_simulation.mesh_frames import obj_yup_to_blender_zup

REPO = Path(__file__).resolve().parents[1]
GEOM = REPO / "physical_eye_simulation" / "geometry"
CACHE = REPO / "development" / "conicoid" / "eye_simulation" / "cache"
SIDES = ("right", "left")


def _geom(side: str) -> dict:
    path = GEOM / f"eye_geometry_{side}.json"
    if not path.is_file():
        pytest.skip(f"{path.name} missing")
    return json.loads(path.read_text(encoding="utf-8"))


def test_obj_to_blender_matches_blender_importer_convention():
    # Blender's OBJ importer (forward -Z, up Y) sends (x, y, z) -> (x, -z, y).
    got = obj_yup_to_blender_zup([[1.0, 2.0, 3.0], [-4.0, 0.5, -6.0]])
    assert np.allclose(got, [[1.0, -3.0, 2.0], [-4.0, 6.0, 0.5]])


def test_obj_to_blender_is_a_proper_rotation():
    basis = obj_yup_to_blender_zup(np.eye(3))
    assert np.allclose(basis @ basis.T, np.eye(3))
    assert np.isclose(np.linalg.det(basis), 1.0)


def test_obj_to_blender_rejects_wrong_shape():
    with pytest.raises(ValueError):
        obj_yup_to_blender_zup([1.0, 2.0])


@pytest.mark.parametrize("side", SIDES)
def test_every_pivot_lies_inside_its_eye(side):
    g = _geom(side)
    eye_c = np.asarray(g["eye_centre_mm"])
    radius = float(g["sclera_sphere"]["radius_mm"])
    for name, pivot in g["pivots"].items():
        dist = float(np.linalg.norm(np.asarray(pivot) - eye_c))
        assert dist < radius, f"{side} pivot {name} is {dist:.2f} mm from the eye centre"


@pytest.mark.parametrize("side", SIDES)
def test_pupil_sits_on_the_sclera_sphere_front(side):
    g = _geom(side)
    centre = np.asarray(g["sclera_sphere"]["centre_mm"])
    radius = float(g["sclera_sphere"]["radius_mm"])
    dist = float(np.linalg.norm(np.asarray(g["pupil"]["centre_mm"]) - centre))
    # Pupil is anterior but inside the outer sclera surface (MRI: ~4.5-5.2 mm of ~5.9).
    assert 0.5 * radius < dist <= radius, f"{side}: pupil {dist:.2f} mm from sclera centre"


@pytest.mark.parametrize("side", SIDES)
def test_decimated_mesh_is_in_the_landmark_frame(side):
    obj = CACHE / f"{side}_eye_decimated.obj"
    if not obj.is_file():
        pytest.skip("local MRI cache not present")
    verts = np.array(
        [[float(x) for x in line.split()[1:4]] for line in obj.read_text().splitlines() if line.startswith("v ")]
    )
    centroid = obj_yup_to_blender_zup(verts).mean(axis=0)
    eye_c = np.asarray(_geom(side)["eye_centre_mm"])
    assert np.linalg.norm(centroid - eye_c) < 2.0
    # And the raw (unconverted) mesh is clearly elsewhere, so the test has teeth.
    assert np.linalg.norm(verts.mean(axis=0) - eye_c) > 10.0


def _antialiased_ellipse(cx, cy, a, b, phi_deg, shape=(480, 640), ss=16):
    import cv2

    h, w = shape
    big = np.full((h * ss, w * ss), 200, np.uint8)
    # cv2 draws in index coords at the big scale; continuous c -> big index c*ss - 0.5
    cv2.ellipse(
        big,
        (int(round(cx * ss - 0.5)), int(round(cy * ss - 0.5))),
        (int(round(a * ss)), int(round(b * ss))),
        phi_deg, 0, 360, 0, -1, lineType=cv2.LINE_8,
    )
    small = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize(
    "cx,cy,a,b,phi",
    [(320.0, 240.0, 40.0, 40.0, 0.0), (301.3, 255.7, 45.0, 18.0, 30.0), (350.25, 210.75, 30.0, 9.0, 120.0)],
)
def test_subpixel_pupil_fit_recovers_known_ellipse(cx, cy, a, b, phi):
    pytest.importorskip("ellipse")
    from physical_eye_simulation.render_and_fit import _fit_pupil

    img = _antialiased_ellipse(cx, cy, a, b, phi)
    fit = _fit_pupil(img, subpixel=True)
    assert abs(fit["r_center_x"] - cx) < 0.05 and abs(fit["r_center_y"] - cy) < 0.05
    got = sorted([fit["r_width"], fit["r_height"]])
    # Tolerance ~2x the 1/16 px raster of the synthetic image itself.
    assert abs(got[1] - a) < 0.15 and abs(got[0] - b) < 0.15

    legacy = _fit_pupil(img, subpixel=False)
    # The legacy pixel-index contour is biased by about half a pixel...
    assert abs((legacy["r_center_x"] - cx) + 0.5) < 0.1
    # ...and shrinks the axes; the sub-pixel edge does better on both.
    leg = sorted([legacy["r_width"], legacy["r_height"]])
    assert abs(got[0] - b) < abs(leg[0] - b) and abs(got[1] - a) < abs(leg[1] - a)
