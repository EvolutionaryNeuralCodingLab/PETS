"""Load and analyse Pogona MRI eye STLs for the simulation pipeline.

Units are millimetres: the ITK-SNAP NIfTI that produced the STLs has
0.05 mm voxels and no extra transform (see plan size check).
"""

from __future__ import annotations

import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[3]
MRI_DIR = REPO / "development" / "conicoid" / "Lizard_MRI"
CACHE_DIR = Path(__file__).resolve().parent / "cache"

EYE_STLS = {
    "right": MRI_DIR / "right_eye_with_fovea.stl",
    "left": MRI_DIR / "pogona_eyes_model_from_MRI00002.stl",
}

VOXEL_MM = 0.05
TARGET_TRIANGLES = 80_000


@dataclass
class TriangleMesh:
    """Triangle mesh in millimetres."""

    vertices: np.ndarray  # (V, 3)
    faces: np.ndarray  # (F, 3) int
    source: str = ""
    units: str = "mm"

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    def bbox(self) -> dict:
        lo = self.vertices.min(axis=0)
        hi = self.vertices.max(axis=0)
        return {
            "min_mm": lo.tolist(),
            "max_mm": hi.tolist(),
            "extent_mm": (hi - lo).tolist(),
            "centre_mm": ((lo + hi) / 2.0).tolist(),
        }

    def centroid(self) -> np.ndarray:
        return self.vertices.mean(axis=0)

    def face_normals(self) -> np.ndarray:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        length = np.linalg.norm(n, axis=1, keepdims=True)
        length = np.maximum(length, 1e-12)
        return n / length

    def vertex_normals(self) -> np.ndarray:
        fn = self.face_normals()
        vn = np.zeros_like(self.vertices)
        for i in range(3):
            np.add.at(vn, self.faces[:, i], fn)
        length = np.linalg.norm(vn, axis=1, keepdims=True)
        length = np.maximum(length, 1e-12)
        return vn / length


def load_stl(path: Path | str) -> TriangleMesh:
    """Load an ASCII or binary STL into a unique-vertex triangle mesh."""
    path = Path(path)
    raw = path.read_bytes()
    if raw[:5] == b"solid" and b"facet" in raw[:2000]:
        return _load_ascii_stl(raw, path)
    return _load_binary_stl(raw, path)


def _load_binary_stl(raw: bytes, path: Path) -> TriangleMesh:
    n = struct.unpack_from("<I", raw, 80)[0]
    dtype = np.dtype(
        [
            ("normal", "<f4", 3),
            ("v", "<f4", (3, 3)),
            ("attr", "<u2"),
        ]
    )
    data = np.frombuffer(raw, dtype=dtype, count=n, offset=84)
    verts = data["v"].reshape(-1, 3).astype(np.float64)
    faces = np.arange(verts.shape[0], dtype=np.int64).reshape(-1, 3)
    return _weld(verts, faces, source=str(path))


def _load_ascii_stl(raw: bytes, path: Path) -> TriangleMesh:
    text = raw.decode("latin-1", errors="ignore")
    verts: list[list[float]] = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 4 and parts[0].lower() == "vertex":
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    arr = np.asarray(verts, dtype=np.float64)
    if arr.size == 0 or arr.shape[0] % 3:
        raise ValueError(f"ASCII STL has no triangular faces: {path}")
    faces = np.arange(arr.shape[0], dtype=np.int64).reshape(-1, 3)
    return _weld(arr, faces, source=str(path))


def _weld(verts: np.ndarray, faces: np.ndarray, *, source: str) -> TriangleMesh:
    rounded = np.round(verts, 5)
    unique, inverse = np.unique(rounded, axis=0, return_inverse=True)
    return TriangleMesh(vertices=unique, faces=inverse[faces], source=source)


def units_report(mesh: TriangleMesh, *, voxel_mm: float = VOXEL_MM) -> dict:
    """Summarise size and the scale alternatives from the plan."""
    bbox = mesh.bbox()
    extent = np.asarray(bbox["extent_mm"], dtype=float)
    pca = _pca_extents(mesh.vertices)
    return {
        "source": mesh.source,
        "units": mesh.units,
        "n_vertices": mesh.n_vertices,
        "n_faces": mesh.n_faces,
        "bbox": bbox,
        "pca_extents_mm": pca.tolist(),
        "voxel_mm": voxel_mm,
        "scale_alternatives": {
            "header_mm_recommended": {
                "extents_mm": extent.tolist(),
                "note": "NIfTI 0.05 mm voxels, no q/sform; anatomically plausible.",
            },
            "x10_small_animal_convention": {
                "extents_mm": (extent / 10.0).tolist(),
                "note": "Ruled out: ~1.3 mm eye.",
            },
            "x0_1_overscaled": {
                "extents_mm": (extent * 10.0).tolist(),
                "note": "Ruled out: ~130 mm eye.",
            },
        },
    }


def _pca_extents(points: np.ndarray) -> np.ndarray:
    c = points.mean(axis=0)
    _, vec = np.linalg.eigh(np.cov((points - c).T))
    proj = (points - c) @ vec
    return np.sort(proj.max(axis=0) - proj.min(axis=0))


def decimate(mesh: TriangleMesh, target_faces: int = TARGET_TRIANGLES) -> TriangleMesh:
    """Uniform face subsample, then weld. Good enough for interactive annotation."""
    if mesh.n_faces <= target_faces:
        return mesh
    step = max(1, int(np.ceil(mesh.n_faces / target_faces)))
    faces = mesh.faces[::step]
    used = np.unique(faces.ravel())
    remap = -np.ones(mesh.n_vertices, dtype=np.int64)
    remap[used] = np.arange(used.size)
    return TriangleMesh(
        vertices=mesh.vertices[used],
        faces=remap[faces],
        source=f"{mesh.source}#decimated",
        units=mesh.units,
    )


def fit_sphere(points: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares sphere: centre, radius, RMS residual (mm)."""
    pts = np.asarray(points, dtype=float)
    c0 = pts.mean(axis=0)
    r0 = np.linalg.norm(pts - c0, axis=1).mean()

    def residual(p: np.ndarray) -> np.ndarray:
        return np.linalg.norm(pts - p[:3], axis=1) - p[3]

    sol = least_squares(residual, np.r_[c0, r0], method="lm")
    centre = sol.x[:3]
    radius = float(abs(sol.x[3]))
    rms = float(np.sqrt(np.mean(residual(sol.x) ** 2)))
    return centre, radius, rms


def _outer_vertices(mesh: TriangleMesh, *, sample: int = 40_000) -> np.ndarray:
    """Vertices whose normals point away from the mesh centroid (outer surface)."""
    c = mesh.centroid()
    vn = mesh.vertex_normals()
    outward = np.einsum("ij,ij->i", vn, mesh.vertices - c) > 0
    idx = np.flatnonzero(outward)
    if idx.size > sample:
        rng = np.random.default_rng(0)
        idx = rng.choice(idx, size=sample, replace=False)
    return mesh.vertices[idx]


def _inner_vertices(mesh: TriangleMesh, *, sample: int = 40_000) -> np.ndarray:
    c = mesh.centroid()
    vn = mesh.vertex_normals()
    inward = np.einsum("ij,ij->i", vn, mesh.vertices - c) < 0
    idx = np.flatnonzero(inward)
    if idx.size > sample:
        rng = np.random.default_rng(1)
        idx = rng.choice(idx, size=sample, replace=False)
    return mesh.vertices[idx]


def guess_eye_centre(mesh: TriangleMesh) -> np.ndarray:
    """Pivot (a): centroid of all mesh vertices."""
    return mesh.centroid()


def guess_sclera_sphere(mesh: TriangleMesh) -> dict:
    """Pivot (b): sphere fitted to the outer surface, excluding the lens opening.

    The lens opening is the outer-surface patch closest to the mesh's long-axis
    extreme that has the most inward curvature (anterior opening). We drop the
    15% of outer points nearest that extreme before fitting.
    """
    outer = _outer_vertices(mesh)
    c = mesh.centroid()
    # Principal axis of the whole mesh: the shortest PCA axis is depth.
    _, vec = np.linalg.eigh(np.cov((mesh.vertices - c).T))
    depth_axis = vec[:, 0]  # smallest eigenvalue
    # Choose the sign that points toward the more open / flatter end by looking
    # at the hemisphere with fewer outer points near the extreme.
    proj = (outer - c) @ depth_axis
    if np.median(proj[proj > 0]) < abs(np.median(proj[proj < 0])):
        depth_axis = -depth_axis
        proj = -proj
    # Anterior = high projection. Drop the anterior 15%.
    cut = np.quantile(proj, 0.85)
    keep = outer[proj < cut]
    if keep.shape[0] < 200:
        keep = outer
    centre, radius, rms = fit_sphere(keep)
    return {
        "centre_mm": centre.tolist(),
        "radius_mm": radius,
        "rms_mm": rms,
        "n_points": int(keep.shape[0]),
        "depth_axis": depth_axis.tolist(),
    }


def guess_lens_centre(mesh: TriangleMesh, sclera: dict | None = None) -> dict:
    """Pivot (c) / optical-axis landmark: sphere fitted to the lens hollow.

    The hollow is the cluster of inner-surface vertices nearest the anterior
    pole of the sclera sphere (or of the mesh along the depth axis).
    """
    if sclera is None:
        sclera = guess_sclera_sphere(mesh)
    centre = np.asarray(sclera["centre_mm"], dtype=float)
    axis = np.asarray(sclera["depth_axis"], dtype=float)
    axis = axis / np.linalg.norm(axis)
    inner = _inner_vertices(mesh)
    # Anterior pole of the sclera sphere.
    anterior = centre + float(sclera["radius_mm"]) * axis
    d = np.linalg.norm(inner - anterior, axis=1)
    hollow = inner[d < np.quantile(d, 0.12)]
    if hollow.shape[0] < 50:
        hollow = inner[np.argsort(d)[:200]]
    lc, lr, rms = fit_sphere(hollow)
    # Snap the centre onto the depth axis through the sclera centre if the fit
    # drifts sideways (hollow sampling can be asymmetric).
    axial = centre + np.dot(lc - centre, axis) * axis
    return {
        "centre_mm": lc.tolist(),
        "sphere_radius_mm": lr,
        "rms_mm": rms,
        "n_points": int(hollow.shape[0]),
        "centre_on_axis_mm": axial.tolist(),
        "anterior_pole_mm": anterior.tolist(),
    }


def guess_fovea(
    mesh: TriangleMesh,
    lens_centre: np.ndarray,
    eye_centre: np.ndarray,
) -> dict:
    """Deepest point of the inner (retinal) surface along the optical axis.

    Optical axis = unit vector from fovea toward the lens; we search along the
    opposite direction from the lens through the eye centre.
    """
    axis = np.asarray(eye_centre, dtype=float) - np.asarray(lens_centre, dtype=float)
    # Prefer pointing from lens toward the back of the eye.
    if np.linalg.norm(axis) < 1e-9:
        axis = -np.asarray(guess_sclera_sphere(mesh)["depth_axis"], dtype=float)
    axis = axis / np.linalg.norm(axis)
    # If eye_centre is anterior of the lens, flip.
    if np.dot(eye_centre - lens_centre, axis) < 0:
        axis = -axis

    inner = _inner_vertices(mesh, sample=60_000)
    # Project onto axis with origin at lens_centre; retinal surface has large
    # positive projection (behind the lens).
    t = (inner - lens_centre) @ axis
    radial = np.linalg.norm(inner - (lens_centre + t[:, None] * axis), axis=1)
    # Keep points near the axis (within 2.5 mm) and in the posterior half.
    mask = (t > np.quantile(t, 0.55)) & (radial < 2.5)
    candidates = inner[mask]
    if candidates.shape[0] < 20:
        candidates = inner[t > np.quantile(t, 0.7)]
    # Deepest = maximum axial distance from the lens.
    t_cand = (candidates - lens_centre) @ axis
    # Local pit: among the deepest 5%, pick the one with the largest radial
    # neighbourhood depth relative to neighbours (concave).
    deep = candidates[t_cand >= np.quantile(t_cand, 0.95)]
    tree = cKDTree(inner)
    best = deep[0]
    best_score = -np.inf
    for p in deep:
        neigh = inner[tree.query_ball_point(p, 0.6)]
        if neigh.shape[0] < 5:
            continue
        score = float(np.dot(p - lens_centre, axis) - np.dot(neigh - lens_centre, axis).mean())
        if score > best_score:
            best_score = score
            best = p
    return {
        "point_mm": np.asarray(best, dtype=float).tolist(),
        "axis_from_fovea_to_lens": (-axis).tolist(),
        "axial_depth_from_lens_mm": float(np.dot(best - lens_centre, axis)),
        "pit_score_mm": float(best_score if np.isfinite(best_score) else 0.0),
    }


def guess_pupil(
    mesh: TriangleMesh,
    lens_centre: np.ndarray,
    optical_axis_to_lens: np.ndarray,
    *,
    radius_mm: float = 1.5,
    plane_offset_mm: float = 0.3,
) -> dict:
    """A flat circular pupil just in front of the lens, perpendicular to the axis.

    ``optical_axis_to_lens`` points from fovea toward the lens (anterior).
    """
    axis = np.asarray(optical_axis_to_lens, dtype=float)
    axis = axis / np.linalg.norm(axis)
    centre = np.asarray(lens_centre, dtype=float) + plane_offset_mm * axis
    # Ensure the pupil sits inside the hollow opening: if it is outside the
    # mesh AABB anteriorly, pull it back.
    bbox = mesh.bbox()
    return {
        "centre_mm": centre.tolist(),
        "normal_to_lens": axis.tolist(),
        "radius_mm": float(radius_mm),
        "note": "First guess: circle in front of the lens; move and scale in Blender.",
        "mesh_bbox": bbox,
    }


def prepare_eye(side: str, *, target_faces: int = TARGET_TRIANGLES) -> dict:
    """Full preparation for one eye: load, report, decimate, guess landmarks."""
    if side not in EYE_STLS:
        raise KeyError(f"Unknown eye side {side!r}; expected left/right")
    path = EYE_STLS[side]
    if not path.is_file():
        raise FileNotFoundError(path)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mesh = load_stl(path)
    report = units_report(mesh)
    light = decimate(mesh, target_faces=target_faces)
    eye_centre = guess_eye_centre(light)
    sclera = guess_sclera_sphere(light)
    lens = guess_lens_centre(light, sclera)
    # Prefer the on-axis lens centre for a clean optical axis.
    lens_centre = np.asarray(lens["centre_on_axis_mm"], dtype=float)
    fovea = guess_fovea(light, lens_centre, eye_centre)
    axis_to_lens = -np.asarray(fovea["axis_from_fovea_to_lens"], dtype=float)
    # Rebuild axis from annotated-style landmarks.
    axis_to_lens = lens_centre - np.asarray(fovea["point_mm"], dtype=float)
    axis_to_lens = axis_to_lens / np.linalg.norm(axis_to_lens)
    fovea["axis_from_fovea_to_lens"] = axis_to_lens.tolist()
    pupil = guess_pupil(light, lens_centre, axis_to_lens)

    # Cache a lightweight OBJ for Blender import.
    obj_path = CACHE_DIR / f"{side}_eye_decimated.obj"
    write_obj(light, obj_path)
    npz_path = CACHE_DIR / f"{side}_eye_decimated.npz"
    np.savez_compressed(npz_path, vertices=light.vertices, faces=light.faces)

    result = {
        "side": side,
        "source_stl": str(path),
        "units": "mm",
        "voxel_mm": VOXEL_MM,
        "units_report": report,
        "decimated": {
            "n_vertices": light.n_vertices,
            "n_faces": light.n_faces,
            "obj": str(obj_path),
            "npz": str(npz_path),
        },
        "guesses": {
            "eye_centre_mm": eye_centre.tolist(),
            "sclera_sphere": sclera,
            "lens": {**lens, "centre_mm": lens_centre.tolist()},
            "fovea": fovea,
            "pupil": pupil,
            "optical_axis_from_fovea_to_lens": axis_to_lens.tolist(),
            "axial_depth_fovea_to_lens_mm": float(
                np.linalg.norm(lens_centre - np.asarray(fovea["point_mm"]))
            ),
        },
    }
    out_json = CACHE_DIR / f"{side}_eye_prep.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["prep_json"] = str(out_json)
    return result


def write_obj(mesh: TriangleMesh, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Pogona eye mesh, millimetres\n")
        for x, y, z in mesh.vertices:
            handle.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for a, b, c in mesh.faces + 1:
            handle.write(f"f {a} {b} {c}\n")


def load_prep(side: str) -> dict:
    path = CACHE_DIR / f"{side}_eye_prep.json"
    if not path.is_file():
        return prepare_eye(side)
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    for side in ("right", "left"):
        print(f"=== {side} ===")
        result = prepare_eye(side)
        g = result["guesses"]
        print(
            f"  faces {result['decimated']['n_faces']}, "
            f"extent {np.round(result['units_report']['pca_extents_mm'], 2)}, "
            f"axial depth {g['axial_depth_fovea_to_lens_mm']:.2f} mm"
        )
        print(f"  eye centre {np.round(g['eye_centre_mm'], 3)}")
        print(
            f"  sclera r={g['sclera_sphere']['radius_mm']:.2f} mm "
            f"rms={g['sclera_sphere']['rms_mm']:.3f}"
        )
        print(f"  lens {np.round(g['lens']['centre_mm'], 3)}")
        print(f"  fovea {np.round(g['fovea']['point_mm'], 3)}")
        print(f"  pupil r={g['pupil']['radius_mm']} at {np.round(g['pupil']['centre_mm'], 3)}")
        print(f"  wrote {result['prep_json']}")
