"""The Kerr angles made again with the reference point moved, to see how much a count depends on it."""
import numpy as np
from eye_tracking_system_tools.analysis import eye_movements as em


def moved_reference(x, dx, dy):
    """The Kerr angles again, as BlockSync.kerr makes them, with the reference point moved."""
    f = em.pixels_per_radian(x); ok = x.k_phi.notna()
    cx, cy, w = x.center_x.to_numpy(float), x.center_y.to_numpy(float), x.ratio2.to_numpy(float)
    rx = np.nanmedian(cx - f * np.sin(np.radians(x.k_phi)))
    ry = np.nanmedian(cy - f * np.cos(np.radians(x.k_phi)) * np.sin(np.radians(x.k_theta)))
    def angles(ax, ay):
        g = np.isfinite(w); scale = np.nansum(np.sqrt(1 - w[g] ** 2) * np.hypot(cx[g] - ax, cy[g] - ay)) / np.sum(1 - w[g] ** 2)
        with np.errstate(invalid="ignore"):
            p = np.arcsin((cx - ax) / scale); return np.degrees(p), np.degrees(np.arcsin((cy - ay) / (np.cos(p) * scale))), scale
    p0, t0, f0 = angles(rx, ry)
    p, t, f1 = angles(rx + dx, ry + dy)
    return x.assign(k_phi=p, k_theta=t), f0 / f1, np.nanmax(np.abs(p0 - x.k_phi))
