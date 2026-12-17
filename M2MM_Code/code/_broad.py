"""Frozen production mathematics. Only the accepted physical model is exposed."""
# Broad in-plane GS vector fields centered on periodic CA sites.
from __future__ import annotations
import math
import numpy as np

# Measure the closest separation of distinct CA centers under in-plane periodicity. Use the
# ideal triangular spacing if no distinct pair is found.
def nearest_periodic_center_distance_A(ca_centers: np.ndarray, cell: np.ndarray) -> float:
    ca = np.asarray(ca_centers, float) % 1.0
    cell = np.asarray(cell, float)
    best = np.inf
    for i in range(len(ca)):
        for j in range(i + 1, len(ca)):
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    df = ca[j] + np.array([a, b], float) - ca[i]
                    dc = df @ cell
                    d = float(np.linalg.norm(dc))
                    if 1e-08 < d < best:
                        best = d
    if not np.isfinite(best):
        best = float(np.linalg.norm(cell[0]) / math.sqrt(3.0))
    return best

# Evaluate the radial envelope normalized to peak at r = sigma.
def _peak_profile(r: np.ndarray, sigma: float) -> np.ndarray:
    """rho*exp((1-rho^2)/2), unit peak at rho=1."""
    rho = r / max(float(sigma), 1e-12)
    return rho * np.exp(0.5 * (1.0 - rho * rho))

# Build CA-centered radial and tangential vector bases at the query points, including the narrow
# tangential term and threefold angular modulations.
def _center_basis_points(frac_xy: np.ndarray, ca_centers: np.ndarray, cell: np.ndarray, sigma_b: float, sigma_c: float, image_range: int):
    shp = frac_xy.shape[:-1]
    rb = np.zeros(shp + (2,), float)
    tb = np.zeros_like(rb)
    tc = np.zeros_like(rb)
    rb_s3 = np.zeros_like(rb)
    tb_c3 = np.zeros_like(rb)
    for c in np.asarray(ca_centers, float):
        for a in range(-image_range, image_range + 1):
            for b in range(-image_range, image_range + 1):
                df = frac_xy - (c + np.array([a, b], float))
                dc = df @ cell
                x, y = (dc[..., 0], dc[..., 1])
                # Define radial and tangential directions about each periodic CA image, with
                # zero direction at the center.
                r = np.hypot(x, y)
                inv = 1.0 / np.maximum(r, 1e-14)
                er = np.stack([x * inv, y * inv], axis=-1)
                et = np.stack([-y * inv, x * inv], axis=-1)
                er = np.where(r[..., None] > 1e-13, er, 0.0)
                et = np.where(r[..., None] > 1e-13, et, 0.0)
                phi = np.arctan2(y, x)
                # Weight both direction fields by the broad and core envelopes before summing
                # their contributions.
                pb = _peak_profile(r, sigma_b)[..., None]
                pc = _peak_profile(r, sigma_c)[..., None]
                rb += pb * er
                tb += pb * et
                tc += pc * et
                rb_s3 += pb * np.sin(3.0 * phi)[..., None] * er
                tb_c3 += pb * np.cos(3.0 * phi)[..., None] * et
    return (rb, tb, tc, rb_s3, tb_c3)
