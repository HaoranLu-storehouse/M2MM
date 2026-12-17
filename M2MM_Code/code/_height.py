"""Frozen production mathematics. Only the accepted physical model is exposed."""
# GS height surface and reciprocal-star basis in the production registry convention.
from __future__ import annotations
from typing import Tuple
import numpy as np
from _local import _validate_highsym_table

def c3_star(frac: np.ndarray, p: int, q: int) -> Tuple[np.ndarray, np.ndarray]:
    """C3-invariant reciprocal-star cosine/sine sums.

    For the moire fractional convention L1 -> L2 under +120 deg rotation, the
    reciprocal orbit is (p,q), (q,-p-q), (-p-q,p).
    """
    r = np.asarray(frac, float)
    ks = ((p, q), (q, -p - q), (-p - q, p))
    phases = np.stack([2.0 * np.pi * (a * r[..., 0] + b * r[..., 1]) for a, b in ks], axis=-1)
    return (np.sum(np.cos(phases), axis=-1), np.sum(np.sin(phases), axis=-1))

def fit_exact_c3_height_surface(table) -> np.ndarray:
    """Fit h9(q)=a0+a1*C10+a2*C11+b2*S11 exactly to the 9 anchors.

    This four-coefficient C3 surface is the lowest-order analytic surface that
    simultaneously keeps AB=BA while distinguishing the chiral AC and CA C3
    orbits.  For a symmetry-consistent 9-point table the residual is numerical
    round-off only.
    """
    # Check the anchor schema before imposing the C3-invariant basis on its heights.
    df = _validate_highsym_table(table)
    q = df[['u1', 'u2']].to_numpy(float) % 1.0
    C10, _ = c3_star(q, 1, 0)
    C11, S11 = c3_star(q, 1, 1)
    X = np.column_stack([np.ones(len(q)), C10, C11, S11])
    y = df['height'].to_numpy(float)
    # Fit the four coefficients, then enforce the production tolerance at all nine anchors.
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    err = np.max(np.abs(X @ coef - y))
    if err > 5e-05:
        raise ValueError(f'9-point height table is not compatible with the minimal C3 surface; max anchor error={err:.6g} A')
    return coef

def smooth_height9_from_real_frac(frac_xy: np.ndarray, table) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate the exact 9-point analytic height surface at real-space points.

    For consecutive commensurate cells m=n+1, rigid stacking q=-r.  The same
    convention is used by the parent atomistic builder.
    """
    # Fit in stacking coordinates, then use the rigid registry relation to evaluate the surface
    # in real space.
    coef = fit_exact_c3_height_surface(table)
    q = -np.asarray(frac_xy, float) % 1.0
    C10, _ = c3_star(q, 1, 0)
    C11, S11 = c3_star(q, 1, 1)
    h = coef[0] + coef[1] * C10 + coef[2] * C11 + coef[3] * S11
    return (h, coef)
