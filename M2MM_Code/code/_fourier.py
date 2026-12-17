"""Frozen production mathematics. Only the accepted physical model is exposed."""
# Periodic interpolation of scalar and vector photoresponse modes on the stacking torus.
from __future__ import annotations
import numpy as np
FREQ = np.array([-1, 0, 1], int)

# Evaluate cosine and sine sums over the three reciprocal vectors in a C3 orbit.
def c3_star(q, p, r):
    q = np.asarray(q, float)
    ks = ((p, r), (r, -p - r), (-p - r, p))
    phases = np.stack([2 * np.pi * (a * q[..., 0] + b * q[..., 1]) for a, b in ks], axis=-1)
    return (np.sum(np.cos(phases), axis=-1), np.sum(np.sin(phases), axis=-1))

# Fit the constant, C10, C11, and S11 scalar basis terms by least squares. Return coefficients
# and the maximum anchor residual.
def fit_c3_scalar(q, y):
    C10, _ = c3_star(q, 1, 0)
    C11, S11 = c3_star(q, 1, 1)
    X = np.column_stack([np.ones(len(q)), C10, C11, S11])
    c, *_ = np.linalg.lstsq(X, np.asarray(y, float), rcond=None)
    return (c, float(np.max(np.abs(X @ c - y))))

# Evaluate the fitted four-term scalar surface at fractional stacking coordinates.
def eval_c3_scalar(q, c):
    C10, _ = c3_star(q, 1, 0)
    C11, S11 = c3_star(q, 1, 1)
    return c[0] + c[1] * C10 + c[2] * C11 + c[3] * S11

# Solve the nine-mode periodic interpolation for one component on the 3-by-3 anchor set. Return
# modes, complex coefficients, and the maximum real anchor error.
def fit_fourier3(q, values):
    q = np.asarray(q, float)
    v = np.asarray(values, float)
    modes = [(int(k), int(l)) for k in FREQ for l in FREQ]
    X = np.column_stack([np.exp(2j * np.pi * (k * q[:, 0] + l * q[:, 1])) for k, l in modes])
    coef = np.linalg.solve(X.astype(complex), v.astype(complex))
    err = float(np.max(np.abs((X @ coef).real - v)))
    return (modes, coef, err)

# Evaluate the real part of the fitted periodic Fourier series with the query's leading
# dimensions.
def eval_fourier3(q, modes, coef):
    q = np.asarray(q, float)
    shape = q.shape[:-1]
    flat = q.reshape(-1, 2)
    out = np.zeros(len(flat), complex)
    for (k, l), c in zip(modes, coef):
        out += c * np.exp(2j * np.pi * (k * flat[:, 0] + l * flat[:, 1]))
    return out.real.reshape(shape)

# Fit the two registry-increment components on the same nine anchors and report the larger
# residual.
def fit_vector_fourier(q, vec):
    m, cx, ex = fit_fourier3(q, np.asarray(vec)[:, 0])
    _, cy, ey = fit_fourier3(q, np.asarray(vec)[:, 1])
    return (m, cx, cy, max(ex, ey))

# Reassemble the two fitted components as a registry vector at each query point.
def eval_vector_fourier(q, model):
    m, cx, cy, _ = model
    return np.stack([eval_fourier3(q, m, cx), eval_fourier3(q, m, cy)], axis=-1)
