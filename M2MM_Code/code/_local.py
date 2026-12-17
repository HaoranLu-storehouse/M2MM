"""Frozen production mathematics. Only the accepted physical model is exposed."""
# Local GS displacement bases oriented by the geometry of the nine registry anchors.
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

# Group equivalent labels for the GS descriptors, including AB and BA as one energy-height
# family.
def _family(label: str) -> str:
    s = str(label).strip().upper()
    if s.startswith('CA'):
        return 'CA'
    if s.startswith('AC'):
        return 'AC'
    if s.startswith('AB') or s.startswith('BA'):
        return 'AB'
    if s.startswith('AA'):
        return 'AA'
    return s

# Accept a DataFrame or CSV path and check the required columns and nine-row anchor count.
def _validate_highsym_table(table) -> pd.DataFrame:
    if isinstance(table, pd.DataFrame):
        df = table.copy()
    else:
        df = pd.read_csv(table)
    req = {'u1', 'u2', 'energy', 'height', 'label'}
    miss = req.difference(df.columns)
    if miss:
        raise ValueError(f'9-point table missing columns: {sorted(miss)}')
    if len(df) != 9:
        raise ValueError(f'Expected exactly 9 high-symmetry anchors, got {len(df)}')
    df = df.copy()
    df['family'] = df['label'].map(_family)
    return df

# Derive normalized CA relief, AC selectivity, low-family anisotropy and polygon drive from
# family energy/height means.
def highsym_descriptors(table) -> dict:
    df = _validate_highsym_table(table)
    grouped = df.groupby('family')[['energy', 'height']].mean()
    for fam in ('CA', 'AC', 'AB', 'AA'):
        if fam not in grouped.index:
            raise ValueError(f'9-point table must contain {fam} family')
    Eca, Hca = grouped.loc['CA']
    Eac, Hac = grouped.loc['AC']
    Eab, Hab = grouped.loc['AB']
    Eaa, Haa = grouped.loc['AA']
    Er = max(float(df.energy.max() - df.energy.min()), 1e-12)
    Hr = max(float(df.height.max() - df.height.min()), 1e-12)
    lowE = float(np.mean([Eab, Eac, Eaa]))
    lowH = float(np.mean([Hab, Hac, Haa]))
    ca_relief = 0.5 * ((Eca - lowE) / Er + (Hca - lowH) / Hr)
    ac_select = 0.5 * ((Eac - Eab) / max(Eca - Eab, 1e-12) + (Hac - Hab) / max(Hca - Hab, 1e-12))
    low_ani = 0.5 * ((max(Eaa, Eac, Eab) - min(Eaa, Eac, Eab)) / Er + (max(Haa, Hac, Hab) - min(Haa, Hac, Hab)) / Hr)
    polygon = ca_relief * (1.0 + low_ani)
    return {'ca_relief': float(ca_relief), 'ac_selectivity': float(ac_select), 'low_family_anisotropy': float(low_ani), 'polygon_drive': float(polygon)}

# Map registry anchors to real-space positions via the rigid q=-r relation.
def _real_anchor_frac(df: pd.DataFrame) -> np.ndarray:
    return -df[['u1', 'u2']].to_numpy(float) % 1.0

# Find the shortest nonzero Cartesian vector from one anchor to a periodic image of another.
def _nearest_image_vector(origin_frac, target_frac, cell):
    best = None
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            dc = (np.asarray(target_frac) + np.array([a, b], float) - np.asarray(origin_frac)) @ cell
            r = float(np.linalg.norm(dc))
            if r < 1e-10:
                continue
            if best is None or r < best[0]:
                best = (r, dc)
    if best is None:
        raise ValueError('Could not construct nonzero periodic high-symmetry direction')
    return best

# For each CA site, compute its relief direction from nearby anchor contrasts and an azimuth
# relative to the nearest AA site.
def _ca_geometry(table, cell):
    df = _validate_highsym_table(table)
    real = _real_anchor_frac(df)
    labels = df.label.astype(str).to_numpy()
    E = df.energy.to_numpy(float)
    H = df.height.to_numpy(float)
    Er = max(float(np.ptp(E)), 1e-12)
    Hr = max(float(np.ptp(H)), 1e-12)
    ca_idx = [i for i, x in enumerate(labels) if x.upper().startswith('CA')]
    aa_idx = [i for i, x in enumerate(labels) if x.upper().startswith('AA')]
    out = []
    for ci in ca_idx:
        c = real[ci]
        G = np.zeros(2, float)
        for k in range(len(df)):
            if k == ci:
                continue
            rr, dc = _nearest_image_vector(c, real[k], cell)
            # Weight each direction by its normalized energy-height contrast and inverse squared
            # separation.
            drive = (E[ci] - E[k]) / Er + (H[ci] - H[k]) / Hr
            G += drive * dc / (rr * rr)
        ng = float(np.linalg.norm(G))
        if ng < 1e-12:
            raise ValueError('Nine-point CA relief vector vanished; cannot orient core dipole')
        ghat = G / ng
        candidates = [_nearest_image_vector(c, real[ai], cell) for ai in aa_idx]
        _, v = min(candidates, key=lambda x: x[0])
        phi0 = math.atan2(v[1], v[0])
        out.append((c, ghat, phi0))
    return out

# For each AC site, return the orientation and distance from the closest AA image.
def _ac_geometry(table, cell):
    df = _validate_highsym_table(table)
    real = _real_anchor_frac(df)
    labels = df.label.astype(str).to_numpy()
    ac_idx = [i for i, x in enumerate(labels) if x.upper().startswith('AC')]
    aa_idx = [i for i, x in enumerate(labels) if x.upper().startswith('AA')]
    out = []
    for ai in ac_idx:
        c = real[ai]
        candidates = []
        for aai in aa_idx:
            rr, dc = _nearest_image_vector(real[aai], c, cell)
            candidates.append((rr, dc))
        rr, dc = min(candidates, key=lambda x: x[0])
        out.append((c, dc / rr, rr))
    return out

# Obtain the nearest periodic CA-center spacing used in the local width law.
def _d_ca_A(ca_geom, cell):
    cs = np.array([x[0] for x in ca_geom], float)
    best = np.inf
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            rr, _dc = _nearest_image_vector(cs[i], cs[j], cell)
            best = min(best, rr)
    if not np.isfinite(best):
        best = float(np.linalg.norm(cell[0]) / math.sqrt(3.0))
    return float(best)

# Evaluate a smooth width proportional to cell size at small spacing and tending to a finite
# limit at large spacing.
def _sat_width(d, sigma_inf, linear_fraction):
    return max(1e-08, float(sigma_inf) * math.tanh(float(linear_fraction) * d / max(float(sigma_inf), 1e-12)))

# Evaluate the localized CA dipole field as a rotated gradient of a Gaussian-weighted
# directional profile.
def _core_dipole_basis(frac_xy, ca_geom, cell, sigma, image_range=1):
    out = np.zeros(np.asarray(frac_xy).shape, float)
    frac = np.asarray(frac_xy, float)
    for c, g, _phi0 in ca_geom:
        for a in range(-image_range, image_range + 1):
            for b in range(-image_range, image_range + 1):
                rv = (frac - (c + np.array([a, b], float))) @ cell
                r2 = np.sum(rv * rv, axis=-1)
                env = np.exp(-0.5 * r2 / (sigma * sigma))
                dot = rv @ g
                grad = env[..., None] * (g - (dot / (sigma * sigma))[..., None] * rv)
                out += np.stack([-grad[..., 1], grad[..., 0]], axis=-1)
    return out

# Evaluate the radial and tangential parts of the sixfold CA-centered wall shell.
def _m6_wall_shell_basis(frac_xy, ca_geom, cell, rw, sigma, image_range=1):
    out = np.zeros(np.asarray(frac_xy).shape, float)
    frac = np.asarray(frac_xy, float)
    for c, _g, phi0 in ca_geom:
        for a in range(-image_range, image_range + 1):
            for b in range(-image_range, image_range + 1):
                rv = (frac - (c + np.array([a, b], float))) @ cell
                x, y = (rv[..., 0], rv[..., 1])
                r = np.hypot(x, y)
                mask = r > 1e-10
                er = np.zeros_like(rv)
                er[mask] = rv[mask] / r[mask, None]
                et = np.stack([-er[..., 1], er[..., 0]], axis=-1)
                phi = np.arctan2(y, x)
                z = (r - rw) / sigma
                env = np.exp(-0.5 * z * z)
                c6 = np.cos(6.0 * (phi - phi0))
                s6 = np.sin(6.0 * (phi - phi0))
                br = (-z * c6)[..., None] * er
                bt = np.zeros_like(br)
                fac = np.zeros_like(r)
                fac[mask] = -(6.0 * sigma / r[mask]) * s6[mask]
                bt = fac[..., None] * et
                out += env[..., None] * (br + bt)
    return out

# Evaluate the localized AC field using the rotated gradient oriented by the AA-to-AC direction.
def _ac_local_curl_basis(frac_xy, ac_geom, cell, sigma, image_range=1):
    out = np.zeros(np.asarray(frac_xy).shape, float)
    frac = np.asarray(frac_xy, float)
    for c, rhat, _raa in ac_geom:
        for a in range(-image_range, image_range + 1):
            for b in range(-image_range, image_range + 1):
                rv = (frac - (c + np.array([a, b], float))) @ cell
                r2 = np.sum(rv * rv, axis=-1)
                env = np.exp(-0.5 * r2 / (sigma * sigma))
                dot = rv @ rhat
                grad = env[..., None] * (rhat - (dot / (sigma * sigma))[..., None] * rv)
                out += np.stack([-grad[..., 1], grad[..., 0]], axis=-1)
    return out

# Hold the CA core and wall-shell scales and the AC localization width in angstroms.
@dataclass(frozen=True)
class LocalWidths:
    core_sigma_A: float
    wall_radius_A: float
    wall_sigma_A: float
    ac_sigma_A: float

# Choose the local basis widths from the CA-center spacing for this supercell.
def local_widths(table, cell):
    d = _d_ca_A(_ca_geometry(table, cell), cell)
    return LocalWidths(_sat_width(d, 13.0, 0.14), 0.43 * d, _sat_width(d, 10.0, 0.12), _sat_width(d, 11.0, 0.12))
