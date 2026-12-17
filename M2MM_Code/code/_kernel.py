"""Frozen production mathematics. Only the accepted physical model is exposed."""
# Combine the calibrated GS displacement bases with the frozen size-dependent amplitudes.
from __future__ import annotations
import json, math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict
import numpy as np
from _broad import _center_basis_points, nearest_periodic_center_distance_A
from _local import _validate_highsym_table, _ca_geometry, _ac_geometry, _core_dipole_basis, _m6_wall_shell_basis, _ac_local_curl_basis, local_widths, highsym_descriptors
from _height import c3_star, smooth_height9_from_real_frac
DCA_MIN_A = 44.6795
DCA_MAX_A = 127.055
DCA_CENTER_A = 80.0
DCA_SCALE_A = 50.0
REF_RELIEF_SCORE = 0.8426684970798496
REF_CA_RELIEF = 0.8086661828272622
REF_AC_SELECTIVITY = 0.1338608927896721
REF_POLYGON_DRIVE = 1.1645929683617307

# Record the GS kernel's cell-size, high-symmetry descriptors and coefficient provenance.
@dataclass(frozen=True)
class KernelParameters:
    d_ca_A: float
    d_ca_eval_A: float
    size_x: float
    relief_score: float
    ca_relief: float
    ac_selectivity: float
    polygon_drive: float
    coefficient_file: str

    # Expose the parameter record as a dictionary for reporting.
    def to_dict(self):
        return self.__dict__.copy()

# Resolve the shipped ground-state kernel parameters relative to the source tree.
def default_coefficient_path() -> Path:
    return Path(__file__).resolve().parent.parent / 'model' / 'gs_kernel.json'

# Load the frozen in-plane and vertical kernel coefficient tables.
def load_coefficients() -> dict:
    return json.loads(default_coefficient_path().read_text(encoding='utf-8'))

# Map a specific anchor label to the family used by the kernel's energy-height descriptors.
def _family(label: str) -> str:
    u = str(label).strip().upper()
    if u.startswith('CA'):
        return 'CA'
    if u.startswith('AC'):
        return 'AC'
    if u in {'AB', 'BA'}:
        return 'AB'
    if u.startswith('AA'):
        return 'AA'
    return u

# Convert the CA stacking anchors into their rigid real-space fractional positions.
def _real_ca_centers(table) -> np.ndarray:
    df = _validate_highsym_table(table)
    ca = df[df.label.astype(str).str.upper().str.startswith('CA')][['u1', 'u2']].to_numpy(float)
    return -ca % 1.0

# Compute the mean normalized CA contrast with the lower-energy families from the reference
# energy and height table.
def _relief_score(table) -> float:
    df = _validate_highsym_table(table).copy()
    df['family'] = df.label.map(_family)
    g = df.groupby('family')[['energy', 'height']].mean()
    Eca, Hca = map(float, g.loc['CA'])
    Er = max(float(np.ptp(df.energy.to_numpy(float))), 1e-12)
    Hr = max(float(np.ptp(df.height.to_numpy(float))), 1e-12)
    lows = []
    for fam in ('AA', 'AB', 'AC'):
        E, H = map(float, g.loc[fam])
        lows.append(0.7 * (Eca - E) / Er + 0.3 * (Hca - H) / Hr)
    return float(np.mean(lows))

# Clip the CA spacing to the calibrated interval and return its scaled coordinate for the fitted
# amplitudes.
def _size_coordinate(d: float) -> tuple[float, float]:
    de = float(np.clip(d, DCA_MIN_A, DCA_MAX_A))
    return (de, (de - DCA_CENTER_A) / DCA_SCALE_A)

# Evaluate a frozen linear amplitude from an intercept/slope pair.
def _linear(pair, x):
    return float(pair[0] + pair[1] * x)

# Build broad CA-centered Gaussian radial and tangential fields summed over periodic images.
def _base_broad_basis(frac_xy: np.ndarray, ca_real: np.ndarray, cell: np.ndarray, sigma_Lm_fraction: float, dca: float, image_range: int):
    f = np.asarray(frac_xy, float)
    C = np.asarray(cell, float)
    sigma = float(sigma_Lm_fraction) * float(np.linalg.norm(C[0]))
    radial = np.zeros_like(f)
    tang = np.zeros_like(f)
    for c in np.asarray(ca_real, float):
        for a in range(-image_range, image_range + 1):
            for b in range(-image_range, image_range + 1):
                rv = (f - (c + np.array([a, b], float))) @ C
                r2 = np.sum(rv * rv, axis=-1)
                g = np.exp(-r2 / (2.0 * sigma * sigma))
                radial += g[..., None] * rv / max(dca, 1e-12)
                tang += g[..., None] * np.stack([-rv[..., 1], rv[..., 0]], axis=-1) / max(dca, 1e-12)
    return (radial, tang)

# Evaluate every in-plane displacement basis at the requested real-space fractional points.
# Return the bases and descriptors used to weight them.
def xy_unit_bases(frac_xy: np.ndarray, table, cell: np.ndarray, coeff: dict, image_range: int=2) -> tuple[Dict[str, np.ndarray], KernelParameters]:
    df = _validate_highsym_table(table)
    C = np.asarray(cell, float)
    ca = _real_ca_centers(df)
    d = nearest_periodic_center_distance_A(ca, C)
    de, x = _size_coordinate(d)
    xy_cfg = coeff['xy']
    f = np.asarray(frac_xy, float)
    # Construct the broad radial and shear templates before adding narrower and angular
    # contributions.
    base_rad, base_tan = _base_broad_basis(f, ca, C, xy_cfg['base_sigma_Lm_fraction'], d, image_range)
    broad = float(xy_cfg['v1_broad_sigma_dca_fraction']) * d
    core = float(xy_cfg['v1_core_sigma_inf_A']) * math.tanh(float(xy_cfg['v1_core_sigma_linear_fraction']) * d / max(float(xy_cfg['v1_core_sigma_inf_A']), 1e-12))
    _rb, v1_tb, v1_tc, v1_rb_s3, v1_tb_c3 = _center_basis_points(f, ca, C, broad, core, image_range)
    # Build symmetry-oriented CA/AC centers and the associated localized core, wall-shell and
    # curl fields.
    cag = _ca_geometry(df, C)
    acg = _ac_geometry(df, C)
    pv2 = local_widths(df, C)
    v2_core = _core_dipole_basis(f, cag, C, pv2.core_sigma_A, image_range)
    v2_m6 = _m6_wall_shell_basis(f, cag, C, pv2.wall_radius_A, pv2.wall_sigma_A, image_range)
    v2_ac = _ac_local_curl_basis(f, acg, C, pv2.ac_sigma_A, image_range)
    desc = highsym_descriptors(df)
    relief = _relief_score(df)
    pars = KernelParameters(d, de, x, relief, float(desc['ca_relief']), float(desc['ac_selectivity']), float(desc['polygon_drive']), str(default_coefficient_path()))
    return ({'base_rad': base_rad, 'base_tan': base_tan, 'v1_tc': v1_tc, 'v1_rb_s3': v1_rb_s3, 'v1_tb': v1_tb, 'v1_tb_c3': v1_tb_c3, 'v2_core': v2_core, 'v2_m6': v2_m6, 'v2_ac': v2_ac}, pars)

# Weight the frozen spatial bases by cell size and registry contrast. Return the per-atom
# displacement (angstroms), component fields and diagnostics.
def calibrated_xy_points(frac_xy: np.ndarray, layer_sign: np.ndarray, table, cell: np.ndarray, image_range: int=2):
    # v1/v2 in frozen coefficient keys identify simultaneous basis terms, not solver options.
    coeff = load_coefficients()
    bases, pars = xy_unit_bases(frac_xy, table, cell, coeff, image_range=image_range)
    sign = np.asarray(layer_sign, float).reshape(-1)
    x = pars.size_x
    if len(sign) != len(np.asarray(frac_xy)):
        raise ValueError('layer_sign length mismatch')
    # Normalize the reference descriptors so each fitted term scales with its corresponding
    # stacking contrast.
    relief_scale = max(pars.relief_score, 0.0) / max(REF_RELIEF_SCORE, 1e-12)
    v2sc = {'v2_core': max(pars.ca_relief, 0.0) / max(REF_CA_RELIEF, 1e-12), 'v2_m6': max(pars.polygon_drive, 0.0) / max(REF_POLYGON_DRIVE, 1e-12), 'v2_ac': max(pars.ac_selectivity, 0.0) / max(REF_AC_SELECTIVITY, 1e-12)}
    common = np.zeros_like(np.asarray(frac_xy, float))
    relative = np.zeros_like(common)
    comps = {}
    for key, pair in coeff['xy']['terms'].items():
        bname, mode = key.split(':')
        amp = _linear(pair, x)
        if bname.startswith('v2_'):
            amp *= v2sc[bname]
        else:
            amp *= relief_scale
        u = amp * bases[bname]
        comps[key] = u
        if mode == 'common':
            common += u
        elif mode == 'relative':
            relative += u
        else:
            raise ValueError(mode)
    # Apply the common term identically to both layers and the relative term with opposite
    # signs.
    u = common + sign[:, None] * relative
    diag = {'common_rms_A': float(np.sqrt(np.mean(np.sum(common * common, axis=1)))), 'relative_rms_A': float(np.sqrt(np.mean(np.sum(relative * relative, axis=1)))), 'max_u_A': float(np.max(np.linalg.norm(u, axis=1)))}
    return (u, common, relative, comps, pars, diag)

# Separate iodine into inward and outward sheets relative to the rigid Cr plane of its own
# layer.
def atom_categories(symbol: np.ndarray, layer_sign: np.ndarray, z_rigid_A: np.ndarray) -> np.ndarray:
    sym = np.asarray(symbol).astype(str)
    sign = np.asarray(layer_sign, float)
    z = np.asarray(z_rigid_A, float)
    out = np.full(len(sym), 'Cr', dtype=object)
    for s in (-1.0, 1.0):
        cr = (sym == 'Cr') & (sign == s)
        if not np.any(cr):
            raise ValueError(f'No Cr atoms found in layer sign {s}')
        zcr = float(np.mean(z[cr]))
        ii = (sym == 'I') & (sign == s)
        inward = sign[ii] * (z[ii] - zcr) < 0.0
        idx = np.where(ii)[0]
        out[idx[inward]] = 'I_inner'
        out[idx[~inward]] = 'I_outer'
    return out

# Build common and signed relative vertical basis terms from reciprocal stars and the fitted
# nine-anchor height surface.
def _vertical_basis(frac_xy: np.ndarray, sign: np.ndarray, table) -> tuple[dict, np.ndarray]:
    f = np.asarray(frac_xy, float) % 1.0
    s = np.asarray(sign, float)
    q = -f % 1.0
    C10, S10 = c3_star(q, 1, 0)
    C11, S11 = c3_star(q, 1, 1)
    C22, S22 = c3_star(q, 2, 2)
    # Remove the constant height component before adding the separate relative constant term.
    h9, hcoef = smooth_height9_from_real_frac(f, table)
    H9 = h9 - float(hcoef[0])
    return ({'rel_const': s, 'rel_H9': s * H9, 'com_C11': C11, 'com_S10': S10, 'com_S11': S11, 'rel_C10': s * C10, 'rel_C11': s * C11, 'rel_S11': s * S11, 'com_C22': C22, 'com_S22': S22, 'rel_C22': s * C22, 'rel_S22': s * S22}, h9)

# Compute vertical displacement in angstroms for the input atoms using shared terms and
# size-dependent category amplitudes.
def calibrated_vertical_points(frac_xy: np.ndarray, layer_sign: np.ndarray, atom_category: np.ndarray, table, cell: np.ndarray):
    coeff = load_coefficients()
    C = np.asarray(cell, float)
    ca = _real_ca_centers(table)
    d = nearest_periodic_center_distance_A(ca, C)
    de, x = _size_coordinate(d)
    sign = np.asarray(layer_sign, float)
    cat = np.asarray(atom_category).astype(str)
    basis, h9 = _vertical_basis(frac_xy, sign, table)
    zcfg = coeff['z']
    dz = np.zeros(len(sign), float)
    comps = {}
    for name, amp in zcfg['shared_spatial_terms_A'].items():
        arr = float(amp) * basis[name]
        dz += arr
        comps[f'shared_{name}'] = arr
    # Add category-specific terms only to atoms in that category.
    for cname, cd in zcfg['category_terms'].items():
        mask = cat == cname
        if not np.any(mask):
            continue
        for term, pair in cd.items():
            amp = _linear(pair, x)
            arr = np.zeros(len(sign), float)
            arr[mask] = amp * basis[term][mask]
            dz += arr
            comps[f'{cname}_{term}'] = arr
    diag = {'d_ca_A': float(d), 'size_x': float(x), 'dz_rms_A': float(np.sqrt(np.mean(dz * dz))), 'dz_max_abs_A': float(np.max(np.abs(dz))), 'h9_min_A': float(np.min(h9)), 'h9_max_A': float(np.max(h9))}
    return (dz, comps, diag)
