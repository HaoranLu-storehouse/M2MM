"""Frozen production mathematics. Only the accepted physical model is exposed."""
# Reduce local structural snapshots to symmetry-related registry shifts and scalar modes.
from __future__ import annotations
import math
import re
from itertools import permutations
from pathlib import Path
import numpy as np
import pandas as pd
C3 = np.array([[0.0, -1.0], [1.0, -1.0]])
MIRROR_Q12 = np.array([[0.0, 1.0], [1.0, 0.0]])
RAW_NOMINAL = {'AA': np.array([0.0, 0.0]), 'AB': np.array([1 / 3, 2 / 3]), 'AC': np.array([1 / 3, 1 / 3]), 'CA': np.array([2 / 3, 2 / 3])}
CODE_ANCHOR_FROM_FAMILY = {'AA': np.array([0.0, 0.0]), 'AB': np.array([1 / 3, 2 / 3]), 'AC': np.array([2 / 3, 2 / 3]), 'CA': np.array([1 / 3, 1 / 3])}

# Wrap fractional increments by subtracting their nearest integers.
def wrap_delta(x):
    return np.asarray(x, float) - np.round(np.asarray(x, float))

# Convert a raw absolute registry to the code's reversed, sign-changed component convention and
# wrap it into the unit cell.
def raw_to_code_q(s):
    s = np.asarray(s, float)
    return np.stack([-s[..., 1], -s[..., 0]], axis=-1) % 1.0

# Apply the raw-to-code transform to a registry increment without wrapping the signed result.
def raw_delta_to_code(ds):
    ds = np.asarray(ds, float)
    return np.stack([-ds[..., 1], -ds[..., 0]], axis=-1)

# Rotate a registry vector by k steps of the C3 operation in the snapshot anchor basis.
def c3(v, k=1):
    out = np.asarray(v, float)
    for _ in range(k % 3):
        out = C3 @ out
    return out

# Read a 16-atom LAMMPS atomic data file and return header provenance, the row-vector cell, and
# [id, type, x, y, z] records.
def parse_lammps_data(path: Path):
    lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    header = lines[0] if lines else ''
    mframe = re.search('source_frame=(\\d+)', header)
    miter = re.search('Iteration=([0-9eE+\\-.]+)', header)
    source_frame = int(mframe.group(1)) if mframe else None
    time_fs = float(miter.group(1)) if miter else None

    # Extract a named pair of box bounds from the standard LAMMPS header.
    def find_bound(tag):
        for line in lines:
            if line.strip().endswith(tag):
                sp = line.split()
                return (float(sp[0]), float(sp[1]))
        raise ValueError(f'Missing {tag} in {path}')
    xlo, xhi = find_bound('xlo xhi')
    ylo, yhi = find_bound('ylo yhi')
    zlo, zhi = find_bound('zlo zhi')
    xy = xz = yz = 0.0
    for line in lines:
        if line.strip().endswith('xy xz yz'):
            sp = line.split()
            xy, xz, yz = map(float, sp[:3])
            break
    cell = np.array([[xhi - xlo, 0.0, 0.0], [xy, yhi - ylo, 0.0], [xz, yz, zhi - zlo]], float)
    try:
        start = lines.index('Atoms # atomic') + 1
    except ValueError as exc:
        raise ValueError(f'Atoms # atomic section missing in {path}') from exc
    rows = []
    for line in lines[start:]:
        sp = line.split()
        if len(sp) < 5:
            continue
        try:
            rows.append((int(sp[0]), int(sp[1]), float(sp[2]), float(sp[3]), float(sp[4])))
        except ValueError:
            continue
    arr = np.array(rows, float)
    if len(arr) != 16:
        raise ValueError(f'Expected 16 atoms in {path}, got {len(arr)}')
    return (header, source_frame, time_fs, cell, arr)

# Construct a row-vector Cartesian cell and atom records from the supplied AA reference CIF.
def parse_reference_cif(path: Path):
    """Minimal P1 CIF parser for the validated 16-atom CrI3 AA template."""
    lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    vals = {}
    for line in lines:
        sp = line.split()
        if len(sp) >= 2 and sp[0] in {'_cell_length_a', '_cell_length_b', '_cell_length_c', '_cell_angle_alpha', '_cell_angle_beta', '_cell_angle_gamma'}:
            vals[sp[0]] = float(sp[1])
    needed = ['_cell_length_a', '_cell_length_b', '_cell_length_c', '_cell_angle_alpha', '_cell_angle_beta', '_cell_angle_gamma']
    if any((k not in vals for k in needed)):
        raise ValueError(f'Incomplete CIF cell in {path}')
    a, b, cc = (vals['_cell_length_a'], vals['_cell_length_b'], vals['_cell_length_c'])
    alpha = math.radians(vals['_cell_angle_alpha'])
    beta = math.radians(vals['_cell_angle_beta'])
    gamma = math.radians(vals['_cell_angle_gamma'])
    va = np.array([a, 0.0, 0.0])
    vb = np.array([b * math.cos(gamma), b * math.sin(gamma), 0.0])
    cx = cc * math.cos(beta)
    cy = cc * (math.cos(alpha) - math.cos(beta) * math.cos(gamma)) / math.sin(gamma)
    cz2 = max(cc * cc - cx * cx - cy * cy, 0.0)
    vc = np.array([cx, cy, math.sqrt(cz2)])
    cell = np.stack([va, vb, vc])
    atoms = []
    for line in lines:
        sp = line.split()
        if len(sp) >= 5 and sp[1] in {'I', 'Cr'}:
            try:
                # Convert fractional CIF positions to Cartesian coordinates for the same mode
                # extractor used on snapshots.
                frac = np.array(list(map(float, sp[2:5])), float)
            except ValueError:
                continue
            atoms.append((sp[0], sp[1], frac @ cell))
    if len(atoms) != 16:
        raise ValueError(f'Expected 16 atoms in reference CIF {path}, got {len(atoms)}')
    rows = []
    type_map = {'Cr': 1, 'I': 2}
    for i, (_, sym, xyz) in enumerate(atoms, 1):
        rows.append((i, type_map[sym], xyz[0], xyz[1], xyz[2]))
    return (cell, np.asarray(rows, float))

# Return the shortest k Cr-to-I vectors per Cr, including in-plane periodic images of the
# same-layer iodine.
def periodic_neighbour_vectors(cr: np.ndarray, iod: np.ndarray, cell: np.ndarray, k=6):
    """Return k shortest same-layer Cr->I vectors under 2D PBC, no scipy required."""
    shifts = [a * cell[0] + b * cell[1] for a in (-1, 0, 1) for b in (-1, 0, 1)]
    image_i = np.concatenate([iod + sh for sh in shifts], axis=0)
    vec = image_i[None, :, :] - cr[:, None, :]
    dist = np.linalg.norm(vec, axis=-1)
    idx = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
    picked = np.take_along_axis(vec, idx[:, :, None], axis=1)
    pdist = np.linalg.norm(picked, axis=-1)
    order = np.argsort(pdist, axis=1)
    picked = np.take_along_axis(picked, order[:, :, None], axis=1)
    return picked

# Extract Cr-plane spacing, inner and outer iodine offsets, layer thickness, and Cr-I bond
# statistics from the 4 Cr / 12 I cell.
def structural_modes(cell: np.ndarray, atoms: np.ndarray):
    I = atoms[atoms[:, 1] == 2][:, 2:5]
    Cr = atoms[atoms[:, 1] == 1][:, 2:5]
    if len(I) != 12 or len(Cr) != 4:
        raise ValueError(f'Expected Cr4 I12; got Cr{len(Cr)} I{len(I)}')
    # Order the atoms by z to identify the two Cr planes and four iodine sheets.
    I = I[np.argsort(I[:, 2])]
    Cr = Cr[np.argsort(Cr[:, 2])]
    ip = [I[k:k + 3] for k in range(0, 12, 3)]
    iz = [float(x[:, 2].mean()) for x in ip]
    cz = [float(Cr[:2, 2].mean()), float(Cr[2:, 2].mean())]
    inner = 0.5 * (iz[1] - cz[0] + (cz[1] - iz[2]))
    outer = 0.5 * (cz[0] - iz[0] + (iz[3] - cz[1]))
    thickness = 0.5 * (iz[1] - iz[0] + (iz[3] - iz[2]))
    bond_vecs = []
    zmid = 0.5 * (cz[0] + cz[1])
    for cr_layer, i_layer in [(Cr[Cr[:, 2] < zmid], I[I[:, 2] < zmid]), (Cr[Cr[:, 2] > zmid], I[I[:, 2] > zmid])]:
        # Average the six nearest same-layer Cr-I bonds per chromium with in-plane periodic
        # images.
        bond_vecs.append(periodic_neighbour_vectors(cr_layer, i_layer, cell, k=6))
    bv = np.concatenate(bond_vecs, axis=0).reshape(-1, 3)
    d = np.linalg.norm(bv, axis=1)
    dz = np.abs(bv[:, 2])
    dxy = np.linalg.norm(bv[:, :2], axis=1)
    return {'innerI_gap_A': iz[2] - iz[1], 'Cr_plane_gap_A': cz[1] - cz[0], 'lower_I_plane_thickness_A': iz[1] - iz[0], 'upper_I_plane_thickness_A': iz[3] - iz[2], 'layer_thickness_A': thickness, 'inner_CrI_zproj_A': inner, 'outer_CrI_zproj_A': outer, 'cri_bond_A': float(np.mean(d)), 'cri_bond_zproj_A': float(np.mean(dz)), 'cri_bond_xyproj_A': float(np.mean(dxy)), 'cri_bond_std_A': float(np.std(d)), 'lower_Cr_plane_z_A': cz[0], 'upper_Cr_plane_z_A': cz[1]}

# Resolve the two Cr pairings across the layers and estimate the periodic mean registry shift
# relative to the raw nominal stacking.
def best_registry_from_cr(cr_xyz, cell2, nominal_raw):
    cr = cr_xyz[np.argsort(cr_xyz[:, 2])]
    lower, upper = (cr[:2], cr[2:])
    inv = np.linalg.inv(cell2)
    flo = lower[:, :2] @ inv % 1.0
    fup = upper[:, :2] @ inv % 1.0
    best = None
    for perm in permutations(range(2)):
        residual = []
        for i, j in enumerate(perm):
            residual.append(wrap_delta(fup[j] - flo[i] - nominal_raw))
        residual = np.array(residual)
        mean = residual.mean(axis=0)
        nonrigid = residual - mean
        nonrigid_cart = nonrigid @ cell2
        rms = float(np.sqrt(np.mean(np.sum(nonrigid_cart ** 2, axis=1))))
        # Prefer the pairing with the smallest nonrigid residue, with a small penalty for a
        # larger mean shift.
        score = rms + 0.0001 * float(np.linalg.norm(mean))
        if best is None or score < best[0]:
            best = (score, perm, mean, nonrigid_cart)
    _, perm, delta_s, nonrigid_cart = best
    s_obs = (nominal_raw + delta_s) % 1.0
    return {'pairing': list(perm), 'delta_s_raw': delta_s, 's_obs_raw': s_obs, 'q_obs_code': raw_to_code_q(s_obs), 'delta_q_code': raw_delta_to_code(delta_s), 'cr_nonrigid_xy_rms_A': float(np.sqrt(np.mean(np.sum(nonrigid_cart ** 2, axis=1))))}

# Combine the local structural modes, registry shift and source metadata into one record for a
# stacking-family snapshot.
def descriptor_from_lammps(family: str, path: Path):
    header, frame, time_fs, cell, atoms = parse_lammps_data(path)
    modes = structural_modes(cell, atoms)
    Cr = atoms[atoms[:, 1] == 1][:, 2:5]
    # Find the Cr pairing in the raw snapshot frame, then express the observed registry shift in
    # the code anchor frame.
    reg = best_registry_from_cr(Cr, cell[:2, :2], RAW_NOMINAL[family])
    q_nom = CODE_ANCHOR_FROM_FAMILY[family]
    dq = wrap_delta(reg['q_obs_code'] - q_nom)
    return {'family': family, 'source_file': str(path), 'header': header, 'source_frame': frame, 'time_fs_file': time_fs, 'cell_a1_x_A': cell[0, 0], 'cell_a1_y_A': cell[0, 1], 'cell_a2_x_A': cell[1, 0], 'cell_a2_y_A': cell[1, 1], **modes, 'raw_nominal_s1': RAW_NOMINAL[family][0], 'raw_nominal_s2': RAW_NOMINAL[family][1], 'raw_observed_s1': reg['s_obs_raw'][0], 'raw_observed_s2': reg['s_obs_raw'][1], 'code_anchor_u1': q_nom[0], 'code_anchor_u2': q_nom[1], 'code_observed_q1': reg['q_obs_code'][0], 'code_observed_q2': reg['q_obs_code'][1], 'delta_q1_raw_snapshot': dq[0], 'delta_q2_raw_snapshot': dq[1], 'cr_nonrigid_xy_rms_A': reg['cr_nonrigid_xy_rms_A'], 'cr_pairing': str(reg['pairing'])}

# Load the reference structure by format and reduce it to the same scalar mode dictionary used
# for snapshots.
def reference_modes_from_file(path: Path):
    suffix = path.suffix.lower()
    if suffix == '.cif':
        cell, atoms = parse_reference_cif(path)
        return structural_modes(cell, atoms)
    _, _, _, cell, atoms = parse_lammps_data(path)
    return structural_modes(cell, atoms)

# Attach GS bond modes from a common intralayer reference and GS heights from the
# family-specific anchors. Compute the changes and dimensionless photoexpansion strain.
def add_references(desc: pd.DataFrame, gs: pd.DataFrame, common_ref: dict):
    gs_h = {str(r.label): float(r.height) for r in gs.itertuples(index=False)}
    fam_gs_h = {'AA': gs_h['AA'], 'AB': gs_h['AB'], 'AC': gs_h['AC3'], 'CA': gs_h['CA1']}
    rows = []
    for r in desc.to_dict('records'):
        fam = r['family']
        ref = common_ref
        r['gs_reference_mode'] = 'common_intralayer_reference'
        r['gs_height_A'] = fam_gs_h[fam]
        for key in ['cri_bond_A', 'cri_bond_zproj_A', 'cri_bond_xyproj_A', 'inner_CrI_zproj_A', 'outer_CrI_zproj_A', 'layer_thickness_A']:
            r[f'gs_{key}'] = float(ref[key])
            r[f'delta_{key}'] = float(r[key] - ref[key])
        r['photoexpansion_strain'] = r['delta_cri_bond_A'] / r['gs_cri_bond_A']
        r['photoexpansion_percent'] = 100.0 * r['photoexpansion_strain']
        # Convert the reference inner-I gap to a Cr-plane gap using both inner Cr-I offsets.
        r['gs_Cr_plane_gap_A'] = r['gs_height_A'] + 2.0 * r['gs_inner_CrI_zproj_A']
        r['delta_Cr_plane_gap_A'] = r['Cr_plane_gap_A'] - r['gs_Cr_plane_gap_A']
        r['delta_height_A'] = r['innerI_gap_A'] - r['gs_height_A']
        r['height_decomposition_residual_A'] = r['delta_Cr_plane_gap_A'] - 2.0 * r['delta_inner_CrI_zproj_A'] - r['delta_height_A']
        rows.append(r)
    return pd.DataFrame(rows)

# Map four family records to nine GS anchor positions. Copy scalar modes across equivalent sites
# and project the vector shifts conservatively by symmetry.
def build_9point(desc: pd.DataFrame, gs: pd.DataFrame):
    vector_policy = 'c3v_conservative'
    d = {r.family: r for r in desc.itertuples(index=False)}
    gs = gs.copy()
    gs['label'] = gs['label'].astype(str)
    out = []
    rawdq = {f: np.array([getattr(d[f], 'delta_q1_raw_snapshot'), getattr(d[f], 'delta_q2_raw_snapshot')], float) for f in ['AA', 'AB', 'AC', 'CA']}
    vec = {}
    vec['AA'] = np.zeros(2)
    vec['AB'] = np.zeros(2)
    vec['BA'] = np.zeros(2)
    # Average mirror-related vector components to form the AC and CA seeds before rotating them
    # to the other equivalent sites.
    ac_seed = 0.5 * (rawdq['AC'] + rawdq['AC'] @ MIRROR_Q12.T)
    ca_seed = 0.5 * (rawdq['CA'] + rawdq['CA'] @ MIRROR_Q12.T)
    vec['AC3'] = ac_seed
    vec['AC1'] = c3(vec['AC3'], 1)
    vec['AC2'] = c3(vec['AC3'], 2)
    vec['CA1'] = ca_seed
    vec['CA2'] = c3(vec['CA1'], 1)
    vec['CA3'] = c3(vec['CA1'], 2)
    scalar_fields = ['innerI_gap_A', 'delta_height_A', 'Cr_plane_gap_A', 'gs_Cr_plane_gap_A', 'delta_Cr_plane_gap_A', 'cri_bond_A', 'gs_cri_bond_A', 'delta_cri_bond_A', 'cri_bond_zproj_A', 'gs_cri_bond_zproj_A', 'delta_cri_bond_zproj_A', 'cri_bond_xyproj_A', 'gs_cri_bond_xyproj_A', 'delta_cri_bond_xyproj_A', 'inner_CrI_zproj_A', 'gs_inner_CrI_zproj_A', 'delta_inner_CrI_zproj_A', 'outer_CrI_zproj_A', 'gs_outer_CrI_zproj_A', 'delta_outer_CrI_zproj_A', 'layer_thickness_A', 'gs_layer_thickness_A', 'delta_layer_thickness_A', 'photoexpansion_strain', 'photoexpansion_percent']
    for r in gs.itertuples(index=False):
        lab = str(r.label)
        u = lab.upper()
        if u.startswith('AA'):
            fam = 'AA'
        elif u in {'AB', 'BA'}:
            fam = 'AB'
        elif u.startswith('AC'):
            fam = 'AC'
        elif u.startswith('CA'):
            fam = 'CA'
        else:
            raise ValueError(f'Unknown label {lab}')
        # Use the corresponding family snapshot for each anchor, while retaining that anchor's
        # registry label and projected shift.
        src = d[fam]
        row = {'u1': float(r.u1), 'u2': float(r.u2), 'label': lab, 'gs_energy': float(r.energy), 'gs_height_A': float(r.height), 'delta_q1': float(vec[lab][0]), 'delta_q2': float(vec[lab][1]), 'source_family': fam, 'source_time_fs': float(getattr(src, 'time_fs_file')), 'vector_projection_policy': vector_policy, 'gs_reference_mode': str(getattr(src, 'gs_reference_mode'))}
        for key in scalar_fields:
            row[key] = float(getattr(src, key))
        row['gs_height_A'] = float(r.height)
        row['neq_height_A'] = row['innerI_gap_A']
        out.append(row)
    return pd.DataFrame(out)
