# M2MM for twisted bilayer CrI₃

This source archive accompanies the CrI₃ manuscript. It contains the production
M2MM solver with annotated Python source, four frozen parameter
files, two material reference files, and the postprocessing script for the
accepted Figure 4c. The published configuration uses `p = 4`, `G = 1`, a
256 × 256 grid, and commensurate pairs `(m, n) = (m, m − 1)` with
`m = 7, …, 19`.

The solver projects supplied local structural snapshots onto a reconstructed moiré
bilayer and computes structural observables. A physical rerun requires the
original rigid supercells and local snapshot data. The companion `Plot_Data/`
and `Structures/` directories in the publication deposit provide plotted values
and paired GS POSCAR structures. Full trajectories, input supercell NPZ files,
DPMD model binaries, and a Python environment require separate access.

## Installation and first checks

Unzip the archive and run the commands from the directory containing
`README.md`. Python 3.10 or newer is required. The source resolves its default
input and output paths relative to its own package directory.

```sh
python -m venv .venv
```

Activate the environment using `source .venv/bin/activate` (POSIX shell) or
`& .\.venv\Scripts\Activate.ps1` (Windows PowerShell). Install the dependencies and inspect the command-line options.

```sh
python -m pip install -r requirements.txt
python code/run.py --help
python analysis/figure4c_fixed_radius.py --help
```

`requirements.txt` specifies minimum dependency versions. The recorded
production environment was Python 3.14.0 with NumPy 2.5.1, pandas 3.0.5,
SciPy 1.18.0, and Matplotlib 3.11.1.

## Input layout

Place the external data in this layout inside the extracted source tree. The
four families shown are the complete set required at each task time.

```text
inputs/
  reference/
    AA_GS.cif
    stacking_anchors.csv
  rigid/
    m14n13.npz
    …
  benchmark/
    m14n13.npz
    …
  snapshots/
    AA/AA-p00000
    AB/AB-p00000
    AC/AC-p00000
    CA/CA-p00000
    …
```

### Rigid and benchmark supercells

| File and key | Contents |
| --- | --- |
| `rigid/m{m}n{m-1}.npz` → `cell` | 3 × 3 array with lattice vectors as rows, in Å. The first two rows define the in-plane cell. |
| `atom_id`, `basis_label` | One ID and basis label per atom, in atom order. |
| `layer`, `symbol` | One string per atom. Layers are `bottom` or `top` and symbols are `Cr` or `I`. |
| `site_role_template` | One of `Cr`, `I_inner`, or `I_outer` for each atom. Inward/outward refer to the atom's position relative to its own Cr plane and the interlayer gap. |
| `x_rigid_A`, `y_rigid_A`, `z_rigid_A` | Three one-dimensional arrays of rigid Cartesian coordinates in Å, in the same atom order. |
| `benchmark/m{m}n{m-1}.npz` → `xyz`, `atom_id` | Optional matched benchmark. `xyz` is N × 3 Cartesian Å. The loader requires exact ordered ID agreement and uses the rigid supercell lattice. |

The original benchmark NPZ files also store `cell` and `mapping_max_A` as
provenance fields. The publication POSCAR files provide coordinates and species
ordering, while the solver's rigid NPZ additionally requires matched atom IDs,
layer labels, and site roles.

### Local structural snapshots

- Supply one LAMMPS atomic data file per family (AA, AB, AC and CA) and per
  requested task time. Use `inputs/snapshots/{family}/{family}-p{10*t:05d}`
  with `t` in fs. For example, the 200 fs file for AC is
  `inputs/snapshots/AC/AC-p02000`.
- The parser expects box bounds `xlo xhi`, `ylo yhi`, and `zlo zhi`, and
  reads the optional `xy xz yz` tilt factors. The `Atoms # atomic` section
  contains 16 rows with `id type x y z` as the first five fields. Type 1 is
  Cr (four atoms) and type 2 is I (twelve atoms). Use the original distance
  units (Å) and bilayer geometry.
- Keep the original header's `Iteration` value for the source-time column.
  The parser also records `source_frame` when present. The filename defines
  the task time, including for AC, whose source clock can be offset.
- Supported task times are 0, 10, …, 200 fs. All four 0 fs files are required,
  including when running only one later time.

The bundled `AA_GS.cif` is the common intralayer GS reference used to extract
bond lengths and layer geometry. `stacking_anchors.csv` supplies nine
fractional registry anchors, GS relative energies (meV), and GS inner-I gaps
(Å). It also provides the family-specific height references for snapshot
descriptors.

## Running a projection

With the rigid and snapshot inputs in place, the following commands run and
validate one commensurate cell at both endpoints.

```sh
python code/run.py --m 14 --times 0 200
python code/validate.py
```

`--m` and `--times` accept space-separated lists. The runner automatically
includes 0 fs and checks that all selected cases and times are available before
it starts. Omitting `--m` selects supported cases with a rigid NPZ. Omitting
`--times` uses all complete task times for `m = 14`, and the available
0 and 200 fs endpoints for the other cases. Prepare snapshots at all 21 task
times before running the full Figure 4 time series. Prepare all 13 cases at
both endpoints for the full Figure 5 angle series.

`validate.py` uses saved projection outputs and their corresponding rigid
inputs. It checks contact distances, exact preservation of Cr under iodine
correction, periodicity, domain fractions, zero-reference fields, and channel
additivity. Add `--grid` to compare 256 and 512 grids for available cases
`m = 7, 14, 19`. The 200 fs part of that check rebuilds the Total state using
the four corresponding snapshots.

After projection, collect shared plotting tables and render the production
diagnostic plots.

```sh
python code/collect.py
python code/plots.py
```

Include matched benchmarks for the Figure 2 model–DPMD comparisons.
`plots.py --domains-only` reads saved `m14n13` Total fields and draws the
available maps among 0, 50, 100, 150 and 200 fs. Figure 3 trajectory data are
distributed in the companion workbooks. `code/package.py` is the historical
production packaging utility and expects the original tree with its scripts,
tests and selected sample inputs.

## How the calculation is organized

1. **Ground state.** `run_angle()` calls `gs_structure()` to apply the
   frozen in-plane and vertical GS kernel to the rigid bilayer. The model
   adds the size-dependent in-plane Fourier residual and then the iodine
   internal-mode correction. The optional benchmark enters only the comparison
   and benchmark observables.
2. **Local snapshot descriptors.** `snapshot()` reads the four structural
   cells, extracts registry and bond/height changes, and expands them onto
   nine stacking anchors. It records both task time and source metadata.
3. **Photoresponse.** `response()` evaluates the interpolants at the GS
   registry sampled at the atoms. The Direct channel contains registry
   motion and the snapshot-driven vertical response. The Soft channel
   scales the GS relative in-plane displacement by
   `G × ((1 + photoexpansion_strain)^p − 1)`. Total is the pointwise sum
   of Direct and Soft displacements. Each response is added to GS to form
   the respective channel structure.
4. **Material-grid observables.** `material_fields()` interpolates Cr
   displacement on the fixed rigid-coordinate grid. It computes relative
   displacement as top minus bottom and the local twist as half the in-plane
   curl, reported in degrees. The absolute material fields are relative to
   the rigid structure. A `delta0` field subtracts the same channel's
   0 fs response. The three channel changes add pointwise. RMS takes the
   norm after field construction, so each channel has its own RMS.
5. **Domains and walls.** `phase_field()` evaluates Eulerian registry using
   the current Cr positions. The classifier uses registry distance and its
   gradient penalty. Integer map labels 0–5 are AA, AB, BA, AC, CA and
   `Wall` (DW). Integrated area fractions use the entire periodic cell as
   denominator. Reported AB/BA areas add AB and BA. Area changes are
   percentage-point differences from each channel's own 0 fs area.

### Source map

| File | Where to start |
| --- | --- |
| `code/run.py` | `run_angle()` and its `record()` helper coordinate the workflow and save each state. |
| `code/model.py` | `gs_structure()`, `snapshot()`, and `response()` are the main model interfaces. |
| `code/geometry.py`, `code/common.py` | Periodic interpolation, registry and material fields, input loading, atom coordinates and output I/O. |
| `code/_kernel.py`, `_broad.py`, `_local.py`, `_height.py` | GS basis construction, frozen coefficients, local geometry and the GS height surface. |
| `code/iodine.py`, `code/_fourier.py` | Iodine-only symmetry-projected internal modes and periodic snapshot interpolants, respectively. |
| `code/_snapshot.py` | Snapshot and CIF parsers, registry pairing, GS references, and expansion onto the nine anchors. |
| `code/observables.py` | GS centers, radial averages, wall widths, and structural similarity. |
| `code/collect.py`, `code/plots.py`, `code/validate.py` | Shared figure tables, diagnostic plots and numerical checks. |
| `analysis/figure4c_fixed_radius.py` | Accepted fixed-radius Figure 4c time samples. |

The four model files define run settings and classifier parameters
(`config.json`), GS kernel coefficients (`gs_kernel.json`), and the
coefficients of the size-dependent in-plane residual (`xy_residual.json`)
and iodine-only internal modes (`iodine_internal.json`).

## Output files and conventions

| Location | Contents |
| --- | --- |
| `results/snapshots/{t:03d}fs_{descriptors,anchors}.csv` | One row per input family or per expanded anchor, respectively. |
| `results/{case}/structures/{state}/` | `atoms.csv.gz` in atom order and `POSCAR.vasp` with Cr then I. States include `GS`, optional `benchmark`, and names such as `200fs_total`. |
| `results/{case}/fields/{state}.npz` | Periodic grid, registry, domain labels, wall skeleton, relative material displacement and twist. Time-dependent states include matching 0 fs deltas. GS, benchmark and Total also include inner-I gap and the GS stacking potential evaluated at the current registry. |
| `results/{case}/statistics.csv`, `domain_area.csv` | Global rotation/displacement summaries, mask-based wall width, and family populations as fractions, percent and Å². |
| `results/{case}/centers.csv`, `radial_twist.csv`, `theta_peak.csv` | GS center coordinates, signed radial averages, and the diagnostic per-state maximum of the absolute radial change. |
| `results/{case}/wall_transects.csv`, `similarity.csv` | Path-specific width and fit diagnostics, and optional GS–benchmark similarity. |
| `results/{case}/run_manifest.json`, `results/validation/` | Model hashes used by each run and reports produced by validation and collection. |
| `paper_data/`, `figures/` | Collected plotting tables, field exports, rendered PNG/SVG panels and a map styling audit. |

Regular-grid arrays written in NPZ files and map tables have the first
fractional index outermost and the second innermost. Reshape a scalar field
to `(256, 256)` to recover the grid ordering. Coordinates and displacements
use Å, twist uses degrees, and time uses fs. The `u_relative` key is derived
from the current structure's registry interpolation. The `u_material` and
`theta_material_deg` keys use the fixed material grid.

The global DW width `wall_width_A` is the integrated wall area divided by
the physical length of its periodic skeleton. Transect widths describe
individual center-to-center profiles. The CA-filtered core-gap mean in
`paper_data/Figure5/wall_widths_wide.csv` excludes transects with a CA
endpoint, keeps AC and zero-valued measurements, and skips missing widths.

## Reproducing the accepted Figure 4c samples

The command below extracts the fixed-radius samples from the complete
`m14n13` radial output.

```sh
python analysis/figure4c_fixed_radius.py results/m14n13/radial_twist.csv paper_data/Figure4/fixed_radius_samples.csv
```

For each family, the helper selects the bin center with maximum
`abs(delta_theta_deg)` in the 200 fs Total profile. It extracts signed values
at that same center for every supplied time and all three channels. The
published radii are 1 Å for AA, AB/BA and CA, and 3 Å for AC. Radial averages
use annuli centered at the GS material-coordinate registry centers. The
`radial_peak_response` generated by the historical plotting workflow reports
a moving per-state peak.

The helper writes one row per task time and one column per family/channel.
The corresponding companion sheets in `Plot_Data/Figure4.xlsx` are
`c_Fixed_radius_samples` for numerical samples and `c_Fixed_radius_curves`
for the 501-point PCHIP display curves.

## Provenance

This annotated edition adds comments and documentation to the archived Python
source. `source_manifest.json` records the SHA-256 digests and byte sizes of
the files shipped here, alongside the original digests of annotated Python
files covered by the production manifest. The parameter JSONs and material
references retain their original file hashes. The Figure 4c helper is listed
alongside the other annotated sources. The manifest excludes its own hash. The archive redistributes no third-party
simulation software. The authors supply the license and repository URL at
publication.
