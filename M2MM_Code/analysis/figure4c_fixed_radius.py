"""Extract the accepted Figure 4c observable from production radial_twist.csv.

Select each family's representative radial bin from the absolute 200 fs Total
response, then keep that bin fixed for every time and every channel. This small
release helper packages the final postprocessing definition; it does not change
the production structural model or smooth simulated samples.
"""
# Read the M2MM radial profiles to extract the published fixed-radius time traces.
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

FAMILIES = ('AA', 'AB_BA', 'AC', 'CA')
CHANNELS = ('direct', 'soft', 'total')


# Return the unsmoothed fixed-radius time series and a family-to-radius mapping from a
# production radial CSV table.
def extract(radial: pd.DataFrame, reference_time_fs: float = 200.0):
    required = {'family', 'channel', 'time_fs', 'r_A', 'delta_theta_deg'}
    if not required.issubset(radial.columns):
        raise ValueError(f'Missing columns: {sorted(required - set(radial.columns))}')
    # Keep the three time-dependent channels. GS and benchmark rows have a different reference.
    dynamic = radial[radial.channel.isin(CHANNELS)].copy()
    times = sorted(dynamic.time_fs.unique())
    result = pd.DataFrame({'time_fs': times})
    radii = {}
    for family in FAMILIES:
        selection = dynamic[(dynamic.family == family) & (dynamic.channel == 'total')
                            & np.isclose(dynamic.time_fs, reference_time_fs)]
        if selection.empty:
            raise ValueError(f'Missing {family} Total reference-time radial profile')
        # Select the radius from the largest absolute Total response, then retain the signed
        # samples at that radius.
        radius = float(selection.loc[selection.delta_theta_deg.abs().idxmax(), 'r_A'])
        radii[family] = radius
        for channel in CHANNELS:
            # Read each channel at the same radius and require exactly one sample at every
            # available time.
            points = dynamic[(dynamic.family == family) & (dynamic.channel == channel)
                             & np.isclose(dynamic.r_A, radius)].sort_values('time_fs')
            if points.time_fs.duplicated().any() or points.time_fs.tolist() != times:
                raise ValueError(f'Incomplete or duplicate samples for {family}/{channel}')
            result[f'{family}_{channel}_at_fixed_radius_deg'] = points.delta_theta_deg.to_numpy()
        # On a fixed annulus the signed linear response retains Direct plus Soft additivity.
        np.testing.assert_allclose(
            result[f'{family}_direct_at_fixed_radius_deg'] + result[f'{family}_soft_at_fixed_radius_deg'],
            result[f'{family}_total_at_fixed_radius_deg'], atol=2e-10, rtol=0)
    return result, radii


# Load the input CSV, extract the accepted Figure 4c time samples, and write the table and
# selected-radius summary.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('radial_csv', type=Path, help='Production radial_twist.csv for the time-series supercell')
    parser.add_argument('output_csv', type=Path, help='Destination for unsmoothed fixed-radius time samples')
    args = parser.parse_args()
    # Apply the final fixed-radius definition directly to the production radial profiles.
    table, radii = extract(pd.read_csv(args.radial_csv))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_csv, index=False, float_format='%.12g')
    print('Fixed radial-bin centers (angstroms):', radii)


if __name__ == '__main__':
    main()
