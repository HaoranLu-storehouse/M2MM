"""One source of truth for Figures 2/4/5; plot-ready columns and cross-checks."""
from common import *
import re

WALL_STATES = ['GS', 'benchmark'] + [
    f'{t:03d}fs_{ch}' for t in (0, 200) for ch in ('direct', 'soft', 'total')
]

def core_gap_excluding_ca(transects):
    """Arithmetic mean of recorded core gaps with neither endpoint in CA.

    AC is retained. Zero gaps are measurements, not missing data. This is an
    endpoint-family filter, not a new spatial exclusion around CA registry sites.
    """
    endpoints = []
    for pair in transects['pair']:
        match = re.fullmatch(r'(AA|AB|BA|AC|CA)\d*-(AA|AB|BA|AC|CA)\d*', str(pair))
        if match is None:
            raise ValueError(f'Unknown wall transect endpoint labels: {pair!r}')
        endpoints.append(match.groups())
    if transects['pair'].duplicated().any():
        raise ValueError('Duplicate wall transect pairs within one angle/state')
    excluded = np.array(['CA' in pair for pair in endpoints], dtype=bool)
    values = pd.to_numeric(transects['core_mask_gap_A'], errors='raise').to_numpy(float)
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError('Core gaps must be nonnegative finite values or missing')
    valid = ~excluded & ~np.isnan(values)
    return dict(
        core_gap_excluding_CA_mean_A=float(values[valid].mean()) if valid.any() else np.nan,
        n_paths_total=len(values),
        n_paths_excluded_CA=int(excluded.sum()),
        n_paths_retained=int((~excluded).sum()),
        n_valid_paths=int(valid.sum()),
        included_pairs=transects.loc[~excluded, 'pair'].tolist(),
        excluded_pairs=transects.loc[excluded, 'pair'].tolist(),
    )

def wall_widths_wide(statistics, transects):
    """Preserve the existing 34 columns and append the eight CA-filtered means."""
    rows, audit = [], []
    for m, group in statistics.groupby('m'):
        row = dict(theta_deg=theta(m), m=m)
        extra = {}
        for state in WALL_STATES:
            record = group[group.state.eq(state)]
            if len(record) == 0:
                for suffix in ('A_over_L_A','registry_10_90_mean_A','core_gap_mean_A','isolated_wall_all_identifiable'):
                    row[state+'_'+suffix] = np.nan
                extra[state+'_core_gap_excluding_CA_mean_A'] = np.nan
                audit.append(dict(m=int(m),state=state,available=False))
                continue
            if len(record) != 1:
                raise ValueError(f'Expected one statistics row for m={m}, state={state}')
            tt = transects[(transects.m == m) & transects.state.eq(state)]
            if tt.empty:
                raise ValueError(f'Missing wall transects for m={m}, state={state}')
            row[state+'_A_over_L_A'] = record.iloc[0].wall_width_A
            row[state+'_registry_10_90_mean_A'] = tt.width_10_90_A.mean()
            row[state+'_core_gap_mean_A'] = tt.core_mask_gap_A.mean()
            row[state+'_isolated_wall_all_identifiable'] = bool(tt.isolated_wall_identifiable.all())
            summary = core_gap_excluding_ca(tt)
            extra[state+'_core_gap_excluding_CA_mean_A'] = summary['core_gap_excluding_CA_mean_A']
            audit.append(dict(m=int(m), state=state, **{
                key: (None if isinstance(value, float) and np.isnan(value) else value)
                for key, value in summary.items()
            }))
        row.update(extra)
        rows.append(row)
    report = dict(
        excluded_family='CA', exclusion_scope='either endpoint family, not spatial proximity',
        unit='angstrom', averaging='unweighted arithmetic mean; zero retained; missing skipped',
        no_valid_paths='CSV blank and JSON null, never zero',
        groups=audit,
    )
    return pd.DataFrame(rows).sort_values('theta_deg'), report

# Pivot absolute and 0 fs-relative radial profiles by family for each channel at the available
# 0, 100, and 200 fs snapshots.
def wide_radial(d,dest):
    for ch in ('direct','soft','total'):
        s=d[(d.channel==ch)&d.time_fs.isin([0,100,200])]
        for t,g in s.groupby('time_fs'):
            out=g.pivot(index='r_A',columns='family',values='theta_deg').reindex(columns=['AA','AB_BA','AC','CA']).reset_index()
            out.columns=['r_A']+[x+'_theta_deg' for x in out.columns[1:]];table(out,dest/f'radial_twist_{int(t):03d}fs_{ch}.csv')
            delta=g.pivot(index='r_A',columns='family',values='delta_theta_deg').reindex(columns=['AA','AB_BA','AC','CA']).reset_index()
            delta.columns=['r_A']+[x+'_delta_theta_deg' for x in delta.columns[1:]];table(delta,dest/f'radial_delta_twist_{int(t):03d}fs_{ch}.csv')
        if len(s):
            s=s.assign(column=s.family+'_'+s.time_fs.astype(int).astype(str)+'fs_theta_deg')
            table(s.pivot(index='r_A',columns='column',values='theta_deg').reset_index(),dest/f'radial_twist_0_100_200fs_{ch}.csv')

# Aggregate per-case CSVs into common figure tables and write cross-figure consistency and
# domain-wall audits.
def main():
    names=['statistics','domain_area','wall_transects','radial_twist','theta_peak','similarity'];data={}
    ms=available_result_cases()
    if not ms:raise RuntimeError('No result cases; run code/run.py first.')
    models={p.name:sha(p) for p in sorted((ROOT/'model').glob('*.json'))}
    for m in ms:
        manifest=json.loads((RESULT/case(m)/'run_manifest.json').read_text(encoding='utf8'))
        # Reject a mixed set of run outputs if a case was computed with different frozen
        # parameter files.
        if manifest['models']!=models:raise RuntimeError(f'Model mismatch for {case(m)}; recompute that case before collecting.')
    for name in names:
        rows=[]
        for m in ms:
            p=RESULT/case(m)/f'{name}.csv'
            if not p.exists():raise RuntimeError('Missing complete angle calculation: '+str(p))
            d=pd.read_csv(p)
            if 'm' not in d:d.insert(0,'m',m);d.insert(1,'theta_nominal_deg',theta(m))
            rows.append(d)
        data[name]=pd.concat(rows,ignore_index=True)
    # Subtract the matching family and channel at 0 fs to express area changes in percentage
    # points.
    a=data['domain_area'];a['delta_area_pp']=np.nan
    for (m,ch),g in a[a.channel.isin(['direct','soft','total'])].groupby(['m','channel']):
        base=g[g.time_fs==0].set_index('family').area_percent
        a.loc[g.index,'delta_area_pp']=g.area_percent.to_numpy()-g.family.map(base).to_numpy()
    # Derive widths and statistics deltas against the SAME channel at 0 fs.
    st=data['statistics']
    st['delta_wall_width_A']=np.nan
    for (m,ch),g in st[st.channel.isin(['direct','soft','total'])].groupby(['m','channel']):
        st.loc[g.index,'delta_wall_width_A']=g.wall_width_A-g[g.time_fs==0].wall_width_A.iloc[0]
    for name,d in data.items():
        if 'state' in d:
            # Generate the cross-angle tables from GS, benchmark, and endpoints. Retain the full
            # m=14 time series for Figure 4.
            f5=d[d.state.isin(['GS','benchmark'])|d.time_fs.isin([0,200])];f4=d[d.m==14]
            table(f5,PAPER/f'Figure5/{name}.csv');table(f4,PAPER/f'Figure4/{name}.csv')
        else:table(d,PAPER/'Figure2/structure_similarity.csv')
    table(a[a.state.isin(['GS','benchmark'])],PAPER/'Figure2/domain_area.csv')
    # Export radial profiles in both long and plotting-ready forms. Figure 4c's accepted
    # fixed-radius reduction is a separate release script.
    wide_radial(data['radial_twist'][data['radial_twist'].m==14],PAPER/'Figure4/radial')
    f2=[];f5=[];maes=[]
    for m,g in a.groupby('m'):
        row=dict(m=m,case=case(m),theta_deg=theta(m));r5=row.copy()
        for fam in FAMILIES+['AB_BA']:
            # Combine AB and BA once for the reported AB_BA series, preserving the original
            # classifier categories.
            gg=g[g.family.isin(['AB','BA'])] if fam=='AB_BA' else g[g.family==fam]
            values=gg.groupby('state').area_percent.sum()
            row[fam+'_prediction_percent']=values['GS'];row[fam+'_benchmark_percent']=values.get('benchmark',np.nan)
            r5[fam+'_GS_percent']=values['GS']
            for t in (0,200):
                for ch in ('direct','soft','total'):r5[f'{fam}_{t}fs_{ch}_percent']=values.get(f'{t:03d}fs_{ch}',np.nan)
            r5[fam+'_delta_total_pp']=values.get('200fs_total',np.nan)-values['000fs_total']
        f2.append(row);f5.append(r5)
    f2=pd.DataFrame(f2).sort_values('theta_deg');f5=pd.DataFrame(f5).sort_values('theta_deg')
    table(f2,PAPER/'Figure2/domain_area_wide.csv');table(f5,PAPER/'Figure5/domain_area_0to200fs_wide.csv')
    for fam in FAMILIES:maes.append(dict(family=fam,MAE_pp=float(abs(f2[fam+'_prediction_percent']-f2[fam+'_benchmark_percent']).mean())))
    table(maes,PAPER/'Figure2/domain_area_MAE.csv')
    # Compact, wide tables: one time or angle per row, no reshaping in Origin.
    sim=data['similarity'];simrows=[]
    for m,g in sim.groupby('m'):
        row=dict(theta_deg=theta(m),m=m)
        for r in g.itertuples():
            row[f'{r.species}_{r.dimensions}_cosine']=r.cosine_similarity;row[f'{r.species}_{r.dimensions}_coordinate_RMS_A']=r.coordinate_RMS_A
            for key in ('R2_displacement','R2_centered','prediction_displacement_RMS_A','benchmark_displacement_RMS_A'):row[f'{r.species}_{r.dimensions}_{key}']=getattr(r,key)
        simrows.append(row)
    table(pd.DataFrame(simrows).sort_values('theta_deg') if simrows else pd.DataFrame(columns=['theta_deg','m']),PAPER/'Figure2/structure_similarity_wide.csv')
    sr=[];ar=[]
    m14_times=sorted(st.loc[(st.m==14)&st.channel.eq('total'),'time_fs'].dropna().astype(int).unique())
    for t in m14_times:
        row={'time_fs':t};ra={'time_fs':t}
        for ch in ('direct','soft','total'):
            r=st[(st.m==14)&st.channel.eq(ch)&st.time_fs.eq(t)].iloc[0]
            for key in ('theta_RMS_delta0_deg','u_RMS_delta0_A','wall_width_A'):row[ch+'_'+key]=r[key]
        g=a[(a.m==14)&a.channel.eq('total')&a.time_fs.eq(t)].set_index('family')
        for fam in ('AA','AB_BA','AC','CA','Wall'):
            gg=g.loc[['AB','BA']] if fam=='AB_BA' else g.loc[[fam]]
            ra[fam+'_percent']=gg.area_percent.sum();ra[fam+'_delta_pp']=gg.delta_area_pp.sum()
        sr.append(row);ar.append(ra)
    table(sr,PAPER/'Figure4/global_RMS_and_wall_width_wide.csv');table(ar,PAPER/'Figure4/domain_area_total_wide.csv')
    rs=[];tr=data['wall_transects']
    for m,g in st.groupby('m'):
        r=dict(theta_deg=theta(m),m=m)
        for state in WALL_STATES:
            selected=g[g.state.eq(state)]
            for key in ('theta_RMS_rigid_deg','u_RMS_rigid_A','theta_RMS_delta0_deg','u_RMS_delta0_A'):r[state+'_'+key]=selected.iloc[0][key] if len(selected) else np.nan
        rs.append(r)
    # Export the different width measures and the path-selection audit from the same transect
    # rows.
    wall_wide,wall_audit=wall_widths_wide(st,tr)
    table(pd.DataFrame(rs).sort_values('theta_deg'),PAPER/'Figure5/global_RMS_wide.csv');table(wall_wide,PAPER/'Figure5/wall_widths_wide.csv')
    dump(wall_audit,RESULT/'validation/wall_core_gap_excluding_CA.json')
    sums=a.groupby(['m','state']).area_fraction.sum();np.testing.assert_allclose(sums,1,atol=1e-12)
    zeros=st[st.time_fs==0];assert (zeros[['theta_RMS_delta0_deg','u_RMS_delta0_A']].abs().max()<1e-12).all()
    assert f2.Wall_prediction_percent.is_monotonic_increasing
    assert f5.Wall_0fs_total_percent.is_monotonic_increasing
    if 14 in ms:
        # Check that Figures 4 and 5 use identical m=14 domain populations at shared times.
        f4=pd.read_csv(PAPER/'Figure4/domain_area.csv');f5check=pd.read_csv(PAPER/'Figure5/domain_area.csv')
        keys=['state','family'];l=f4[f4.time_fs.isin([0,200])].set_index(keys);r=f5check[(f5check.m==14)&f5check.time_fs.isin([0,200])].set_index(keys)
        np.testing.assert_array_equal(l.sort_index().area_percent,r.sort_index().area_percent)
    finite_maes=[x['MAE_pp'] for x in maes if np.isfinite(x['MAE_pp'])]
    finite_nonca=[x['MAE_pp'] for x in maes if x['family']!='CA' and np.isfinite(x['MAE_pp'])]
    report=dict(status='PASS',area_conservation_max_error=float(abs(sums-1).max()),Figure4_Figure5_m14_identical=True if 14 in ms else None,zero_reference_exact=True,GS_and_0fs_wall_monotone=True,domain_MAE_mean_pp=float(np.mean(finite_maes)) if finite_maes else None,domain_MAE_excluding_zero_CA_pp=float(np.mean(finite_nonca)) if finite_nonca else None,n_angles=len(ms),n_m14_times=len(m14_times))
    dump(report,RESULT/'validation/paper_data_checks.json');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
