"""Rebuild atomistic structures and shared paper data; no alternate model switches."""
# M2MM command-line entry point for a frozen-model projection.
from model import *
from observables import *
import argparse,time

# Write a compressed field bundle, creating its output directory on the first write.
def save_npz(path,**arrays):
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**arrays)

# Reconstruct one commensurate bilayer, process the requested snapshot times, and write
# structures, fields, and observables. GS and the optional benchmark are emitted as separate
# states.
def run_angle(m,times):
    # Build the GS prediction from the rigid input. Load the benchmark separately for
    # comparison.
    start=time.time();gs,c=gs_structure(m);bm=benchmark(m)[0] if (INPUT/f'benchmark/{case(m)}.npz').is_file() else None;dest=RESULT/case(m);dest.mkdir(parents=True,exist_ok=True)
    # Cache GS registry at the atom positions for the response. Evaluate it on the grid
    # separately for domain classification.
    atomphase=phase_field(gs,c,m,frac=xyz(gs)[:,:2]@np.linalg.inv(c[:2,:2]));fg=phase_field(gs,c,m)
    # Find GS registry centers and freeze the material-coordinate annuli for all later states.
    center=centers(fg);table(center,dest/'centers.csv');matgs=material_fields(gs,c,{});bins=radial_bins(matgs,center)
    stats=[];areas=[];wr=[];rr=[];peaks=[]
    # Persist one state. ef describes registry on the current structure, whereas u and th live
    # on the fixed material grid. du and dth are same-channel changes from 0 fs when supplied.
    def record(state,channel,t,a,ef,u,th,du=None,dth=None):
        # Integrate the periodic classifier to obtain area fractions and use its wall mask for
        # the skeleton-based width.
        af=area(ef);ww,sk=wall_mask_width(ef,af)
        meta=dict(m=m,case=case(m),theta_nominal_deg=theta(m),state=state,channel=channel,time_fs=t)
        stats.append(dict(**meta,theta_RMS_rigid_deg=float(np.sqrt(np.mean(th**2))),theta_mean_deg=float(th.mean()),theta_max_abs_deg=float(abs(th).max()),u_RMS_rigid_A=rms(u),theta_RMS_delta0_deg=float(np.sqrt(np.mean(dth**2))) if dth is not None else np.nan,u_RMS_delta0_A=rms(du) if du is not None else np.nan,**ww))
        for fam,v in zip(FAMILIES,af):areas.append(dict(**meta,family=fam,area_fraction=float(v),area_percent=float(v*100),area_A2=float(v*abs(np.linalg.det(c[:2,:2])))))
        for r in wall_transects(ef):wr.append(dict(**meta,**r))
        # Average signed twist in the same annuli for both absolute and 0 fs-relative fields.
        rabs=radial(th,bins);rdel=radial(dth,bins) if dth is not None else None
        for i,r in enumerate(rabs):rr.append(dict(**meta,**r,delta_theta_deg=rdel[i]['theta_deg'] if rdel else np.nan))
        # Store the moving absolute peak as a diagnostic. The final Figure 4c reads the full
        # radial table and selects its radii once.
        if rdel:
            for fam in bins:
                ys=[r['theta_deg'] for r in rdel if r['family']==fam];peaks.append(dict(**meta,family=fam,theta_peak_delta0_deg=float(np.nanmax(abs(np.array(ys))))))
        # Keep the atomistic outputs and grid fields under identical state names for
        # cross-reference.
        write_structure(a,c,dest/f'structures/{state}')
        extra=dict(u_material=u,theta_material_deg=th,domain_label=labels(ef),wall_skeleton=sk)
        if du is not None:extra.update(delta_u_material=du,delta_theta_material_deg=dth)
        if state in ('GS','benchmark') or channel=='total':extra.update(inner_I_I_height_A=inner_height(a,c,ef['frac']),GS_stacking_potential_meV=stacking_energy(ef))
        save_npz(dest/f'fields/{state}.npz',**ef,**extra)
    record('GS','GS',np.nan,gs,fg,matgs['u_GS'],matgs['theta_GS'])
    if bm is not None:
        mb=material_fields(bm,c,{});record('benchmark','benchmark',np.nan,bm,phase_field(bm,c,m),mb['u_GS'],mb['theta_GS'])
    # Evaluate the 0 fs response first. Each channel will subtract its own material field at
    # this time.
    responses0=response(gs,c,m,snapshot(0),atomphase);mat0=material_fields(gs,c,responses0)
    for t in sorted(set(times)):
        responses=responses0 if t==0 else response(gs,c,m,snapshot(t),atomphase)
        mt=mat0 if t==0 else material_fields(gs,c,responses)
        for ch in ('direct','soft','total'):
            # Add the GS field for quantities relative to the rigid structure. Subtract the
            # matching 0 fs channel for photoinduced changes.
            u=mt['u_GS']+mt['u_'+ch];th=mt['theta_GS']+mt['theta_'+ch];du=mt['u_'+ch]-mat0['u_'+ch];dt=mt['theta_'+ch]-mat0['theta_'+ch]
            # Recompute the Eulerian registry from the displaced atoms for areas and walls in
            # this channel.
            a=displaced(gs,responses[ch]);ef=phase_field(a,c,m)
            record(f'{t:03d}fs_{ch}',ch,t,a,ef,u,th,du,dt)
        # Check linear superposition on the common material grid before continuing to the next
        # snapshot.
        np.testing.assert_allclose(mt['u_direct']+mt['u_soft'],mt['u_total'],atol=1e-12)
        np.testing.assert_allclose(mt['theta_direct']+mt['theta_soft'],mt['theta_total'],atol=1e-12)
        print(case(m),t,'fs complete',flush=True)
    # Compare GS with the optional matched benchmark and export the per-case tables consumed by
    # collect.py.
    sim=pd.DataFrame(similarity(gs,bm,c) if bm is not None else [],columns=['species','dimensions','cosine_similarity','coordinate_RMS_A','R2_displacement','R2_centered','prediction_displacement_RMS_A','benchmark_displacement_RMS_A'])
    for name,rows in [('statistics',stats),('domain_area',areas),('wall_transects',wr),('radial_twist',rr),('theta_peak',peaks),('similarity',sim)]:table(rows,dest/f'{name}.csv')
    dump(dict(m=m,times_fs=sorted(set(times)),grid_size=CFG['grid_size'],benchmark_available=bm is not None,elapsed_seconds=time.time()-start,models={p.name:sha(p) for p in sorted((ROOT/'model').glob('*.json'))}),dest/'run_manifest.json')
    print(case(m),'finished in',round(time.time()-start,1),'s',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--m',type=int,nargs='+',help='Commensurate m values; n=m-1. Defaults to supplied rigid inputs.');p.add_argument('--times',type=int,nargs='+',help='Task times in fs. 0 fs is always included as the delta reference.');args=p.parse_args()
    # Discover available inputs and complete times before starting any case.
    ms=args.m if args.m is not None else available_input_cases();available=available_snapshot_times()
    if not ms: p.error('No rigid inputs. Add inputs/rigid/m<n>n<n-1>.npz for validated m=7..19.')
    if 0 not in available: p.error('All four 0 fs snapshots are required.')
    for m in ms:
        if m not in available_input_cases(): p.error(f'Unsupported or missing rigid input for m={m}.')
        requested=([0]+args.times) if args.times is not None else (available if m==CFG['time_series_m'] else [t for t in (0,200) if t in available])
        missing=set(requested)-set(available)
        if missing: p.error(f'Missing complete AA/AB/AC/CA snapshots for task times: {sorted(missing)}')
    for m in ms:
        times=([0]+args.times) if args.times is not None else (available if m==CFG['time_series_m'] else [t for t in (0,200) if t in available])
        # Run only after requests for every selected case have passed the input checks.
        run_angle(m,sorted(set(times)))
