"""Self-contained checks for the frozen solver; no historical calculation inputs."""
# M2MM validation reads existing results and rebuilds GS from the supplied rigid inputs.
# The optional 200 fs grid check also rereads the four 200 fs snapshots.
from model import *
from model import _gs_backbone
from observables import *
from iodine import spectral_features,load_model,T,ROT
import argparse

# Measure reconstructed Cr-I bonds using rigid-coordinate neighbor identities, and check the
# minimum periodic I-I contact.
def local_geometry(a,c):
    rr=r0(a);xx=xyz(a);cc=c[:2,:2];bonds=[]
    shifts=np.column_stack([OFFSETS@cc,np.zeros(len(OFFSETS))])
    for layer in ('bottom','top'):
        cr=np.where(a.layer.eq(layer)&a.symbol.eq('Cr'))[0]
        ii=np.where(a.layer.eq(layer)&a.symbol.eq('I'))[0]
        points=(rr[ii][None]+shifts[:,None]).reshape(-1,3)
        # Choose the bonded iodine identities from the rigid layer before measuring their
        # reconstructed distances.
        _,idx=cKDTree(points).query(rr[cr],k=6)
        d=xx[ii[idx%len(ii)]]-xx[cr,None,:]
        d[:,:,:2]=mic(d[:,:,:2]@np.linalg.inv(cc),cc)
        bonds.extend(np.linalg.norm(d,axis=2).ravel())
    iod=xx[a.symbol.eq('I')]
    nearest=float(cKDTree((iod[None]+shifts[:,None]).reshape(-1,3)).query(iod,k=2)[0][:,1].min())
    bonds=np.asarray(bonds)
    if not (bonds.min()>2 and bonds.max()<3.5 and nearest>2):raise AssertionError('Unphysical GS atomic contact')
    return dict(Cr_I_min_A=float(bonds.min()),Cr_I_max_A=float(bonds.max()),I_I_min_A=nearest)

# Validate existing projection results, using the matching rigid inputs to rebuild GS geometry.
# The optional grid check repeats area evaluation at two resolutions.
def main(check_grid=False):
    ms=available_result_cases()
    if not ms:raise RuntimeError('Run the projection before validation.')
    rng=np.random.default_rng(20261009);f=rng.random((129,2));u=rng.normal(size=(129,2));u/=np.linalg.norm(u,axis=1)[:,None]
    # Compare the iodine basis before and after a C3 rotation and test its invariance under
    # integer lattice translations.
    shell=load_model()['shell'];x,z=spectral_features(f,u,shell);y,w=spectral_features(f@T,u@ROT[1],shell)
    cov=float(np.max(abs(y-np.einsum('nik,ij->njk',x,ROT[1]))));inv=float(np.max(abs(z-w)))
    yp,zp=spectral_features(f+[2,-3],u,shell);per=max(float(np.max(abs(yp-x))),float(np.max(abs(zp-z))))
    if max(cov,inv,per)>=1e-12:raise AssertionError('I symmetry or periodicity failure')
    geometry=[];grids=[]
    for m in ms:
        # Verify the iodine correction leaves Cr coordinates exactly unchanged.
        base,c=_gs_backbone(m);gs,_=gs_structure(m);cr=gs.symbol.eq('Cr').to_numpy()
        np.testing.assert_array_equal(xyz(gs)[cr],xyz(base)[cr])
        geometry.append(dict(m=m,**local_geometry(gs,c)))
        stats=pd.read_csv(RESULT/case(m)/'statistics.csv');areas=pd.read_csv(RESULT/case(m)/'domain_area.csv')
        np.testing.assert_allclose(areas.groupby('state').area_fraction.sum(),1,atol=1e-12)
        times=sorted(stats.loc[stats.channel.eq('total'),'time_fs'].dropna().astype(int).unique())
        for t in times:
            # Check additivity and exact zero at 0 fs from the saved material fields, then check
            # map labels and heights.
            states={ch:dict(np.load(RESULT/case(m)/f'fields/{t:03d}fs_{ch}.npz')) for ch in ('direct','soft','total')}
            for key in ('delta_u_material','delta_theta_material_deg'):
                np.testing.assert_allclose(states['direct'][key]+states['soft'][key],states['total'][key],atol=2e-12,rtol=2e-12)
                if t==0:
                    for value in states.values():np.testing.assert_allclose(value[key],0,atol=1e-12)
            for ch,value in states.items():
                if not np.isfinite(value['u_material']).all():raise AssertionError('Nonfinite displacement')
                if not np.isin(value['domain_label'],np.arange(6)).all():raise AssertionError('Invalid domain label')
            if np.min(states['total']['inner_I_I_height_A'])<=0:raise AssertionError('Invalid interlayer height')
        ef=phase_field(gs,c,m)
        # Evaluate selected Eulerian grid points in a neighboring cell to check periodicity.
        shifted=phase_field(gs,c,m,frac=ef['frac'][::197]+[1,-1])
        for key in ('distances','gradient','u_relative'):np.testing.assert_allclose(shifted[key],ef[key][::197],atol=2e-11,rtol=2e-11)
        # Shift the periodic wall mask and compare its skeleton with the equivalently shifted
        # original.
        mask=labels(ef).reshape(CFG['grid_size'],CFG['grid_size'])==5;sk=periodic_skeleton(mask)
        np.testing.assert_array_equal(periodic_skeleton(np.roll(mask,(19,-23),axis=(0,1))),np.roll(sk,(19,-23),axis=(0,1)))
        if check_grid and m in (7,14,19):
            for state,a in [('GS',gs)]+([('200fs_total',displaced(gs,response(gs,c,m,snapshot(200))['total']))] if 200 in times else []):
                # Check the worst domain-area difference between resolutions and record both
                # wall-width estimates.
                low=phase_field(a,c,m,n=256);high=phase_field(a,c,m,n=512)
                af=area(low);ah=area(high);err=float(abs(af-ah).max()*100)
                if err>=.08:raise AssertionError('Area resolution tolerance exceeded')
                wl,_=wall_mask_width(low,af);wh,_=wall_mask_width(high,ah)
                grids.append(dict(m=m,state=state,area_256_512_max_difference_pp=err,width_256_A=wl['wall_width_A'],width_512_A=wh['wall_width_A']))
        print(case(m),'geometry, periodicity, reference and channel checks PASS',flush=True)
    table(geometry,RESULT/'validation/local_geometry.csv')
    if check_grid:table(grids,RESULT/'validation/grid_and_periodicity.csv')
    report=dict(status='PASS',n_angles=len(ms),C3_vector_max_error=cov,C3_scalar_max_error=inv,iodine_periodicity_max_error=per,Cr_unchanged_by_I_correction=True,zero_reference_exact=True,direct_plus_soft_equals_total=True,grid_checks_requested=check_grid,model_hashes={p.name:sha(p) for p in sorted((ROOT/'model').glob('*.json'))})
    dump(report,RESULT/'validation/geometry_checks.json');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--grid',action='store_true',help='Also compare 256/512 grids for supplied m=7,14,19.')
    main(parser.parse_args().grid)
