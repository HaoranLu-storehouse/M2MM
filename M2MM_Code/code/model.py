"""Single frozen GS projection and frame-consistent physical NEQ response."""
# Core M2MM model interface for GS reconstruction and snapshot-driven response.
from common import *
from geometry import phase_field,primitives
from _kernel import calibrated_xy_points,calibrated_vertical_points,atom_categories
from _snapshot import descriptor_from_lammps,reference_modes_from_file,add_references,build_9point
from _fourier import fit_c3_scalar,eval_c3_scalar,fit_vector_fourier,eval_vector_fourier

# Read the nine GS registry anchors with their relative stacking energies and interlayer
# heights.
def anchors():return pd.read_csv(INPUT/'reference/stacking_anchors.csv')

# Project the rigid bilayer through the frozen GS kernel and add the fitted layer-dependent
# in-plane residual.
def _gs_backbone(m):
    """Frozen Cr backbone; internal precursor used only by I calibration/tests."""
    if m not in CFG['angles_m']:raise ValueError('Model is validated only for m=7..19, n=m-1')
    a,c=rigid(m);cc=c[:2,:2];f=(r0(a)[:,:2]@np.linalg.inv(cc))%1;sign=np.where(a.layer.eq('top'),1.,-1.)
    # Evaluate the in-plane kernel on rigid fractional coordinates. The sign assigns opposite
    # relative contributions to the two layers.
    tab=anchors();u=calibrated_xy_points(f,sign,tab,cc)[0]
    # Identify inward and outward iodine from rigid geometry before evaluating their vertical
    # displacements.
    cat=atom_categories(a.symbol.to_numpy(),sign,a.z_rigid_A.to_numpy())
    dz=calibrated_vertical_points(f,sign,cat,tab,cc)[0]
    a[['x_final_A','y_final_A']]=((f+u@np.linalg.inv(cc))%1)@cc;a['z_final_A']=a.z_rigid_A+dz
    # Use the size coordinate in the Legendre fit to recover the frozen Fourier coefficients for
    # this cell.
    p=json.loads((ROOT/'model/xy_residual.json').read_text(encoding='utf8'))
    x=(CFG['a0_A']*np.sqrt(m*m+m*(m-1)+(m-1)**2)/np.sqrt(3)-80)/50
    coef=np.tensordot(np.polynomial.legendre.legvander([x],p['degree'])[0],np.asarray(p['coefficients']),axes=1)
    phase=2*np.pi*(r0(a)[:,:2]@np.linalg.inv(cc))@np.asarray(p['modes']).T;B=np.concatenate([np.cos(phase),np.sin(phase)],axis=1)
    corr=np.zeros_like(u)
    for j,layer in enumerate(('bottom','top')):
        mask=a.layer.eq(layer).to_numpy();corr[mask]=B[mask]@coef[j]
    a[['x_final_A','y_final_A']]+=corr
    return a,c

# Return the final GS atom table and cell after the iodine internal-mode correction.
def gs_structure(m):
    from iodine import correction
    # Use the kernel and residual to build the baseline coordinates before adding the
    # iodine-only correction.
    a,c=_gs_backbone(m)
    a[['x_final_A','y_final_A','z_final_A']]=xyz(a)+correction(a,c,m)
    return a,c

# Read the four local stacking snapshots at task time t (fs). Return the nine symmetry-expanded
# anchors and export descriptor tables for provenance.
def snapshot(t):
    if t not in CFG['times_fs']:raise ValueError('Snapshot time unavailable')
    desc=pd.DataFrame([descriptor_from_lammps(k,INPUT/f'snapshots/{k}/{k}-p{10*t:05d}') for k in ('AA','AB','AC','CA')])
    # Use the common AA CIF for intralayer reference modes and the stacking table for
    # family-dependent GS gaps.
    desc=add_references(desc,anchors(),reference_modes_from_file(INPUT/'reference/AA_GS.cif'))
    desc['task_time_fs']=t
    desc['source_file']=[str(Path(p).relative_to(ROOT)) for p in desc.source_file]
    # Expand scalar descriptors and symmetry-project registry shifts onto the nine stacking
    # anchors used by the interpolants.
    nine=build_9point(desc,anchors());nine['task_time_fs']=t
    # AC internal frame/time is provenance only. Task filenames define the time.
    table(desc,RESULT/f'snapshots/{t:03d}fs_descriptors.csv');table(nine,RESULT/f'snapshots/{t:03d}fs_anchors.csv')
    return nine

# Map nine local snapshot descriptors to atom-ordered (N, 3) Cartesian displacements in
# angstroms. The returned Direct and Soft channels sum to Total.
def response(gs,c,m,nine,atom_phase=None):
    cc=c[:2,:2];f=atom_phase if atom_phase is not None else phase_field(gs,c,m,frac=xyz(gs)[:,:2]@np.linalg.inv(cc))
    # Swap the registry components from the geometry convention to the snapshot anchor
    # convention.
    q=f['q'][:,::-1];a=nine[['u1','u2']].to_numpy()%1
    # Interpolate both components of the registry shift on the stacking torus. Convert the shift
    # to relative Cartesian motion using the mean inverse primitive basis.
    dq=eval_vector_fourier(q,fit_vector_fourier(a,nine[['delta_q1','delta_q2']].to_numpy()))
    ab,at=primitives(cc,m);ieff=(np.linalg.inv(ab)+np.linalg.inv(at))/2
    direct=-dq[:,::-1]@np.linalg.inv(ieff)
    # Interpolate scalar bond strain and vertical modes with the C3-invariant basis.
    s={k:eval_c3_scalar(q,fit_c3_scalar(a,nine[k].to_numpy())[0]) for k in ('photoexpansion_strain','delta_Cr_plane_gap_A','delta_inner_CrI_zproj_A','delta_outer_CrI_zproj_A')}
    if np.any(1+s['photoexpansion_strain']<=0):raise ValueError('Nonpositive bond length')
    # Scale the GS relative in-plane displacement by the frozen bond-expansion response,
    # G*((1+strain)**p - 1).
    soft=CFG['softening_gain']*((1+s['photoexpansion_strain'])**CFG['softening_exponent']-1)[:,None]*f['u_relative']
    sign=np.where(gs.layer.eq('top'),1.,-1.);d=np.zeros((len(gs),3));v=np.zeros_like(d)
    # Split each in-plane relative displacement equally and oppositely between the layers.
    d[:,:2]=.5*sign[:,None]*direct;v[:,:2]=.5*sign[:,None]*soft
    # Assign half of the Cr plane gap change to each layer, then adjust inward/outward iodine by
    # their local projected Cr-I bond changes.
    d[:,2]=.5*sign*s['delta_Cr_plane_gap_A'];inner=gs.site_role_template.str.lower().eq('i_inner').to_numpy();outer=gs.site_role_template.str.lower().eq('i_outer').to_numpy()
    d[inner,2]-=sign[inner]*s['delta_inner_CrI_zproj_A'][inner];d[outer,2]+=sign[outer]*s['delta_outer_CrI_zproj_A'][outer]
    return dict(direct=d,soft=v,total=d+v)

# Create a separate atom table for a response channel while retaining the rigid reference and
# atom IDs.
def displaced(gs,d):
    a=gs.copy();a[['x_final_A','y_final_A','z_final_A']]=xyz(gs)+d;return a

# Evaluate the frozen GS registry-energy surface (meV) at a state's Eulerian stacking
# coordinate.
def stacking_energy(f):
    a=anchors();return eval_c3_scalar(f['q'][:,::-1],fit_c3_scalar(a[['u1','u2']].to_numpy(),a.energy.to_numpy())[0])
