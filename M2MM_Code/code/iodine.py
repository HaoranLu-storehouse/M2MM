"""I-only C3-covariant internal reconstruction. Cr and the classifier are immutable.

Smooth acoustic, bridge-local optical and bond-anisotropic modes are combined
with smooth size-dependent coefficients. Production never reads benchmark data.
"""
from common import *
from scipy.spatial import cKDTree
from functools import lru_cache

ROT=np.array([[[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]] for a in (0,2*np.pi/3,4*np.pi/3)])
T=np.array([[0,1],[-1,-1]],int)
TORUS=np.array([np.eye(2,dtype=int),T,T@T])
GROUPS=[(layer,role) for layer in ('bottom','top') for role in ('I_inner','I_outer')]

# Map the nominal CA-center spacing to the dimensionless Legendre coordinate used by the frozen
# iodine fit.
def size_coordinate(m):return (CFG['a0_A']*np.sqrt(m*m+m*(m-1)+(m-1)**2)/np.sqrt(3)-80)/50

# Select one reciprocal mode from each C3 orbit and its sign partner within the requested shell.
def modes(shell):
    seen=set();out=[]
    for p,q in sorted([(p,q) for p in range(-shell,shell+1) for q in range(-shell,shell+1) if 0<p*p+p*q+q*q<=shell*shell],key=lambda x:(x[0]**2+x[0]*x[1]+x[1]**2,x)):
        if (p,q) in seen:continue
        k=np.array([p,q]);orb=[tuple(x@k) for x in TORUS];seen.update(orb);seen.update(tuple(-np.array(x)) for x in orb);out.append(k)
    return np.array(out)

# Return rigid fractional positions and unit directions from each iodine bridge midpoint to its
# iodine site.
def bridge_orientation(a,c):
    """Geometric, not atom-ID based: midpoint of the two nearest same-layer Cr."""
    cc=c[:2,:2];frac=(r0(a)[:,:2]@np.linalg.inv(cc))%1;out=np.zeros((len(a),2))
    for layer in ('bottom','top'):
        ci=np.where(a.symbol.eq('Cr')&a.layer.eq(layer))[0];ii=np.where(a.symbol.eq('I')&a.layer.eq(layer))[0]
        # Query the two nearest same-layer Cr images in periodic Cartesian coordinates.
        points=((frac[ci]@cc)[None]+(OFFSETS@cc)[:,None]).reshape(-1,2);_,j=cKDTree(points).query(frac[ii]@cc,k=2)
        v=frac[ii]@cc-points[j].mean(axis=1);length=np.linalg.norm(v,axis=1)
        if length.min()<1e-5:raise ValueError('Undefined I bridge-midpoint orientation')
        out[ii]=v/length[:,None]
    return frac,out

# Return C3-covariant in-plane features (N, 2, K_xy) and invariant vertical features (N, K_z).
def spectral_features(frac,unit,shell):
    """Explicit group projection enforces C3 instead of merely fitting its samples."""
    k=modes(shell);phase=2*np.pi*np.einsum('ni,gij,kj->ngk',frac,TORUS,k)
    trig=np.concatenate([np.cos(phase),np.sin(phase)],axis=2)
    invariant=np.column_stack([np.ones(len(frac)),trig.mean(axis=1)])
    # average g(f T^j) R^(-j), with both Cartesian seed directions
    vector=np.einsum('ngk,gab->nbka',trig,ROT.transpose(0,2,1))/3
    vector=vector.reshape(len(frac),2,-1)
    # Combine the bond-aligned and perpendicular directions with scalar invariants to form
    # optical and anisotropic features.
    tangent=np.column_stack([-unit[:,1],unit[:,0]])
    optical=np.concatenate([unit[:,:,None]*invariant[:,None,:],tangent[:,:,None]*invariant[:,None,:]],axis=2)
    dot=np.einsum('ni,nik->nk',unit,vector);cross=np.einsum('ni,nik->nk',tangent,vector)
    anisotropic=2*unit[:,:,None]*dot[:,None,:]-vector
    xy=np.concatenate([vector,optical,anisotropic],axis=2)
    z=np.column_stack([invariant,dot,cross])
    return xy,z

# Read and cache the frozen iodine fit for the current process.
@lru_cache(maxsize=1)
def load_model():return json.loads((ROOT/'model/iodine_internal.json').read_text(encoding='utf8'))

# Evaluate the frozen layer/role-specific iodine displacement. Return an (N, 3) array in
# angstroms with zero correction on Cr.
def correction(a,c,m):
    p=load_model()
    if m not in CFG['angles_m']:raise ValueError('I correction validated only for m=7..19')
    # Get bond-local directions and use the common size coordinate to evaluate the fitted
    # coefficient polynomials.
    frac,unit=bridge_orientation(a,c);out=np.zeros((len(a),3));leg=np.polynomial.legendre.legvander([size_coordinate(m)],p['degree'])[0]
    for layer,role in GROUPS:
        mask=(a.symbol.eq('I')&a.layer.eq(layer)&a.site_role_template.eq(role)).to_numpy();x,z=spectral_features(frac[mask],unit[mask],p['shell']);g=p['groups'][layer+'_'+role]
        # Contract the size basis with the group coefficients before projecting the
        # corresponding iodine features.
        beta=leg@np.asarray(g['xy_coefficients']);gamma=leg@np.asarray(g['z_coefficients'])
        out[mask,:2]=np.einsum('nik,k->ni',x,beta);out[mask,2]=z@gamma
    assert not np.any(out[a.symbol.eq('Cr')])
    return out
