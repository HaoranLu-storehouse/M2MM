"""Periodic geometry. Material fields for additive responses; Eulerian phase for areas."""
from common import *
from scipy.spatial import cKDTree

# Return n*n fractional grid points on the periodic unit square, with the second index varying
# fastest.
def grid(n):
    s,t=np.meshgrid(np.arange(n)/n,np.arange(n)/n,indexing='ij');return np.column_stack([s.ravel(),t.ravel()])
# Recover the two in-plane primitive bases from the commensurate supercell (n=m-1).
def primitives(c,m):
    n=m-1;return np.linalg.solve([[m,m+n],[-m-n,-n]],c),np.linalg.solve([[n,m+n],[-m-n,-m]],c)

# Fit values and first derivatives locally on a periodic Cartesian plane using Gaussian-weighted
# linear regression.
class Sampler:
    # Wrap the sample positions into the cell and build a neighbor tree over the central cell
    # and its eight images.
    def __init__(self,xy,values,cell,neighbors=None):
        self.values=np.asarray(values);self.count=len(values);self.cell=cell
        rr=(xy@np.linalg.inv(cell)%1)@cell
        self.tiled=(rr[None]+(OFFSETS@cell)[:,None]).reshape(-1,2);self.tree=cKDTree(self.tiled)
        self.neighbors=neighbors or CFG['neighbors']
    # Evaluate the fit at Cartesian query points. Return fitted values and derivatives with
    # respect to Cartesian x and y.
    def __call__(self,query):
        values=[];gradients=[];sigma=CFG['interpolation_sigma_A'];cutoff=CFG['cutoff_sigma']*sigma
        for lo in range(0,len(query),8192):
            xy=query[lo:lo+8192];d,ix=self.tree.query(xy,k=self.neighbors)
            # Guard against discarding neighbors inside the physical Gaussian cutoff.
            if np.min(d[:,-1])<cutoff:raise ValueError('Neighbour budget truncates physical interpolation')
            dx=self.tiled[ix]-xy[:,None];X=np.concatenate([np.ones((*d.shape,1)),dx],axis=2)
            w=np.where(d<=cutoff,np.exp(-.5*(d/sigma)**2),0.)
            # Solve the local weighted normal equations. The intercept is the field and the two
            # slopes are its gradient.
            mat=np.einsum('nki,nk,nkj->nij',X,w,X);rhs=np.einsum('nki,nk,nkj->nij',X,w,self.values[ix%self.count])
            fit=np.linalg.solve(mat,rhs);values.append(fit[:,0]);gradients.append(fit[:,1:])
        return np.concatenate(values),np.concatenate(gradients)

# Evaluate local registry, displacement and registry gradients from the current Cr coordinates.
# Use the regular grid by default or the supplied fractional points for atomic queries.
def phase_field(a,cell,m,frac=None,n=None):
    c=cell[:2,:2];n=n or CFG['grid_size'];f=grid(n) if frac is None else np.asarray(frac);qxy=(f%1)@c
    ab,at=primitives(c,m);ib=np.linalg.inv(ab);it=np.linalg.inv(at);u=displacements(a,cell)[:,:2]
    layers={}
    for layer in ('bottom','top'):
        # Sample each layer's rigid-reference displacement at its current Cr positions.
        mask=(a.symbol.eq('Cr')&a.layer.eq(layer)).to_numpy();layers[layer]=Sampler(xyz(a)[mask,:2],u[mask],c)(qxy)
    # Undo the interpolated layer displacements before mapping into the two primitive bases.
    # Their difference defines the local stacking registry.
    ub,gb=layers['bottom'];ut,gt=layers['top'];q=((qxy-ut)@it-(qxy-ub)@ib)%1
    J=(it-ib)[None]+gb@ib-gt@it
    # Compute the minimum distance to the symmetry-equivalent anchors of each stacking family.
    dist=np.column_stack([np.min(np.stack([np.linalg.norm(mic(q-anchor,at),axis=1) for anchor in group]),axis=0) for group in ANCHORS])
    return dict(frac=f,q=q,u_relative=ut-ub,u_common=(ut+ub)/2,gradient=np.linalg.norm(J@at,axis=(1,2)),distances=dist,cell=c,A_bottom=ab,A_top=at)

# Calculate the dimensionless family scores from registry distance and gradient penalty. The
# domain threshold is one.
def score(f):return (f['distances']**2+(CFG['ell_A']*f['gradient'][:,None])**2)/np.asarray(CFG['radii_A'])**2
# Assign the lowest-scoring eligible domain. Integer 5 denotes the wall region.
def labels(f):
    s=score(f);return np.where(s.min(axis=1)<1,s.argmin(axis=1),5)
# Find the fraction of each triangle below the linearly interpolated score threshold of one.
def triangle_fraction(v):
    a,b,c=np.sort(v,axis=-1).T;f=np.zeros_like(a);f[c<=1]=1
    low=(a<1)&(1<b)&(c>1);high=(a<1)&(b<=1)&(1<c)
    f[low]=(1-a[low])**2/((b[low]-a[low])*(c[low]-a[low]));f[high]=1-(c[high]-1)**2/((c[high]-a[high])*(c[high]-b[high]));return f
# Integrate five domain fractions over the periodic regular grid and assign the remaining area
# to walls.
def area(f):
    s=score(f);n=int(np.sqrt(len(s)))
    if np.min(np.partition(s,1,axis=1)[:,:2].sum(axis=1))<2-1e-9:raise ValueError('Overlapping domains')
    # Wrap neighboring corners across the periodic boundaries. Divide each grid cell into four
    # center-based triangles.
    e=s.reshape(n,n,5);v=[e,np.roll(e,-1,0),np.roll(np.roll(e,-1,0),-1,1),np.roll(e,-1,1)];center=sum(v)/4;out=np.zeros(6)
    for k in range(5):
        for j in range(4):out[k]+=triangle_fraction(np.stack([v[j][...,k].ravel(),v[(j+1)%4][...,k].ravel(),center[...,k].ravel()],axis=1)).mean()/4
    out[5]=1-out[:5].sum();return out

# Interpolate relative Cr displacement and half-curl rotation for GS and response channels on a
# common rigid-coordinate grid.
def material_fields(gs,cell,channel_displacements,n=None):
    """One fixed rigid-coordinate linear operator, guaranteeing direct+soft=total."""
    c=cell[:2,:2];frac=grid(n or CFG['grid_size']);query=frac@c
    # Fit GS and the supplied channel vectors as columns of a single linear interpolation on the
    # rigid Cr positions.
    arrays=[displacements(gs,cell)[:,:2]]+[np.asarray(v)[:,:2] for v in channel_displacements.values()]
    names=['GS']+list(channel_displacements);v=np.concatenate(arrays,axis=1);fit={}
    for layer in ('bottom','top'):
        mask=(gs.symbol.eq('Cr')&gs.layer.eq(layer)).to_numpy();fit[layer]=Sampler(r0(gs)[mask,:2],v[mask],c)(query)
    # Take the top-minus-bottom fields and derivatives before computing the rotation in degrees.
    ur=fit['top'][0]-fit['bottom'][0];gr=fit['top'][1]-fit['bottom'][1];out={}
    for j,name in enumerate(names):
        u=ur[:,2*j:2*j+2];g=gr[:,:,2*j:2*j+2]
        out['u_'+name]=u;out['theta_'+name]=.5*(g[:,0,1]-g[:,1,0])*180/np.pi
    out['frac']=frac;out['cell']=c;return out

# Interpolate the two inner iodine sheets at the given fractional points and return the
# top-minus-bottom height (angstroms).
def inner_height(a,cell,frac):
    c=cell[:2,:2];query=(frac%1)@c;z={}
    for layer in ('bottom','top'):
        mask=(a.symbol.eq('I')&a.site_role_template.eq('I_inner')&a.layer.eq(layer)).to_numpy()
        z[layer]=Sampler(xyz(a)[mask,:2],xyz(a)[mask,2:3],c,neighbors=48)(query)[0][:,0]
    return z['top']-z['bottom']
