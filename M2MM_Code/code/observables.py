"""Periodic, area-weighted paper observables with explicit reference states."""
from geometry import *
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

# Interpolate a scalar or multicomponent regular-grid field at fractional points using periodic
# bilinear interpolation.
def interp(f,key,frac):
    v=f[key];n=int(np.sqrt(len(v)))
    if v.ndim==1:return map_coordinates(v.reshape(n,n),((frac%1)*n).T,order=1,mode='grid-wrap')
    return np.column_stack([interp({key:v[:,j]},key,frac) for j in range(v.shape[1])])

# Locate GS registry centers near their ideal rigid positions and report both Eulerian and
# material fractional coordinates.
def centers(f):
    rows=[];L=np.linalg.norm(f['cell'][0])
    for k,group in enumerate(ANCHORS):
        for j,a in enumerate(group):
            near=np.linalg.norm(mic(f['frac']+a,f['cell']),axis=1)<.08*L
            dist=np.linalg.norm(mic(f['q']-a,f['A_top']),axis=1)
            # Use the lowest registry mismatch near each ideal center and remove the local
            # common displacement to define the material center.
            i=np.argmin(np.where(near,dist,np.inf));eu=f['frac'][i];mat=(eu-f['u_common'][i]@np.linalg.inv(f['cell']))%1
            rows.append(dict(family=FAMILIES[k],equivalent=j+1,euler_f1=eu[0],euler_f2=eu[1],material_f1=mat[0],material_f2=mat[1],registry_error_A=dist[i]))
    return pd.DataFrame(rows)

# Build fixed material-grid membership lists for annuli about the GS centers. Pool AB and BA
# centers into AB_BA.
def radial_bins(mat,cent):
    f=mat['frac'];c=mat['cell'];edges=np.arange(0,CFG['radial_max_A']+1e-6,CFG['radial_bin_width_A']);out={}
    for name,fams in [('AA',['AA']),('AB_BA',['AB','BA']),('AC',['AC']),('CA',['CA'])]:
        cs=cent[cent.family.isin(fams)][['material_f1','material_f2']].to_numpy()
        # Each equivalent center contributes its full annuli, including overlapping ones.
        rr=np.concatenate([np.linalg.norm(mic(f-x,c),axis=1) for x in cs]);ix=np.tile(np.arange(len(f)),len(cs))
        out[name]=[(.5*(edges[i]+edges[i+1]),ix[(rr>=edges[i])&(rr<edges[i+1])]) for i in range(len(edges)-1)]
    return out

# Average the signed angle field within each annulus. Return the radius in angstroms, the mean
# in degrees, and the sample count.
def radial(theta_values,bins):
    rows=[]
    for fam,annuli in bins.items():
        for r,ix in annuli:rows.append(dict(family=fam,r_A=r,theta_deg=float(np.mean(theta_values[ix])) if len(ix) else np.nan,n_samples=len(ix)))
    return rows

# Thin a binary wall mask to a skeleton using iterative two-pass deletion on the periodic grid.
def periodic_skeleton(mask):
    s=mask.copy().astype(bool)
    for iteration in range(4*len(s)):
        removed=0
        for second in (False,True):
            # Fetch the eight neighbors with periodic indexing so walls crossing a cell edge
            # remain connected.
            p=[np.roll(s,d,axis=(0,1)) for d in [(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1),(1,0),(1,1)]]
            b=sum(x.astype(int) for x in p);trans=sum((~p[j]&p[(j+1)%8]).astype(int) for j in range(8))
            c1=~(p[0]&p[2]&p[6]) if second else ~(p[0]&p[2]&p[4])
            c2=~(p[0]&p[4]&p[6]) if second else ~(p[2]&p[4]&p[6])
            remove=s&(b>=2)&(b<=6)&(trans==1)&c1&c2;removed+=int(remove.sum());s[remove]=False
        if removed==0:return s
    raise RuntimeError('Periodic thinning did not converge')

# Return the integrated wall area divided by the physical skeleton length, related diagnostics,
# and the skeleton itself.
def wall_mask_width(f,af=None):
    n=int(np.sqrt(len(f['q'])));mask=labels(f).reshape(n,n)==5;s=periodic_skeleton(mask);length=0.
    for dx,dy in [(1,0),(0,1),(1,1),(1,-1)]:
        edge=s&np.roll(s,(-dx,-dy),axis=(0,1))
        # Count each edge once and suppress diagonal links where a cardinal connection already
        # supplies the path.
        if dx and dy:edge &= ~(np.roll(s,-dx,axis=0)|np.roll(s,-dy,axis=1))
        length+=float(edge.sum())*np.linalg.norm(np.array([dx,dy])@f['cell'])/n
    aw=float((area(f) if af is None else af)[5]*abs(np.linalg.det(f['cell'])))
    return dict(wall_area_A2=aw,wall_skeleton_length_A=length,wall_width_A=aw/length if length else np.nan,wall_mask_grid_fraction=float(mask.mean())),s

# For the selected AB/BA-to-AC transects, measure registry transition widths, classifier core
# gaps, and soliton-fit diagnostics.
def wall_transects(f):
    """Same center-to-center registry profiles as the accepted production audit."""
    cent=[];L=np.linalg.norm(f['cell'][0]);rows=[]
    for k in (1,2,3):
        for a in ANCHORS[k]:
            near=np.linalg.norm(mic(f['frac']+a,f['cell']),axis=1)<.07*L
            dist=np.linalg.norm(mic(f['q']-a,f['A_top']),axis=1);i=np.argmin(np.where(near,dist,np.inf));cent.append((k,a,f['frac'][i]))
    for k,a,c in cent[:2]:
        for j,(_,b,d) in enumerate(cent[2:]):
            delta=mic(d-c,f['cell']);length=np.linalg.norm(delta);x=np.linspace(0,length,801);frac=c+x[:,None]/length*delta@np.linalg.inv(f['cell'])
            # Interpolate the wrapped correction to the rigid registry along the path before
            # rebuilding the continuous registry profile.
            corr=(f['q']+f['frac']+.5)%1-.5;qc=-frac+interp({'c':corr},'c',frac)
            target=mic(b-a,f['A_top']);p=((qc-qc[0])@f['A_top'])@target/np.dot(target,target);p=(p-p[0])/(p[-1]-p[0])
            monotone=bool(np.min(np.diff(p))>-.003);w=float(np.interp(.9,p,x)-np.interp(.1,p,x)) if monotone else np.nan
            # Evaluate the fitted soliton profile using a center z[0] and a width parameter
            # z[1].
            def sol(z):return 2/np.pi*np.arctan(np.exp(np.clip((x-z[0])/z[1],-60,60)))
            # Fit the normalized profile and check endpoint slopes and residuals to assess
            # whether a single wall is identifiable.
            fit=least_squares(lambda z:sol(z)-p,[length/2,length/5],bounds=([0,.1],[length,2*length]))
            err=float(np.sqrt(np.mean((sol(fit.x)-p)**2)));slope=np.gradient(p,x);ratio=float(max(abs(slope[:40]).mean(),abs(slope[-40:]).mean())/max(abs(slope).max(),1e-12))
            sc=interp({'score':score(f)},'score',frac);lab=np.where(sc.min(axis=1)<1,sc.argmin(axis=1),5);mid=np.argmin(abs(p-.5));lo=hi=mid
            # Measure the contiguous wall-classified interval around the profile midpoint.
            if lab[mid]==5:
                while lo>0 and lab[lo-1]==5:lo-=1
                while hi<len(x)-1 and lab[hi+1]==5:hi+=1
            rows.append(dict(pair=f'{FAMILIES[k]}-AC{j+1}',width_10_90_A=w,core_mask_gap_A=float(x[hi]-x[lo]),soliton_fit_w_A=float(fit.x[1]),fit_RMSE=err,endpoint_slope_ratio=ratio,isolated_wall_identifiable=monotone and ratio<.15 and err<.03))
    return rows

# Compare GS and benchmark for each species/role and coordinate subset using matched atoms and
# minimum-image in-plane errors.
def similarity(gs,bm,c):
    up=displacements(gs,c);ub=displacements(bm,c);er=xyz(gs)-xyz(bm);er[:,:2]=mic(er[:,:2]@np.linalg.inv(c[:2,:2]),c[:2,:2]);rows=[]
    for species in ('Cr','I','I_inner','I_outer','All'):
        mask=np.ones(len(gs),bool) if species=='All' else (gs.site_role_template.eq(species) if species.startswith('I_') else gs.symbol.eq(species)).to_numpy()
        for dim,ix in [('xy',[0,1]),('z',[2]),('xyz',[0,1,2])]:
            a=up[mask][:,ix];b=ub[mask][:,ix];e=er[mask][:,ix];den=np.linalg.norm(a)*np.linalg.norm(b)
            sse=float(np.sum(e*e));ss0=float(np.sum(b*b));sst=float(np.sum((b-b.mean(axis=0))**2))
            rows.append(dict(species=species,dimensions=dim,cosine_similarity=float(np.sum(a*b)/den) if den else np.nan,coordinate_RMS_A=rms(e),R2_displacement=1-sse/ss0 if ss0 else np.nan,R2_centered=1-sse/sst if sst else np.nan,prediction_displacement_RMS_A=rms(a),benchmark_displacement_RMS_A=rms(b)))
    return rows
