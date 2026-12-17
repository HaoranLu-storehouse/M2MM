# Shared M2MM paths, periodic geometry conventions, atom-table access, and file I/O.
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent
INPUT=ROOT/'inputs';RESULT=ROOT/'results';PAPER=ROOT/'paper_data';FIGURE=ROOT/'figures'
CFG=json.loads((ROOT/'model/config.json').read_text(encoding='utf8'))
# The index in FAMILIES is the integer saved in the domain map. ANCHORS uses geometry.py's
# registry component order.
FAMILIES=['AA','AB','BA','AC','CA','Wall']
ANCHORS=[np.array(x,float) for x in [[[0,0]],[[2/3,1/3]],[[1/3,2/3]],[[1/3,0],[0,1/3],[2/3,2/3]],[[1/3,1/3],[2/3,0],[0,2/3]]]]
OFFSETS=np.array([(i,j) for i in (-1,0,1) for j in (-1,0,1)])
# Write a UTF-8 JSON report. Require finite JSON numbers and create the parent directory as
# needed.
def dump(obj,path):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
# Write a data frame or row records to CSV with a UTF-8 BOM and the shared numerical format.
def table(rows,path):
    path.parent.mkdir(parents=True,exist_ok=True);df=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(path,index=False,float_format='%.12g',encoding='utf-8-sig')
# Return a bytewise SHA-256 digest for provenance checks.
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
# Generate the directory name for the consecutive commensurate pair (m,m-1).
def case(m):return f'm{m}n{m-1}'
# Evaluate the nominal commensurate twist angle in degrees.
def theta(m):return float(np.degrees(np.arccos((m*m+4*m*(m-1)+(m-1)**2)/(2*(m*m+m*(m-1)+(m-1)**2)))))

# List supported m values for which a rigid NPZ is present.
def available_input_cases():
    return [m for m in CFG['angles_m'] if (INPUT/f'rigid/{case(m)}.npz').is_file()]

# List supported task times with complete AA, AB, AC, and CA input sets.
def available_snapshot_times():
    # Task filenames define time, including AC; internal frame metadata is not a clock.
    return [t for t in CFG['times_fs'] if all((INPUT/f'snapshots/{k}/{k}-p{10*t:05d}').is_file() for k in ('AA','AB','AC','CA'))]

# Discover result cases by the presence of statistics.csv.
def available_result_cases():
    return [m for m in CFG['angles_m'] if (RESULT/case(m)/'statistics.csv').is_file()]
# Return the shortest Cartesian image of each fractional displacement in the in-plane cell.
def mic(df,cell):
    d=np.asarray(df,float);d=d-np.round(d);opts=(d[...,None,:]+OFFSETS)@cell
    j=np.argmin(np.sum(opts**2,axis=-1),axis=-1)
    return np.take_along_axis(opts,j[...,None,None],axis=-2)[...,0,:]
# Load the rigid atom table and cell. Initialize the final-coordinate columns from the rigid
# coordinates.
def rigid(m):
    z=dict(np.load(INPUT/f'rigid/{case(m)}.npz'));c=z.pop('cell');a=pd.DataFrame(z)
    for k in 'xyz':a[f'{k}_final_A']=a[f'{k}_rigid_A']
    return a,c
# Attach the optional benchmark positions to the rigid atom table after checking the ordered
# atom IDs.
def benchmark(m):
    a,c=rigid(m);b=np.load(INPUT/f'benchmark/{case(m)}.npz')
    np.testing.assert_array_equal(a.atom_id,b['atom_id']);a[['x_final_A','y_final_A','z_final_A']]=b['xyz'];return a,c
# Extract the current N-by-3 Cartesian coordinates in angstroms.
def xyz(a):return a[['x_final_A','y_final_A','z_final_A']].to_numpy(float)
# Extract the undeformed N-by-3 Cartesian coordinates in angstroms.
def r0(a):return a[['x_rigid_A','y_rigid_A','z_rigid_A']].to_numpy(float)
# Subtract rigid coordinates and apply the minimum-image convention in plane.
def displacements(a,c):
    d=xyz(a)-r0(a);d[:,:2]=mic(d[:,:2]@np.linalg.inv(c[:2,:2]),c[:2,:2]);return d
# Compute the root mean square of the vector magnitudes over samples.
def rms(x):return float(np.sqrt(np.mean(np.sum(np.asarray(x)**2,axis=-1))))
# Write the full atom table and a Cr-then-I VASP POSCAR with in-plane fractional coordinates
# wrapped into the cell.
def write_structure(a,c,dest):
    dest.mkdir(parents=True,exist_ok=True)
    a.to_csv(dest/'atoms.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    order=pd.concat([a[a.symbol.eq(s)] for s in ('Cr','I')]);frac=xyz(order)@np.linalg.inv(c);frac[:,:2]%=1
    ls=['CrI3 frozen physical projection','1.0']+[' '.join(f'{v:.14f}' for v in row) for row in c]+['Cr I',' '.join(str(int(a.symbol.eq(s).sum())) for s in ('Cr','I')),'Direct']
    ls+=[' '.join(f'{v:.14f}' for v in row) for row in frac];(dest/'POSCAR.vasp').write_text('\n'.join(ls)+'\n',encoding='utf8')
