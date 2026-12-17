"""Package only the final solver, frozen model and fourteen sample input files."""
from pathlib import Path
import argparse,hashlib,json,zipfile,datetime

ROOT=Path(__file__).resolve().parents[1]
NAME='CrI3_final_code_20261013'
CODE=['common.py','model.py','iodine.py','geometry.py','observables.py','run.py','collect.py','plots.py','validate.py','package.py','_kernel.py','_local.py','_broad.py','_height.py','_fourier.py','_snapshot.py']

# Archive the files expected by the historical M2MM production layout, including its scripts,
# tests and selected inputs. The source-only publication tree lacks those files.
def package(output=None):
    paths=[Path('README.md'),Path('requirements.txt')]
    paths += [Path(name) for name in ('run_all.ps1','run_angle.ps1','collect_and_plot.ps1','run_tests.ps1')]
    paths += [Path('code')/name for name in CODE]
    paths += [Path('model')/name for name in ('config.json','gs_kernel.json','iodine_internal.json','xy_residual.json')]
    paths += [Path('tests')/name for name in ('test_latest.py','test_wall_summary.py','expected_latest.json')]
    paths += [Path('tasks')/f'm{m}n{m-1}.ps1' for m in range(7,20)]
    paths += [Path('inputs/reference')/name for name in ('AA_GS.cif','stacking_anchors.csv')]
    paths += [Path('inputs')/kind/f'{name}.npz' for kind in ('rigid','benchmark') for name in ('m7n6','m14n13')]
    paths += [Path('inputs/snapshots')/family/f'{family}-p{10*t:05d}' for family in ('AA','AB','AC','CA') for t in (0,200)]
    # Require the full production tree before building a manifest or writing an archive.
    for relative in paths:
        if not (ROOT/relative).is_file():raise FileNotFoundError(ROOT/relative)
    # Record hashes of the source bytes that will be added to the ZIP.
    records=[dict(path=p.as_posix(),bytes=(ROOT/p).stat().st_size,sha256=hashlib.sha256((ROOT/p).read_bytes()).hexdigest()) for p in sorted(paths)]
    manifest=dict(schema='cri3_final_code_release',release=NAME,files=records,input_file_count=sum(p.parts[0]=='inputs' for p in paths),results_included=False,calibration_or_legacy_models_included=False)
    destination=Path(output).resolve() if output else ROOT/'dist'/f'{NAME}.zip'
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():raise FileExistsError(f'Choose a new output filename: {destination}')
    # Create a new archive using a fixed timestamp for each member and embed its file manifest.
    with zipfile.ZipFile(destination,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for relative in sorted(paths):
            info=zipfile.ZipInfo(f'{NAME}/{relative.as_posix()}',date_time=(2026,10,13,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,(ROOT/relative).read_bytes())
        info=zipfile.ZipInfo(f'{NAME}/MANIFEST.json',date_time=(2026,10,13,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        archive.writestr(info,json.dumps(manifest,ensure_ascii=False,indent=2).encode('utf8'))
    digest=hashlib.sha256(destination.read_bytes()).hexdigest()
    print(json.dumps(dict(zip=str(destination),bytes=destination.stat().st_size,sha256=digest,files=len(paths)+1,input_files=manifest['input_file_count']),indent=2))
    return destination

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path)
    package(parser.parse_args().output)
