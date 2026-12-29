# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only local mesh discovery. Optionally build an offline LiteSolve-A distribution."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from . import mesh_presets as catalog
from .unified_core import read,write,load_npz,save_raw

ROOT=Path(__file__).resolve().parents[2]
CYLINDER=catalog.CYLINDER_ID


def export_mesh(p,out):
    """Rebuild geometry-only files, never include an old project or a solution vector."""
    X,E,faces=load_npz(p.raw)
    if X.shape[1]!=3 or E.shape!=(p.tets,4) or not np.isfinite(X).all():
        raise ValueError('Unexpected saved mesh dimensions')
    out.mkdir(parents=True)
    save_raw(out/'raw.npz',X,E,faces)
    meta=read(p.project/'mesh_report.json')
    if p.key==CYLINDER:
        from .dfg3d_mesh import tap_ids
        from .solver_adapter import write_mesh_vtu
        if set(faces)!={'inlet','outlet','bottom','top','front','back','cylinder'}:
            raise ValueError('Wrong cylinder face names')
        meta['taps']=tap_ids(X,faces['cylinder'])
        meta['settings']=p.data
        surface=['back','inlet','cylinder']
        ix=np.unique(np.vstack([faces[k] for k in surface]))
        np.savez_compressed(out/'preview.npz',X=X[ix],**{k:np.searchsorted(ix,faces[k]) for k in surface})
        write_mesh_vtu(out/'mesh.vtu',X,E)
    else:
        write(out/'mesh_request.json',p.data)
        geometry=p.project/'geometry.json'
        if geometry.is_file():
            tags=[dict(id=f['id'],label=f['label']) for f in read(geometry)['faces']]
            write(out/'geometry.json',dict(faces=tags))
    keys=('nodes','tets','min_quality','median_quality','volume_m3','faces','settings','taps',
          'structured','body_centroid_distance_m','layer_child_tets','gmsh_version','mirror_pairs')
    write(out/'mesh_report.json',{k:meta[k] for k in keys if k in meta})


def distribution(entries,archive,all_meshes):
    top=archive.stem
    prefix=top+'/app/nodals_gui/mesh_defaults/'
    manifest=read(ROOT/'release_files.json')
    settings={k:dict(tets=p.tets,mesh=catalog.clean_request(k,p.data)) for k,p in entries.items()}
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        temp=Path(tmp)/archive.name
        with ZipFile(temp,'x',compression=ZIP_DEFLATED,compresslevel=5) as z:
            for name in manifest+['release_files.json']:
                file=ROOT/name
                if not file.resolve().is_relative_to(ROOT) or file.is_symlink():raise ValueError('Unexpected release file')
                z.write(file,top+'/'+name)
            z.writestr(prefix+'presets.json',json.dumps(settings,indent=2,allow_nan=False))
            for key,p in entries.items():
                if p.data.get('ahmed_archive'):continue
                if key!=CYLINDER and not all_meshes:continue
                if not catalog.check_raw(p):
                    print('Settings only, saved volume unavailable or changed:',key,flush=True)
                    continue
                directory=Path(tmp)/key
                export_mesh(p,directory)
                for file in sorted(directory.iterdir()):z.write(file,prefix+key+'/'+file.name)
                print('Included volume',key,p.tets,flush=True)
        with ZipFile(temp) as z:
            bad=z.testzip()
            if bad:raise ValueError('Invalid archive member '+bad)
        if archive.exists():raise FileExistsError(archive)
        temp.rename(archive)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',action='append',type=Path,help='Search this results parent. Repeat for multiple parents.')
    parser.add_argument('--out',type=Path,default=Path.home()/'Downloads')
    parser.add_argument('--share',action='store_true',help='Create a distributable ZIP containing the mesh presets and available volumes')
    parser.add_argument('--light',action='store_true',help='Keep the cylinder volume but store only settings for editable RANS meshes')
    args=parser.parse_args()
    if args.root:
        search=[p.expanduser().resolve() for p in args.root]
    else:
        try:
            from PySide6.QtCore import QSettings
            extra=QSettings('MathBridge','LiteSolve-A-Unified').value('output_root','')
        except ImportError:extra=''
        search=catalog.roots([extra])
    for path in search:print('Searching',path)
    found,skipped=catalog.discover(search)
    entries={**catalog.bundled(),**found}
    for k in [CYLINDER,*catalog.RANS_BENCHMARKS]:
        p=entries.get(k)
        if not p:
            print(k,'— no matching run')
            continue
        print(k,p.label(),flush=True)
        if p.run:print('   ',p.run)
        if k==CYLINDER:print('   ',json.dumps(p.data))
    if skipped:
        print('Skipped incomplete or inconsistent metadata:',len(skipped))
        for path,reason in skipped[:6]:print('   ',path,reason)
    if not entries:return 1
    out=args.out.expanduser().resolve()
    out.mkdir(exist_ok=True,parents=True)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    summary=out/('LiteSolve-A_mesh_presets_'+stamp+'.json')
    write(summary,{k:dict(tets=p.tets,mesh=p.data) for k,p in entries.items()})
    print('Mesh settings',summary)
    if args.share:
        if CYLINDER not in entries:
            print('No matching 224-iteration cylinder run. Check --root before building a shared default.')
            return 2
        archive=out/('LiteSolve-A_Benchmarks_'+stamp+'.zip')
        distribution(entries,archive,not args.light)
        print('Shareable application',archive,flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
