# SPDX-License-Identifier: GPL-3.0-or-later
"""Isolate FreeCAD's Python, then scan the resulting STEP with the native mesher."""
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .cad_design import label_faces, validate


def discover(preferred=''):
    for path in (preferred,os.environ.get('LITESOLVE_FREECAD','')):
        if path and Path(path).is_file():
            return Path(path).resolve()
    name='FreeCADCmd.exe' if os.name=='nt' else 'freecadcmd'
    for key in ('ProgramW6432','ProgramFiles','LOCALAPPDATA'):
        root=os.environ.get(key)
        if root:
            for base in (Path(root),Path(root)/'Programs'):
                for location in sorted(base.glob('FreeCAD*/bin/'+name),reverse=True):
                    if location.is_file():
                        return location
    path=shutil.which(name)
    return Path(path).resolve() if path else None


def build(folder,executable):
    from .unified_core import read, write
    from .unified_mesh import cad_scan
    folder=Path(folder).resolve()
    recipe=validate(read(folder/'design.json'))
    if any((folder/name).exists() for name in ('Fluid.step','Fluid.FCStd','freecad.json','geometry.json')):
        raise ValueError('Build in a new folder to preserve previous designs.')
    write(folder/'design.json',recipe)
    env=os.environ.copy()
    for key in ('PYTHONHOME','PYTHONPATH','VIRTUAL_ENV','QT_PLUGIN_PATH','QT_QPA_PLATFORM_PLUGIN_PATH',
                'QML2_IMPORT_PATH','PYTHONEXECUTABLE','CONDA_PREFIX'):
        env.pop(key,None)
    env['LITESOLVE_CAD_JOB']=str(folder)
    env['PATH']=str(Path(executable).parent)+os.pathsep+env.get('PATH','')
    print('Building with',executable,flush=True)
    result=subprocess.run([str(executable),str(Path(__file__).with_name('freecad_worker.py'))],
                          stdin=subprocess.DEVNULL,env=env,cwd=folder,timeout=240)
    status=folder/'freecad.json'
    if not status.is_file():
        raise RuntimeError(f'FreeCAD did not complete the CAD job (exit {result.returncode}). Check the selected FreeCADCmd executable.')
    info=read(status)
    if 'error' in info:
        raise RuntimeError(info['error'])
    if result.returncode or not all((folder/k).is_file() for k in ('Fluid.FCStd','Fluid.step')):
        raise RuntimeError('FreeCAD could not save both FCStd and STEP. See build.log.')
    import gmsh
    request=dict(source='cad',path=str(folder/'Fluid.step'))
    gmsh.initialize([],readConfigFiles=False)
    try:
        gmsh.option.setNumber('General.Terminal',0)
        cad_scan(gmsh,request,folder)
    finally:
        gmsh.finalize()
    meta=read(folder/'geometry.json')
    if not math.isclose(meta['volume_m3'],info['volume_mm3']*1.e-9,rel_tol=5.e-4):
        raise ValueError('STEP volume or length units changed during import. Check the dimensions.')
    meta['unmatched']=label_faces(meta,recipe)
    meta['freecad']=info
    write(folder/'geometry.json',meta)
    print('Ready',len(meta['faces']),'faces, volume',meta['volume_m3'],'m^3',flush=True)
    return meta


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
