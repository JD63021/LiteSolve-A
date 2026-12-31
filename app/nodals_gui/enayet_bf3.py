# SPDX-License-Identifier: GPL-3.0-or-later
"""Enayet bridge to the native CUDA P1+BF3/P0 monolithic solver."""
import configparser
import importlib.util
import os
import re
import struct
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .enayet import ID, U, NU
from .unified_core import read, write

ROOT = Path(__file__).resolve().parents[1] / 'bf3p0'
TREE = ROOT / 'solver_tree'
NATIVE_ROOT = Path(os.environ.get('LITESOLVE_BF3_ROOT') or ROOT).expanduser().resolve()
SRC = NATIVE_ROOT / 'solver_tree/source/turbulence/sst_gpu_v2/source/puretet_profile5_eq5_hxt5b'
DRIVER = TREE / 'solver/nodals.py'
BIN = SRC / 'nodals_hxt5b_fp64_graddiv_blocklu'
FULL_Y3 = 4.4084029504620439e-4 / 0.004  # original profile slot 3 at D=1
OPTIONS = [('Owner tetrahedron centroid','centroid'),
           ('One point · fixed distance','point'),
           ('One point · centroid height','height')]

def require_executable(path):
    if not path.is_file() or not os.access(path,os.X_OK):
        raise RuntimeError(f'Missing executable {path}. No build attempted. Set LITESOLVE_BF3_ROOT to a working app/bf3p0 directory or run bash app/bf3p0/COMPILE.sh once.')
    return path

def decode_tool():
    return require_executable(NATIVE_ROOT/'read_velocity')

def export_mesh(folder, dest):
    with np.load(folder/'mesh.npz') as mesh:
        X,E=mesh['X'],mesh['E']
        faces=[mesh[k+'_faces'] for k in ('inlet','outlet','wall')]
        V=mesh['inlet_velocity']
    inlet=faces[0]
    a,b,c=X[inlet].transpose(1,0,2)
    areas=np.linalg.norm(np.cross(b-a,c-a),axis=1)/2
    speed=V[inlet,0].mean(1)
    bulk=np.average(speed,weights=areas)
    if not (np.all(speed>0) and np.isclose(bulk,U,rtol=1e-9,atol=0)):
        raise ValueError('Invalid Enayet inlet flux or reversed inlet triangle')
    with (dest/'bend.msh').open('w') as f:
        f.write('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n%d\n'%len(X))
        np.savetxt(f,np.c_[np.arange(1,len(X)+1),X],fmt='%d %.17g %.17g %.17g')
        f.write('$EndNodes\n$Elements\n%d\n'%(len(E)+sum(map(len,faces))))
        first=1
        for tag,A in enumerate([*faces,E],1):
            code=4 if tag==4 else 2
            np.savetxt(f,np.c_[np.arange(first,first+len(A)),A+1],
                       fmt=f'%d {code} 2 {tag} {tag}'+A.shape[1]*' %d')
            first+=len(A)
        f.write('$EndElements\n')
    ids=np.unique(inlet)
    k=.00375*U**2
    np.savetxt(dest/'inlet.csv',np.c_[X[ids],V[ids],np.tile([k,k**.5/(.09**.25*.07)],(len(ids),1))],
               delimiter=',',comments='',fmt='%.17g',header='x_m,y_m,z_m,Ux_m_s,Uy_m_s,Uz_m_s,k_m2_s2,omega_1_s')
    print(f'1/7 inlet, {len(ids)} vertices, bulk {bulk:.9g} m/s, Re {bulk/NU:.1f}',flush=True)

def make_case(dest,s):
    cp=configparser.ConfigParser(interpolation=None)
    cp.read(ROOT/'BEND_NODAL_OMEGA_AVG.case')
    cp['mesh'].update(path='bend.msh',diameter='1')
    cp['physics'].update(reynolds='43000',kinematic_viscosity=str(NU))
    cp['inlet.main'].update(velocity=f'({U},0,0)',profile_csv='inlet.csv')
    cp['simple']['max_iterations']=str(s['outer'])
    cp['convergence']['window_iterations']='25'  # upstream fixed-length test uses 501 steps for a 500-step cap
    cp['output'].update(live_monitor='false',checkpoint_every=str(s['checkpoint']),
                        vtu_every=str(s['vtu']),vtu_dir='vtu',checkpoint_dir='states')
    cp['environment']['nodals_face_yplus_export']='1'
    cp['supg'].update(momentum='false',k='false',omega='false')
    cp['solver.monolithic'].update(enabled='true',global_pressure_schur='true',
            rtol=str(s['fg_rtol']),max_iterations=str(s['fg_max']),restart=str(s['fg_restart']))
    if not 0 < s['fg_rtol'] < 1 or not 2 <= s['fg_restart'] <= s['fg_max']:
        raise ValueError('Use 0 < FGMRES tolerance < 1 and 2 ≤ restart ≤ maximum inner iterations')
    labels=[]
    for key,section,scale,flag in [('momentum','wall_function','spalding_sample_scale','sp'),
                                    ('omega','omega_wall','sample_scale','om')]:
        mode=s[key]
        if mode not in {v for _,v in OPTIONS}:raise ValueError('Unknown sampling mode')
        cp['environment']['nodals_owner_'+flag]=str(int(mode=='centroid'))
        if mode=='point':
            distance=float(s[key+'_mm'])/1000
            ratio=distance/FULL_Y3
            if not .001<=ratio<=1:raise ValueError('One-point distance must be 0.111 to 110.21 mm at D = 1 m')
            cp[section][scale]=format(ratio,'.17g')
            labels.append(f'{distance*1000:g} mm ray')
        else:
            cp[section][scale]='auto'
            labels.append('centroid' if mode=='centroid' else 'height ray')
    with (dest/'bend.case').open('w') as f:cp.write(f)
    return 'U '+labels[0]+' / ω '+labels[1]

def topology(path):
    with path.open('rb') as f:
        magic,version,_,n,nh,nt,_,nf,nv,npres,*_=struct.unpack('<8sII13Q',f.read(120))
    if magic!=b'HXT1BIN1' or version!=1 or nh or n+nf!=nv or nt!=npres:
        raise ValueError('Expected pure tetrahedral HXT1 with one P0 pressure per cell')
    X=np.memmap(path,'<f8','r',offset=120,shape=(n,3))
    E=np.memmap(path,'<i4','r',offset=120+24*n,shape=(nt,4))
    dof=np.memmap(path,'<i4','r',offset=120+24*n+16*nt,shape=(nt,8))
    if not np.array_equal(E,dof[:,:4]) or dof.min()<0 or dof.max()>=nv or dof[:,4:].min()<n:
        raise ValueError('Invalid HXT1 velocity map')
    return X,E,dof,nv

def prepare(folder,dest,s):
    info=read(folder/'mesh.json')
    method=info['options']['method']
    if method not in ('structured','ogrid','gmsh','hybrid'):
        raise ValueError('Use a structured or Gmsh Enayet mesh.')
    if method=='hybrid' and not (info.get('interface_verified') and info.get('unchanged_wall')):
        raise ValueError('Hybrid interface checks missing. Regenerate the mesh.')
    if method in ('structured','ogrid') and not info.get('mirror_verified'):
        raise ValueError('Structured mesh failed its symmetry check.')
    if method in ('gmsh','hybrid'):
        print('Enayet Gmsh Delaunay | full 3D | unstructured | checking tetrahedra and boundary tags',flush=True)
    if s.get('inlet_kind','power')!='power' or s.get('integrated_budget'):
        raise ValueError('P1+BF3/P0 uses a 1/7-power inlet and native k–ω SST.')
    export_mesh(folder,dest)
    label=make_case(dest,s)
    case=dest/'bend.case'
    cmd=[sys.executable,'-u',str(DRIVER),'run','--case',str(case),'--binary',str(BIN),
         '--output',str(dest),'--cache',str(dest/'cache')]
    subprocess.run(cmd+['--prepare-only'],check=True,cwd=dest)
    spec=importlib.util.spec_from_file_location('bf3_driver',DRIVER)
    driver=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    source=dest/'bend.msh'
    path,sha=driver.mesh_prepare(source,dest/'cache',False)
    args=SimpleNamespace(case=case,binary=BIN,momentum_solver=None,restart=None,
                         native_option=[],outer_iterations=None,steps=None)
    cp=driver.read_case(case,[])
    _,env,settings=driver.make_invocation(cp,args,path,source,sha,dest)
    required=dict(NODALS_GPU_MONO_VANKA='1',NODALS_GPU_MONO_SCHUR='1',
                  NODALS_MOMENTUM_FULL_SUPG='0',STAGE33A_MOMENTUM_SUPG='0',
                  STAGE33BC_K_SUPG='0',STAGE33BC_OMEGA_SUPG='0',NODALS_RECIPROCAL_TAU='0',
                  NODALS_AUTO_CENTROID_MODE='1',SST24B_ACTIVE_POINTS='1',SST24B_OMEGA_SAMPLE_INDEX='3')
    for name,val in required.items():
        if env.get(name)!=val:raise ValueError(f'Unexpected {name} at launch')
    X,E,dof,nv=topology(path)
    with np.load(folder/'mesh.npz') as m:
        if not np.array_equal(X,m['X']) or not np.array_equal(E,m['E']):
            raise ValueError('HXT1 conversion changed the input mesh')
    cfg=dict(resident_engine='bf3p0',benchmark_spec=dict(id=ID,Re=43000,mesh=info['options']),
             sampling=label,controls=s,topology=str(path.relative_to(dest)),fingerprint=env['STAGE31_INPUT_FINGERPRINT'],
             wall_count=info['faces']['wall']['triangles'],settings=settings)
    write(dest/'case.json',cfg)
    print(f'P1+BF3/P0 · {3*nv+len(E):,} flow unknowns · monolithic FGMRES + global Schur PMIS · k–ω SST · SUPG off (U, k, ω) · {label}',flush=True)
    return cmd

def run(folder,s,check):
    if not check:
        require_executable(BIN)
        decode_tool()
        print('BF3 reuse only | no compilation |',BIN,flush=True)
    prefix='check' if check else 'solution'
    d=folder/(prefix+'_bf3p0_fgmres_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    d.mkdir()
    print('Run folder',d,flush=True)
    cmd=prepare(folder,d,s)
    if check:return
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(s['gpu']),OMP_NUM_THREADS=str(s['threads']))
    print('Running installed P1+BF3/P0 | CUDA device',s['gpu'],flush=True)
    rc=subprocess.run(cmd,cwd=d,env=env).returncode
    text=(d/'terminal.log').read_text(errors='replace') if (d/'terminal.log').exists() else ''
    m=re.search(r'NODALS_SOFTWARE_COMPLETION=COMPLETE iterations=(\d+) converged=([01])',text)
    state=dict(steps=int(m[1]) if m else -1,exit_code=rc,converged=bool(not rc and m and m[2]=='1'))
    write(d/'result.tmp',state)
    (d/'result.tmp').replace(d/'result.json')
    if rc or not m or latest(d)!=state['steps']:
        raise RuntimeError(f'Check terminal.log and the last complete checkpoint in {d}. Native exit {rc}.')

def latest(d):
    steps=[int(p.stem.split('_it')[-1]) for p in (d/'states').glob('NODALS_FACE_UTAU_it*.csv')
           if (p.parent/('NODALS_STAGE31_STATE_it'+p.stem.split('_it')[-1]+'.ckpt')).is_file()]
    return max(steps,default=0)

def fields(d,cfg):
    it=latest(d)
    if not it:raise ValueError('No completed native checkpoint and F2 wall snapshot pair.')
    X,E,dof,nv=topology(d/cfg['topology'])
    ck=d/'states'/f'NODALS_STAGE31_STATE_it{it}.ckpt'
    buf=subprocess.check_output([str(decode_tool()),str(ck),str(nv),str(len(E)),str(len(X)),cfg['fingerprint'],str(it)])
    u=np.frombuffer(buf,'<f8').reshape(3,nv).T
    table=np.loadtxt(d/'states'/f'NODALS_FACE_UTAU_it{it}.csv',delimiter=',',ndmin=2)
    if table.shape!=(cfg['wall_count'],5) or not np.isfinite(table).all():
        raise ValueError('Incomplete wall snapshot')
    cell,side=table[:,1:3].T.astype(int)
    if cell.min()<0 or cell.max()>=len(E) or side.min()<0 or side.max()>3:raise ValueError('Invalid face index')
    ids=E[cell][np.arange(len(cell))[:,None],(np.array([1,2,3])+side[:,None])%4]
    a,b,c=X[ids].transpose(1,0,2)
    yp=float(np.average(table[:,4],weights=np.linalg.norm(np.cross(b-a,c-a),axis=1)))
    return X,E,dof,u,it,yp
