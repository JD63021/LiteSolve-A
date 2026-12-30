# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic test. Run python3 tests/enayet_inlet.py from the package root."""
from pathlib import Path
import sys, tempfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from nodals_gui.enayet_inlet import snapshot, transfer

def disk(n):
    theta=np.arange(n)*2*np.pi/n
    xy=np.vstack(([0.,0.],.5*np.column_stack((np.cos(theta),np.sin(theta)))))
    ids=np.arange(1,n+1)
    return xy,np.column_stack((np.zeros(n,int),ids,np.roll(ids,-1)))

with tempfile.TemporaryDirectory() as dest:
    d=Path(dest)
    path=d/'comparison'/'sections.npz'
    path.parent.mkdir()
    sec,tri=disk(24)
    u=np.zeros((3,25,3))
    u[1,:,2]=.9
    u[1,0,2]=1.2
    k=.003*u[:,:,2]
    tau=.04*u[:,:,2]
    np.savez(path,xy=sec,tri=tri,z_D=[350,400,450],u=u,k=k,tau=tau,step=500,status='INTERIM',model='WF0')
    meta,*_=snapshot(path)
    settings=dict(engine='perf10',pipe_path=str(path),pipe_hash=meta['sha256'])
    for nt in (12,37):
        xy,faces=disk(nt)
        xy[0]=[.125,0]
        np.savez(d/'mesh.npz',X=np.column_stack((np.full(nt+1,-5.),xy)),inlet_faces=faces)
        for kind in ('power','axial','full'):
            cfg=dict(inlet_k=.004,inlet_tau=.025,nu=2.3256e-5,tau_floor_s=1e-12)
            transfer(d,dict(settings,inlet_kind=kind),cfg,43000*cfg['nu'])
            if kind=='power':
                assert 'mapped_inlet' not in cfg
                continue
            m=cfg['mapped_inlet']
            np.testing.assert_allclose(m['meta']['bulk'],1.000008,rtol=1e-13)
            expected=np.r_[1.125,np.full(nt,.9)]
            np.testing.assert_allclose(m['ux'],m['meta']['velocity_factor']*expected)
            np.testing.assert_allclose(m['k'],.003*expected if kind=='full' else cfg['inlet_k'])
            np.testing.assert_allclose(m['tau'],.04*expected if kind=='full' else cfg['inlet_tau'])
    try:
        transfer(d,dict(settings,inlet_kind='full',pipe_hash='stale'),cfg,1.000008)
    except ValueError as e:
        assert 'changed' in str(e)
    else:
        raise AssertionError('Expected a stale section error')
    print('PASS native triangles, radius, flux, turbulence options and stale report protection')
