# SPDX-License-Identifier: GPL-3.0-or-later
"""Transfer one Pipe43000 diagnostic section into an Enayet case."""
from pathlib import Path
import os, hashlib, io, json
import numpy as np


def discover():
    value = os.getenv('LITESOLVE_ENAYET_PIPE')
    if value:
        return str(Path(value).expanduser().resolve())
    root = Path.home()/'Downloads/Pipe43000/results'
    files = list(root.glob('*/solution_perf10_simple_*/comparison/sections.npz'))
    return str(files[0]) if len(files) == 1 else ''


def snapshot(path):
    data = Path(path).expanduser().read_bytes()
    with np.load(io.BytesIO(data), allow_pickle=False) as s:
        meta = dict(step=int(s['step']), status=str(s['status']), model=str(s['model']),
                    sha256=hashlib.sha256(data).hexdigest(), station_D=400)
        if meta['status'] not in ('INTERIM', 'CONVERGED') or meta['step'] < 1:
            raise ValueError('Unavailable pipe result — ' + meta['status'])
        ids = np.flatnonzero(s['z_D'] == 400)
        if len(ids) != 1:
            raise ValueError('Expected one 400D section in sections.npz')
        j = ids[0]
        values = np.column_stack((s['u'][j,:,2], s['k'][j], s['tau'][j]))
        return meta, s['xy'], s['tri'], values




def transfer(folder, settings, cfg, U):
    kind = settings.get('inlet_kind', 'power')
    if kind == 'power':
        return
    if kind not in ('axial','full') or settings['engine'] != 'perf10':
        raise ValueError('Pipe transfer requires PERF10 invariant')
    path = Path(settings['pipe_path']).expanduser().resolve()
    meta, sec, tri, fields = snapshot(path)
    if meta['sha256'] != settings['pipe_hash']:
        raise ValueError('Pipe report changed. Reload the section before proceeding.')
    case = path.parent.parent/'case.json'
    if case.exists():
        src = json.loads(case.read_text())
        spec = src['benchmark_spec']
        if (spec['id'] != 'enayet_precursor_500D' or spec['Re'] != 43000
                or src['nu'] != cfg['nu'] or src['wall_production'] != meta['model']):
            raise ValueError('Expected the Re 43000 precursor with matching fluid and model metadata')
    if not np.isfinite(fields).all() or np.any(fields[:,1:] <= 0):
        raise ValueError('Non-finite field or non-positive k or τ')
    if tri.min()<0 or tri.max()>=len(sec) or fields.shape!=(len(sec),3):
        raise ValueError('Invalid pipe connectivity')
    radii = np.linalg.norm(sec,axis=1)
    sectors = np.count_nonzero(np.isclose(radii, .5, atol=1e-9,rtol=0))
    if sectors < 6 or radii.max()>.50000001:
        raise ValueError('Expected D = 1 m Pipe43000 geometry')
    a,b,c = sec[tri].transpose(1,0,2)
    source_area = abs(np.linalg.det(np.stack((b-a,c-a),axis=1)))/2
    ub = float(np.average(fields[tri,0].mean(1), weights=source_area))
    if not np.isclose(ub,U,rtol=.05):
        raise ValueError(f'Unexpected pipe bulk speed {ub:.6g} m/s. Check the section and units.')
    rr, avg, spread = radial(sec,tri,fields,sectors)
    with np.load(folder/'mesh.npz') as m:
        faces = m['inlet_faces']
        ids, inv = np.unique(faces.ravel(),return_inverse=True)
        local = inv.reshape(faces.shape)
        X = m['X'][ids]
    rad = 2*np.linalg.norm(X[:,1:],axis=1)
    if not np.allclose(X[:,0],-5) or rad.max()>1+1.e-7 or rad.max()<.9999:
        raise ValueError('Expected Enayet inlet at x = −5 m, radius 0.5 m')
    ux, k, tau = [np.interp(rad,rr,v) for v in avg.T]
    if kind == 'axial':
        k.fill(cfg['inlet_k'])
        tau.fill(cfg['inlet_tau'])
    a,b,c = X[local].transpose(1,0,2)
    area = np.linalg.norm(np.cross(b-a,c-a),axis=1)/2
    raw = float(np.average(ux[local].mean(1), weights=area))
    if raw <= 0 or not np.isfinite(raw):
        raise ValueError('Invalid interpolated mean inlet speed')
    ux *= U/raw
    v = ux[local]
    load = np.bincount(local.ravel(),weights=(area[:,None]/12*(v.sum(axis=1)[:,None]+v)).ravel())
    bulk = float(load.sum()/area.sum())
    np.testing.assert_allclose(bulk,U,atol=1e-13,rtol=1e-13)
    if not np.isfinite([ux,k,tau]).all() or np.any(k<1e-12) or np.any(tau<cfg['tau_floor_s']):
        raise ValueError('Mapped inlet violates the selected scalar bounds')
    label = '400D ' + ('U + k + τ' if kind=='full' else 'U only') + f" · {meta['model']} {meta['status']} {meta['step']}"
    meta.update(source=str(path),kind=kind,label=label,source_bulk=ub,raw_bulk=raw,
                velocity_factor=U/raw,bulk=bulk,area=float(area.sum()),flux=float(load.sum()))
    cfg['benchmark_continuity_scale'] = float(np.linalg.norm(load))
    cfg['mapped_inlet'] = dict(meta=meta,nodes=ids.tolist(),ux=ux.tolist(),k=k.tolist(),tau=tau.tolist())
    print(f"{label} | {len(ids)} nodes | source {ub:.8f} | mapped {raw:.8f} × {U/raw:.8f} = {bulk:.8f} m/s | Re {bulk/cfg['nu']:.3f}",flush=True)
def radial(sec,tri,fields,sectors):
    # 192 angular rays, each normalized to the wall of the actual regular polygon.
    # Barycentric point location uses the original triangles, including the graded rings.
    rr=np.linspace(0.,1.,101)
    theta=(np.arange(192)+.5)*2*np.pi/192
    a=np.pi/sectors
    rw=.5*np.cos(a)/np.cos(theta%(2*a)-a)
    xy=rr[:,None,None]*rw[None,:,None]*np.column_stack([np.cos(theta),np.sin(theta)])[None,:,:]
    import matplotlib.tri as mt
    tin=mt.Triangulation(*sec.T,tri)
    ids=tin.get_trifinder()(*(xy*(1-2.e-12)).transpose(2,0,1))
    if (ids<0).any():raise ValueError('Profile point outside cross section')
    ij=tin.triangles[ids];v=sec[ij]
    uv=np.einsum('...i,...ij->...j',xy-v[:,:,0],np.linalg.inv(v[:,:,1:]-v[:,:,:1]))
    weights=np.concatenate((1-uv.sum(2,keepdims=True),uv),axis=2)
    val=np.einsum('ijk,ijkm->ijm',weights,fields[ij])
    return rr,val.mean(1),val[:,:,0].std(1)
