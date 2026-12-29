# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU verification with manufactured checkpoint fields. No GPU solve."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial import cKDTree
from nodals_gui import symmetric_mesh as sweep, unified_benchmark as bm
from nodals_gui import unified_choi as choi, unified_sudo as sudo
from nodals_gui import choi_report as post, live_benchmark as live
from nodals_gui.unified_core import audit_mesh, configure, read, write, load_npz
from run_resident import validate


def request(kind):
    if kind=='cylinder':
        d=.0889
        length=50*d
    else:
        model=choi if kind=='choi180' else sudo
        d=model.D
        length=model.spec()['length_m']
    return dict(source=kind,diameter=d,length=length,structured=True,
                growth=1.2,first=.06*d,sectors=16,axial=2,cap=500000)


def fixture(root):
    req=request('choi180')
    sweep.run(req,root,True)
    sweep.run(req,root,False)
    X,E,f=load_npz(root/'raw.npz')
    w=np.vstack([v for k,v in f.items() if k.startswith('wall')])
    mesh=dict(X=X,E=E,inlet_faces=f['inlet'],outlet_faces=f['outlet'],wall_faces=w,
              inlet_patch_inlet=f['inlet'],outlet_patch_outlet=f['outlet'],patch_wall=w)
    bc=dict(inlet=dict(type='velocity_inlet',**bm.inlet_defaults(choi.D,choi.NU,72600)),
            outlet=dict(type='pressure_outlet',pressure_Pa=0.),wall=dict(type='wall_function'))
    cfg=configure({},dict(physics='rans',scheme='steady',wall='bf3',backend='gpu',
                  mode='resident_simple',nu=choi.NU),bc,root/'mesh.npz',root)
    bm.attach_case(cfg,mesh,choi.spec())
    np.savez(root/'mesh.npz',**mesh)
    write(root/'case.json',cfg)
    cp=dict(X=X,E=E,u=mesh['initial_velocity'].copy(),p=X[:,1],it=50)
    return mesh,cfg,cp


class MeshTests(unittest.TestCase):
    def test_full_reflected_connectivity_heights_and_grading(self):
        for kind in ('cylinder','sudo90','choi180'):
            with self.subTest(kind=kind):
                req=request(kind)
                X,E,f,p=sweep.build(req)
                self.assertEqual(p['expected_tets'],len(E))
                self.assertAlmostEqual(p['widths_m'][1]/p['widths_m'][0],1.2)
                self.assertGreater(np.linalg.det(X[E[:,1:]]-X[E[:,:1]]).min(),0.)
                _,_,audit=audit_mesh(X,E,f)
                for name,row in audit['faces'].items():
                    if name.startswith('wall'):
                        ratio=4*np.array(row['centroid_distance_m'])/req['first']
                        np.testing.assert_allclose(ratio,1.,rtol=.02)
                key=lambda e:set(map(tuple,np.sort(e,axis=1)))
                cells=key(E)
                for axis in ([0,1] if kind=='cylinder' else [2]):
                    Y=X.copy()
                    Y[:,axis]*=-1
                    dist,j=cKDTree(X).query(Y)
                    self.assertEqual(dist.max(),0)
                    self.assertEqual(cells,key(j[E]))
                other=sweep.plan(dict(req,first=.015*req['diameter']))
                self.assertGreater(other['expected_tets'],len(E))

    def test_inputs_before_allocation(self):
        for changes in [dict(first=0),dict(first=.03),dict(cap=300),dict(growth=.9),dict(sectors=22)]:
            with self.assertRaises(ValueError):sweep.build(dict(request('cylinder'),**changes))

    def test_circle_regular_report(self):
        req=request('cylinder')
        X,E,f,_=sweep.build(req)
        v=np.zeros_like(X)
        v[:,2]=1
        m=dict(X=X,E=E,inlet_faces=f['inlet'],outlet_faces=f['outlet'],wall_faces=f['wall'])
        b=dict(inlet=dict(type='velocity_inlet',speed_m_s=1),wall=dict(type='wall_function'),
               outlet=dict(type='pressure_outlet'))
        d=req['diameter']
        c=dict(flow_model='rans',wall_sampling='centroid',boundaries=b,nu=d/1.e5,
               benchmark_spec=bm.spec(d),density=1.)
        p=-bm.smooth_darcy(1.e5)*.5*X[:,2]/d
        result=bm.compute(m,dict(X=X,E=E,u=v,p=p,it=1),c)
        self.assertLess(max(abs(r['error_pct']) for r in result['sections']),1.e-9)


class ChoiTests(unittest.TestCase):
    def setUp(self):
        t=TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        self.m,self.cfg,self.cp=fixture(self.root)

    def test_inlet_flow_and_symmetry(self):
        validate(self.cfg,True)
        x=self.m['X']
        f=self.m['inlet_faces']
        v=self.m['inlet_velocity']
        a,b,c=x[f].transpose(1,0,2)
        w=.5*np.linalg.norm(np.cross(b-a,c-a),axis=1)
        self.assertAlmostEqual(w.sum(),choi.D**2)
        self.assertAlmostEqual(np.average(v[f,0].mean(1),weights=w),choi.UB)
        self.assertGreater(np.ptp(v[np.unique(f),0]),1.)
        self.assertGreater(abs(v[:,1:]).max(),1e-6)
        _,j=cKDTree(x).query(x*[1,1,-1])
        np.testing.assert_allclose(v[j],v*[1,1,-1],atol=1e-13)
        u=self.m['initial_velocity']
        np.testing.assert_allclose(u[j],u*[1,1,-1],atol=1e-12)
        self.assertLess(u[self.m['outlet_faces'],0].max(),0.)

    def test_inner_to_outer_and_direction(self):
        X,E=self.m['X'],self.m['E']
        dist=np.array([.5,12.3,43.2,67.,88.0])
        for ang in choi.ANGLES:
            sn,cs=np.sin(np.deg2rad(ang)),np.cos(np.deg2rad(ang))
            r=X[:,0]*sn+(X[:,1]+choi.RC)*cs
            v=(r-choi.RC+choi.D/2)[:,None]*[cs,-sn,0.]
            np.testing.assert_allclose(post.profile(X,E,v,ang,dist),dist/1000,atol=1e-12)
            np.testing.assert_allclose(post.profile(X,E,0*v,ang,dist,v[E]),dist/1000,atol=1e-12)

    def test_live_and_final(self):
        np.savez(self.root/'checkpoint.npz',**self.cp)
        ticket=live.snapshot(self.root,choi.CHOI_ID)
        self.assertFalse(ticket['final'])
        folder=self.root/'benchmark_live'/ticket['folder']
        data=read(folder/'summary.json')
        self.assertAlmostEqual(data['dp_Pa'],2*choi.RC)
        self.assertEqual(len(data['scores']),6)
        self.assertEqual(data['scores'][-1]['n'],70)
        self.assertEqual(data['scores'][-1]['azore_n'],70)
        self.assertAlmostEqual(data['scores'][-1]['azore_vs_choi_m_s'],.88026547)
        self.assertEqual(len((folder/'matched.csv').read_text().splitlines()),71)
        self.assertTrue((folder/'profiles.png').stat().st_size>5000)
        self.assertFalse((self.root/'choi_report.json').exists())
        write(self.root/'result.json',dict(steps=50,converged=True,yp=39.))
        ready=live.snapshot(self.root,choi.CHOI_ID)
        self.assertTrue(ready['final'])
        self.assertNotEqual(ticket['folder'],ready['folder'])
        offline=post.report(self.root)
        self.assertTrue(offline['converged'])
        self.assertEqual(offline['scores'],data['scores'])

    def test_wrong_trace(self):
        self.cp['u'][np.unique(self.m['inlet_faces']),0]=choi.UB
        with self.assertRaisesRegex(ValueError,'developed Choi'):post.compute(self.m,self.cp,self.cfg,{})
