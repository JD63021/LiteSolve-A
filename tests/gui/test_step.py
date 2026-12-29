# SPDX-License-Identifier: GPL-3.0-or-later
import tempfile
import unittest
from pathlib import Path
import numpy as np
from nodals_gui import step_mesh as grid
from nodals_gui import unified_step as ve
from nodals_gui import step_report as post
from nodals_gui import step_worker
from nodals_gui.unified_core import audit_mesh,group_faces,configure,write,read
from nodals_gui.live_benchmark import snapshot
from run_resident import validate

class StepCase(unittest.TestCase):
    def setUp(self):
        self.req=dict(grid.PREVIEW,near=36,cap=200000)
        self.X,self.E,self.faces,self.plan=grid.build(self.req)

    def make(self,structured=True,sides='zero_velocity',profile='plug',mode='resident_simple'):
        conditions={k:dict(type=v,speed=ve.SPEED,k=ve.K_IN,omega=ve.OMEGA_IN,pressure=0)
                    for k,v in grid.KINDS.items()}
        if sides=='slip':
            for key in ('left','right'):conditions[key]['type']='slip'
        _,bc=group_faces(self.faces,{k:k for k in self.faces},conditions,'rans')
        s=dict(physics='rans',scheme='steady',wall='bf3',backend='gpu',mode=mode,density=1.225,nu=ve.NU)
        cfg=configure({},s,bc,'mesh.npz','results/step')
        walls=np.vstack([self.faces[k] for k in grid.WALLS])
        m=dict(X=self.X,E=self.E,inlet_faces=self.faces['inlet'],outlet_faces=self.faces['outlet'],wall_faces=walls,
               inlet_patch_inlet=self.faces['inlet'],outlet_patch_outlet=self.faces['outlet'],
               traction_faces=walls,turbulence_wall_faces=walls,**{'patch_'+k:self.faces[k] for k in grid.WALLS})
        if sides=='slip':
            m['traction_faces']=m['turbulence_wall_faces']=np.vstack([self.faces[k] for k in grid.WALLS if k not in ('left','right')])
        ve.attach_case(cfg,m,ve.spec(structured,sides,profile))
        return cfg,m

    def test_reflection_and_spacing(self):
        X,E=self.X,self.E
        _,_,audit=audit_mesh(X,E,self.faces)
        self.assertEqual(audit['tets'],self.plan['tets'])
        self.assertAlmostEqual(audit['volume_m3'],grid.VOLUME)
        for k in grid.WALLS:
            height=self.req['floor_first' if k=='floor' else 'wall_first']
            np.testing.assert_allclose(4*np.array(audit['faces'][k]['centroid_distance_m']),height)
        nz=self.req['span']
        i=np.arange(len(X))
        refl=i+nz-2*(i%(nz+1))
        np.testing.assert_allclose(X[refl],X*[1,1,-1])
        self.assertEqual({tuple(a) for a in np.sort(E,axis=1)},{tuple(a) for a in np.sort(refl[E],axis=1)})
        self.assertGreater(np.linalg.det(X[E[:,1:]]-X[E[:,:1]]).min(),0)

    def test_size_guards(self):
        for kw in [dict(span=13),dict(lower=2),dict(cap=100),dict(wall_first=.05),
                   dict(floor_first=.028,wall_first=.015)]:
            with self.assertRaises(ValueError):grid.build(dict(self.req,**kw))
        self.assertEqual(grid.plan(grid.DEFAULT)['tets'],1036800)
        self.assertEqual(grid.plan(grid.COARSE)['tets'],274944)

    def test_estimates(self):
        est=ve.guidance(ve.SPEED,ve.NU,40)
        self.assertAlmostEqual(est['floor']['first'],.00628487,places=7)
        self.assertAlmostEqual(est['other']['first'],.0055122,places=7)
        for row in est.values():
            self.assertAlmostEqual(row['first']*row['ut']/(4*ve.NU),40)
        with self.assertRaises(ValueError):ve.guidance(0,ve.NU,30)

    def test_fitted_inlet_and_fixed_sidewall_velocity_map(self):
        cfg,m=self.make(profile='fitted')
        sides=np.unique(np.vstack([m['patch_left'],m['patch_right']]))
        inlet=np.zeros(len(self.X),bool)
        inlet[m['inlet_faces']]=True
        ids=np.flatnonzero(inlet)
        free=step_worker.velocity_dofs(m,inlet,len(inlet))
        self.assertEqual(len(free),3*(len(inlet)-len(np.union1d(sides,ids))))
        self.assertFalse(np.isin(free%len(inlet),sides).any())
        self.assertTrue(np.array_equal(np.flatnonzero(inlet),ids))
        self.assertEqual(cfg['boundaries']['left']['velocity_constraint'],'zero')
        self.assertFalse(np.any(m['initial_velocity'][sides]))
        self.assertTrue(np.any((m['inlet_velocity'][ids,0]>0)&(m['inlet_velocity'][ids,0]<ve.SPEED)))
        self.assertTrue(np.any(self.make(sides='wall_function')[1]['inlet_velocity'][sides]))
        with self.assertRaises(RuntimeError):step_worker.adapt('unknown resident version')

    def test_crossings(self):
        self.assertEqual(post.crossing([1,2,3,4],[1,-2,0,2]),(3.,[3.]))
        self.assertEqual(post.crossing([1,2,3,4],[-1,1,-1,1]),(3.5,[1.5,3.5]))
        for v in ([1,1,1],[-1,-1,0],[-1,1,-1],[0,0,0]):
            self.assertIsNone(post.crossing([1,2,3],v)[0])
        with self.assertRaises(ValueError):post.crossing([1,2],[np.nan,1])

    def test_live_step_and_area_clipping(self):
        for structured in [True,False]:
            cfg,m=self.make(structured)
            u=np.zeros_like(self.X)
            u[:,0]=np.tanh(self.X[:,0]/grid.H-ve.REF)
            u[abs(self.X[:,2])>.224999]=0.
            with tempfile.TemporaryDirectory() as td:
                root=Path(td)
                cfg['mesh']=str(root/'mesh.npz')
                np.savez(cfg['mesh'],**m)
                validate(cfg,True)
                write(root/'case.json',cfg)
                np.savez(root/'checkpoint.npz',X=self.X,E=self.E,u=u,it=90)
                folder=root/'benchmark_live'/snapshot(root,ve.STEP_ID)['folder']
                d=read(folder/'summary.json')
                self.assertEqual(len(d['wall_stats']),6)
                self.assertEqual(d['side_max_m_s'],0.)
                self.assertFalse(d['converged'])
                for f in ['reattachment','wall_yplus','floor_profiles']:self.assertTrue((folder/(f+'.csv')).is_file())
                for key in ['mid_H','span_H']:
                    self.assertLess(abs(d['estimates'][0][key]-ve.REF),.25)
                self.assertAlmostEqual(d['reference_mm'],254.)
                self.assertEqual(len(d['curves']['x_H']),self.req['near']+self.req['tail'] if structured else 100)

    def test_no_crossing_and_mismatched_field(self):
        cfg,m=self.make()
        cp=dict(X=self.X,E=self.E,u=np.zeros_like(self.X),it=10)
        d,=post.compute(m,cp,cfg,{})
        self.assertIsNone(d['estimates'][0]['mid_H'])
        self.assertIsNone(d['estimates'][0]['error_pct'])
        cp['u'][m['patch_left'][0,0],0]=1.
        with self.assertRaisesRegex(ValueError,'sidewall'):post.compute(m,cp,cfg,{})
        with self.assertRaisesRegex(ValueError,'differ'):post.compute(m,dict(cp,X=self.X+1.),cfg,{})
