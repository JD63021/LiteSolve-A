# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent checks of the MMS norms, loads, refinement and status handling."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from nodals_gui import pipe_mms as pm
from nodals_gui.mms_norms import norms,add_rates
from nodals_gui.unified_core import audit_mesh,read
from nodals_gui.unified_benchmark import MMS_ID,LAMINAR_BENCHMARKS


class PipeMMS(unittest.TestCase):
    def setUp(self):
        self.c=pm.settings(dict(density=2.1,diameter=.19,length_D=1.5))
        self.r=pm.plan(self.c)[0]
        self.X,self.E,self.F=pm.mesh(self.c,self.r)

    def test_counts_and_faceted_volume(self):
        self.assertIn(MMS_ID,LAMINAR_BENCHMARKS)
        for base in [1,2,3]:
            c=pm.settings(dict(base=base,levels=2,axial=3))
            a,b=pm.plan(c)
            self.assertEqual(a['tets']*8,b['tets'])
            self.assertAlmostEqual(a['h_m'],2*b['h_m'])
            X,E,F=pm.mesh(c,a)
            _,_,audit=audit_mesh(X,E,F)
            n=a['sectors']
            self.assertAlmostEqual(audit['volume_m3'],n*c['diameter']**2*np.sin(2*np.pi/n)/8*c['length'])
            self.assertEqual(len(E),a['tets'])
            self.assertEqual(len(X),a['nodes'])

    def test_cap(self):
        with self.assertRaises(ValueError):pm.mesh(dict(self.c,cap=100),self.r)
        with self.assertRaises(ValueError):pm.settings(dict(levels=1))
        with self.assertRaises(ValueError):pm.settings(dict(tol=0))

    def test_trace_and_load(self):
        c,X,F=self.c,self.X,self.F
        D,U=c['diameter'],c['speed']
        nodes=np.unique(F['inlet'])
        normals=np.tile([0.,0.,-1.],(len(F['inlet']),1))
        trace=pm.inlet(X,F['inlet'],None,normals,nodes,
                       dict(profile=pm.ID,diameter_m=D,speed_m_s=U),np.unique(F['wall']))
        self.assertAlmostEqual(trace[:,2].max(),2*U)
        self.assertEqual(np.linalg.norm(trace[:,:2]),0.)
        self.assertEqual(np.max(np.abs(trace[np.isin(nodes,F['wall'])])),0.)
        f=F['outlet']
        applied=pm.outlet_load(X,f,c).reshape(3,-1).T
        # Independent degree-two triangle quadrature for each component.
        exact=np.zeros_like(applied)
        for face in f:
            t=X[face]
            area=np.linalg.norm(np.cross(t[1]-t[0],t[2]-t[0]))/2
            for N in (np.ones(3)+3*np.eye(3))/6:
                xy=N@t[:,:2]
                force=-16*c['nu']*U/D**2*xy
                exact[face,:2]+=area/3*N[:,None]*force
        np.testing.assert_allclose(applied,exact,atol=1.e-17)
        self.assertLess(np.sum(applied*X),0)

    def test_pressure_gauge_and_velocity_interpolation(self):
        c,X,E=self.c,self.X,self.E
        u=np.zeros_like(X)
        u[:,2]=pm.axial_speed(X,c['diameter'],c['speed'])
        p=32*c['nu']*c['speed']*(c['length']-X[:,2])/c['diameter']**2
        r=norms(X,E,u,p+17,c)
        self.assertAlmostEqual(r['p_shift_Pa'],17*c['density'])
        self.assertLess(r['pressure_L2'],1.e-13)
        # All nodal discrepancies vanish but the interior parabola is quadratic.
        self.assertGreater(r['velocity_L2'],1.e-6)
        u[:,0]=.36
        q=norms(X,E,u,p,c)
        self.assertAlmostEqual(q['velocity_L2']**2-r['velocity_L2']**2,.36**2*r['volume_m3'])

    def test_against_independent_high_order_quadrature(self):
        # Tensor product Duffy integration on unrelated, unequal-volume elements.
        X=self.X
        E=self.E[::17]
        c=self.c
        rng=np.random.default_rng(42)
        u=rng.normal(size=X.shape)
        p=rng.normal(size=len(X))
        r=norms(X,E,u,p,c)
        ab,w=np.polynomial.legendre.leggauss(4)
        a,b,d=np.array(np.meshgrid(*([(ab+1)/2]*3),indexing='ij')).reshape(3,-1)
        weights=np.einsum('i,j,k->ijk',w,w,w).ravel()/8*(1-a)**2*(1-b)
        N=np.c_[(1-a)*(1-b)*(1-d),a,(1-a)*b,(1-a)*(1-b)*d]
        x=N@X[E]
        W=np.linalg.det(X[E[:,1:]]-X[E[:,:1]])[:,None]*weights
        err=N@u[E]
        err[:,:,2]-=pm.axial_speed(x,c['diameter'],c['speed'])
        dp=c['density']*(p[E]@N.T-32*c['nu']*c['speed']*(c['length']-x[:,:,2])/c['diameter']**2)
        shift=np.sum(dp*W)/W.sum()
        self.assertAlmostEqual(r['p_shift_Pa'],shift,places=13)
        self.assertAlmostEqual(r['velocity_L2'],np.sqrt(np.sum(W*np.sum(err**2,axis=2))),places=13)
        self.assertAlmostEqual(r['pressure_L2'],np.sqrt(np.sum(W*(dp-shift)**2)),places=13)

    def test_orders_are_measured(self):
        first=add_rates(dict(h_m=2.,velocity_L2=2**1.7,pressure_L2=2**2.1))
        self.assertIsNone(first['pressure_order'])
        last=add_rates(dict(h_m=1.,velocity_L2=1.,pressure_L2=1.),first)
        self.assertAlmostEqual(last['velocity_order'],1.7)
        self.assertAlmostEqual(last['pressure_order'],2.1)
        self.assertIsNone(add_rates(dict(h_m=1.,velocity_L2=1.,pressure_L2=0.),first)['pressure_order'])

    def test_reject_failed_or_stale_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            np.savez(folder/'checkpoint.npz',X=self.X,E=self.E,p=np.zeros(len(self.X)),u=self.X,it=3)
            for result in [dict(converged=False,steps=3),dict(converged=True,steps=4)]:
                with self.assertRaises(ValueError):pm.measure(folder,self.c,self.r,result)

    def test_example(self):
        folder=pm.APP.parent/'examples/pipe_mms_cpu'
        d=read(folder/'summary.json')
        self.assertEqual(d['status'],'complete')
        self.assertEqual([row['tets'] for row in d['rows']],[480,3840,30720,245760])
        for row in d['rows']:
            self.assertTrue((folder/row['folder']/'history.json').is_file())
            self.assertTrue(list((folder/row['folder']/'vtu').glob('flow_*.vtu')))
        self.assertAlmostEqual(d['rows'][-1]['velocity_order'],2.,delta=.08)
        self.assertAlmostEqual(d['rows'][-1]['pressure_order'],1.5,delta=.08)


if __name__=='__main__':
    unittest.main()
