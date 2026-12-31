# SPDX-License-Identifier: GPL-3.0-or-later
import tempfile
import unittest
from pathlib import Path
import numpy as np
from nodals_gui import unified_benchmark as bm, poiseuille as hp, schaefer as dfg
from nodals_gui.live_benchmark import snapshot
from nodals_gui.unified_core import read,write
from test_benchmark import cylinder


def pipe_case():
    D=.25
    mesh,_=cylinder(D)
    cfg=dict(flow_model='laminar',time_scheme='steady',wall_sampling='none',
             density=3.,nu=.0025,boundaries=dict(
                 inlet=dict(type='velocity_inlet',speed_m_s=.2),
                 outlet=dict(type='pressure_outlet',pressure_Pa=0.),
                 wall=dict(type='no_slip')))
    bm.attach_case(cfg,mesh,hp.spec(D))
    X=mesh['X']
    gradient=32*cfg['nu']*.2/D**2
    p=(50*D-X[:,2])*gradient+3.
    cp=dict(X=X,E=mesh['E'],p=p,u=mesh['inlet_velocity'].copy(),it=7)
    return mesh,cfg,cp


class LaminarBenchmarks(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(len(bm.MPI_BENCHMARKS),6)
        self.assertEqual(set(bm.RANS_BENCHMARKS),set(bm.MPI_BENCHMARKS)|{bm.PIPE_500D_ID,'enayet_bend_90'})
        self.assertEqual(set(bm.LAMINAR_BENCHMARKS),{dfg.ID,bm.LAMINAR_ID,bm.MMS_ID})
        self.assertFalse(set(bm.RANS_BENCHMARKS)&set(bm.LAMINAR_BENCHMARKS))

    def test_parabolic_trace(self):
        mesh,cfg,cp=pipe_case()
        a,q,*_=bm.inlet_flux(mesh,cp['u'])
        self.assertAlmostEqual(q/a,.2)
        self.assertEqual(abs(cp['u'][mesh['wall_faces']]).max(),0.)
        f=mesh['inlet_faces']
        ids=np.unique(f)
        bc=cfg['boundaries']['inlet']
        u=hp.normal_values(mesh['X'],f,None,np.tile([0.,0.,-1.],(len(f),1)),ids,bc,np.unique(mesh['wall_faces']))
        np.testing.assert_allclose(u,cp['u'][ids])
        cp['u'][ids,2]=.2
        with self.assertRaisesRegex(ValueError,'parabolic'):
            hp.compute(mesh,cp,cfg)

    def test_pressure_and_physics(self):
        mesh,cfg,cp=pipe_case()
        d=hp.compute(mesh,cp,cfg)
        self.assertEqual(len(d['sections']),5)
        self.assertAlmostEqual(d['Re'],20.)
        self.assertAlmostEqual(d['reference_darcy'],3.2)
        self.assertAlmostEqual(d['reference_gradient_Pa_m'],.768)
        np.testing.assert_allclose([r['error_pct'] for r in d['sections']],0,atol=1.e-9)
        cfg['boundaries']['wall']['type']='wall_function'
        with self.assertRaises(ValueError):hp.compute(mesh,cp,cfg)

    def test_atomic_reports(self):
        mesh,cfg,cp=pipe_case()
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            np.savez(folder/'mesh.npz',**mesh)
            np.savez(folder/'checkpoint.npz',**cp)
            write(folder/'case.json',dict(cfg,mesh='mesh.npz'))
            t=snapshot(folder,bm.LAMINAR_ID)
            self.assertFalse(t['final'])
            write(folder/'result.json',dict(steps=7,converged=True))
            t=snapshot(folder,bm.LAMINAR_ID)
            self.assertTrue(t['final'])
            f=folder/'benchmark_live'/t['folder']
            self.assertTrue(read(f/'summary.json')['converged'])
            for fn in ['sections.csv','profile_25D.csv','stations.csv']:
                self.assertTrue((f/fn).is_file())
            with self.assertRaises(ValueError):snapshot(folder,bm.PIPE_ID)

    def test_cylinder_3d(self):
        c=dfg.settings({})
        self.assertEqual((c['backend'],c['mode']),('gpu','segregated'))
        with self.assertRaises(ValueError):dfg.settings(dict(mode='simple_full'))
        X,E=dfg.mesh.swept(c)
        self.assertEqual(E.shape,(dfg.mesh.count(c),4))
        f=dfg.mesh.exterior(X,E)
        self.assertEqual(set(f),set(dfg.WALLS)|{'inlet','outlet'})
        np.testing.assert_allclose(X[dfg.mesh.tap_ids(X,f['cylinder'])],dfg.mesh.TAPS)
        self.assertAlmostEqual(dfg.SCALE,.00082)


if __name__=='__main__':unittest.main()
