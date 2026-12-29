# SPDX-License-Identifier: GPL-3.0-or-later
"""Host integration tests. CUDA execution is checked separately on the selected device."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import test_step
from nodals_gui import step_mesh as grid
from nodals_gui import unified_step as ve
from nodals_gui.unified_core import read, write
from nodals_gui.live_benchmark import snapshot
from nodals_gui.unified_surface import integrate
from perf13 import runner
from perf13.units import Units
from perf13.memory import collect
from run_resident import translated


class Perf13(unittest.TestCase):
    def setUp(self):
        self.fixture=test_step.StepCase()
        self.fixture.setUp()
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def prepare(self,**kw):
        cfg,m=self.fixture.make(**kw)
        cfg.update(mesh=str(self.root/'mesh.npz'),output=str(self.root/'runs/solution'))
        np.savez(cfg['mesh'],**m)
        return cfg,m

    def test_wide_counts(self):
        plan=grid.plan(dict(grid.WIDE,cap=5000000))
        self.assertEqual(plan['tets'],4732416)

    def test_retry_perf10_preserves_case(self):
        c,m=self.prepare()
        write(self.root/'model.case',c)
        cfg=runner.configure(runner.load_case(self.root),8)
        self.assertEqual(read(self.root/'model.case')['resident_engine'],'perf10')
        self.assertFalse((self.root/'runs').exists())
        self.assertEqual(cfg['mesh'],c['mesh'])
        self.assertEqual(cfg['boundaries'],c['boundaries'])
        self.assertEqual(cfg['host_threads'],8)
        old=self.root/'runs/failed_perf10'
        old.mkdir(parents=True)
        base=translated(c)
        base['output']=str(old)
        write(old/'case.json',base)
        again=runner.configure(runner.load_case(old))
        self.assertEqual(again['output'],c['output'])
        self.assertEqual(again['mesh'],cfg['mesh'])
        self.assertEqual(again['resident_engine'],'perf13')
        with self.assertRaisesRegex(ValueError,'FGMRES'):
            runner.configure(dict(c,flow_solver='fgmres'))

    def test_three_sidewall_modes(self):
        for side in ('wall_function','slip','zero_velocity'):
            with self.subTest(side=side):
                c,m=self.prepare(sides=side,mode='perf13_simple',profile='fitted')
                self.assertEqual(c['resident_engine'],'perf13')
                cfg=runner.configure(c)
                self.assertEqual(cfg['benchmark_spec']['sides'],side)
                self.assertEqual(cfg['field_precision'],'float32')
                self.assertEqual(cfg['stabilization_metric'],'legacy')
                self.assertEqual(cfg['wall_quadrature'],'duffy_27_36')
                self.assertEqual(cfg['perf5_mode'],2)
                self.assertEqual(cfg['pressure_relaxation'],.99)
                self.assertAlmostEqual(cfg['nu']/cfg['perf13_speed_m_s']/cfg['perf13_length_m'],1/28000)
                self.assertAlmostEqual(cfg['inlet_k'],ve.K_IN)
                self.assertAlmostEqual(cfg['inlet_tau'],1/ve.OMEGA_IN)
                self.assertEqual(cfg['checkpoint_every'],c['checkpoint_every'])
                self.assertFalse(cfg['fixed_iterations'])

    def test_step_checkpoint_and_traction(self):
        c,m=self.prepare(mode='perf13_simple',sides='wall_function')
        cfg=runner.configure(c)
        u=Units(cfg['perf13_length_m'],cfg['perf13_speed_m_s'])
        X=m['X']
        v=np.zeros_like(X,dtype=np.float32)
        v[:,0]=np.tanh(X[:,0]/grid.H-ve.REF)/u.speed
        a=np.ones(len(X),dtype=np.float32)
        vel,p,k,tau,nut=u.output(v,a,a,a,a)
        np.testing.assert_allclose(p,u.speed**2)
        np.testing.assert_allclose(k,u.speed**2)
        np.testing.assert_allclose(tau,grid.H/u.speed)
        np.testing.assert_allclose(nut,u.speed*grid.H)
        state,samples=u.wall(np.ones((1,8)),np.ones((1,9)))
        np.testing.assert_allclose(state[0],[u.speed]*6+[1,1/u.time])
        np.testing.assert_allclose(samples[0],[1,1]+[grid.H]*3+[1]*4)
        write(self.root/'case.json',cfg)
        cp=dict(X=X,E=m['E'],u=vel,p=p,k=k,tau=tau,nut=nut,it=100)
        np.savez(self.root/'checkpoint.npz',**cp)
        info=snapshot(self.root,ve.STEP_ID)
        data=read(self.root/'benchmark_live'/info['folder']/'summary.json')
        self.assertLess(abs(data['estimates'][0]['mid_H']-ve.REF),.25)
        faces=self.fixture.faces
        _,groups=integrate(m,cp,cfg,faces,{k:k for k in faces},chunk=4096)
        self.assertEqual(len(groups),8)
        for group in groups:
            self.assertTrue(np.isfinite(group['reaction_force_N']).all())

    def test_peak_is_only_this_worker(self):
        stats=dict(samples=0,sampled_peak_MiB=None)
        collect(['9, 210','8, 11111','9, 9971','9, 37','9, [N/A]'],9,stats)
        self.assertEqual(stats,dict(samples=3,sampled_peak_MiB=9971))
