# SPDX-License-Identifier: GPL-3.0-or-later
"""Reduced-span Vogel–Eaton regression tests."""
import tempfile
import unittest
from pathlib import Path
import numpy as np

import test_step
from nodals_gui import step_mesh as grid, unified_step as ve, step_report as post
from nodals_gui.unified_benchmark import BENCHMARKS, attach_case
from nodals_gui.unified_core import write, read, audit_mesh
from nodals_gui.live_benchmark import snapshot
from perf13 import runner


class SlipStep(unittest.TestCase):
    def build(self, structured=True):
        case=test_step.StepCase()
        case.setUp()
        cfg,mesh=case.make(sides='slip',mode='perf13_simple')
        mesh['X'][:,2]*=grid.SLIP_WIDTH/grid.WIDTH
        b=ve.spec(structured,'slip','plug',ve.SLIP_ID)
        attach_case(cfg,mesh,b)
        return cfg,mesh

    def test_mesh_tau_planes(self):
        self.assertIn(ve.SLIP_ID,BENCHMARKS)
        p=grid.plan(dict(grid.SLIP_DEFAULT,step_id=ve.SLIP_ID))
        self.assertEqual(p['tets'],1183104)
        x,y,z=[v/grid.H for v in grid.axes(p)]
        np.testing.assert_allclose(np.diff(z),.125)
        np.testing.assert_allclose(z[[0,-1]],[-1.5,1.5])
        np.testing.assert_allclose(np.diff(y)[:8],[.3]+[.1]*7)
        np.testing.assert_allclose(y[8:25],1+ve.D)
        for station in grid.STATIONS:self.assertLess(min(abs(x-station)),1.e-10)
        self.assertEqual(grid.plan(grid.WIDE)['tets'],4732416)

    def test_independent_heights_and_symmetry(self):
        p=dict(grid.SLIP_DEFAULT,step_id=ve.SLIP_ID,step_first=.002,wall_first=.004,floor_first=.007)
        x,y,z=grid.axes(grid.plan(p))
        self.assertAlmostEqual(x[p['up']+1],.002)
        self.assertAlmostEqual(y[1],.007)
        self.assertAlmostEqual(y[9]-grid.H,.004)
        self.assertAlmostEqual(y[-1]-y[-2],.004)
        for axis in (x,y,z):self.assertTrue((np.diff(axis)>0).all())
        args=dict(grid.PREVIEW,step_id=ve.SLIP_ID,cap=100000)
        X,E,F,_=grid.build(args)
        _,_,audit=audit_mesh(X,E,F)
        self.assertAlmostEqual(audit['volume_m3'],grid.volume(grid.SLIP_WIDTH))
        ve.check_geometry(X,F,grid.SLIP_WIDTH)
        with self.assertRaises(ValueError):ve.check_geometry(X,F)
        with self.assertRaises(ValueError):grid.plan(dict(args,span=7))

    def test_solver_masks(self):
        with self.assertRaises(ValueError):ve.spec(True,'wall_function','plug',ve.SLIP_ID)
        cfg,m=self.build()
        with tempfile.TemporaryDirectory() as tmp:
            cfg['mesh']=str(Path(tmp)/'mesh.npz')
            np.savez(cfg['mesh'],**m)
            c=runner.configure(cfg,2)
            self.assertEqual(c['perf13_length_m'],grid.H)
            self.assertEqual(c['pressure_relaxation'],.3)
            for side in ('left','right'):
                self.assertEqual(c['boundaries'][side]['type'],'slip')
            np.savez(cfg['mesh'],**dict(m,traction_faces=m['wall_faces']))
            with self.assertRaisesRegex(ValueError,'coverage'):runner.configure(cfg,2)

    def test_error_plot_and_gap(self):
        for structured in (True,False):
            cfg,m=self.build(structured)
            with tempfile.TemporaryDirectory() as tmp:
                run=Path(tmp)
                cfg['mesh']=str(run/'mesh.npz')
                np.savez(cfg['mesh'],**m)
                write(run/'case.json',cfg)
                for it,dx in [(100,None),(200,.6),(300,-.6)]:
                    u=np.zeros_like(m['X'])
                    if dx is not None:u[:,0]=np.tanh(m['X'][:,0]/ve.H-ve.REF-dx)
                    np.savez(run/'checkpoint.npz',X=m['X'],E=m['E'],u=u,it=it)
                    ticket=snapshot(run,ve.SLIP_ID)
                    folder=run/'benchmark_live'/ticket['folder']
                    d=read(folder/'summary.json')
                    self.assertEqual(len(d['wall_stats']),4)
                    self.assertTrue((folder/'reattachment_errors.png').stat().st_size>1000)
                    self.assertTrue((folder/'reattachment_history.csv').is_file())
                    self.assertAlmostEqual(d['reference_mm'],254.)
                rows=d['viewed_history']
                self.assertEqual([r['iteration'] for r in rows],[100,200,300])
                self.assertIsNone(rows[0]['error_pct'])
                self.assertGreater(rows[1]['error_pct'],0.)
                self.assertLess(rows[2]['error_pct'],0.)
                self.assertAlmostEqual(rows[2]['span_error_pct'],100*(rows[2]['span_H']/ve.REF-1))
                with self.assertRaises(ValueError):snapshot(run,ve.STEP_ID)
