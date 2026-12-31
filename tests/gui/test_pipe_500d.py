# SPDX-License-Identifier: GPL-3.0-or-later
"""Verify the full-length grid, solver handoff and reports with analytic P1 fields."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from nodals_gui import pipe_500d as vm, unified_benchmark as bm, symmetric_mesh as sweep
from nodals_gui import live_benchmark, mesh_presets
from nodals_gui.run_pipe_500d import parser, request
from nodals_gui.unified_core import configure, read, write
from perf13 import runner


class Pipe500D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.root=root=Path(cls.tmp.name)
        cls.req=req=request(parser().parse_args(['--sectors','16','--axial','2']))
        X,E,faces,cls.plan=sweep.build(req)
        vm.check_sweep(X,E,faces,req)
        b=dict(inlet=dict(type='velocity_inlet',**bm.inlet_defaults(vm.D,vm.NU,vm.RE)),
               outlet=dict(type='pressure_outlet',pressure_Pa=0),wall=dict(type='wall_function'))
        s=dict(physics='rans',backend='gpu',wall='bf3',nu=vm.NU,density=vm.RHO,mode='perf13_simple')
        cfg=configure({},s,b,root/'mesh.npz',root/'solution')
        cls.mesh=m=vm.resident_mesh(X,E,faces,cfg)
        bm.attach_case(cfg,m,vm.spec())
        np.savez(root/'mesh.npz',**m)
        cls.cfg=runner.configure(cfg)
        write(root/'case.json',cls.cfg)
        # Exact face means are axial. Nonzero pressure datum catches a hardwired p_out.
        slope=21788.695149418083/vm.L
        cls.cp=dict(X=X,E=E,u=m['initial_velocity'],it=80,
                    p=(137+slope*(vm.L-X[:,2])+3200*X[:,0]-470*X[:,1])/vm.RHO)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_nominal_reference_and_grid(self):
        req=request(parser().parse_args([]))
        p=sweep.plan(req)
        self.assertEqual(p['intervals'],[2000,0,0])
        self.assertEqual(p['expected_tets'],1296000)
        self.assertAlmostEqual(p['widths_m'][1]/p['widths_m'][0],1.2)
        self.assertEqual(self.plan['reflections'],['x','y'])
        self.assertEqual(self.cp['X'][:,2].max(),2.)
        self.assertEqual(self.cfg['tau_floor_s'],1e-12)
        self.assertEqual(self.cfg['perf13_length_m'],vm.D)
        self.assertEqual(self.cfg['perf13_speed_m_s'],50.)
        self.assertGreater(self.cfg['benchmark_continuity_scale'],0)
        self.assertAlmostEqual(vm.RE,13691.740248127866,places=7)
        self.assertAlmostEqual(bm.smooth_darcy(vm.RE),.0284587038686277,places=13)
        self.assertEqual(mesh_presets.clean_request(vm.ID,req),req)
        for patch in [dict(length=.2),dict(structured=False),dict(growth=1.)]:
            with self.assertRaises(ValueError):mesh_presets.clean_request(vm.ID,dict(req,**patch))

    def test_gauge_and_ten_sections(self):
        d=bm.compute(self.mesh,self.cp,self.cfg,dict(converged=True,steps=80))
        self.assertTrue(d['converged'])
        self.assertEqual(len(d['stations']),11)
        self.assertEqual(len(d['sections']),11)
        self.assertAlmostEqual(d['total']['p_end_Pa'],137.)
        self.assertAlmostEqual(d['total']['dp_Pa'],21788.695149418083,places=7)
        self.assertAlmostEqual(d['total']['published_error_pct'],100*(21788.695149418083/21744.-1))
        for i,r in enumerate(d['sections'][1:]):
            self.assertEqual((r['from_D'],r['to_D']),(50*i,50*(i+1)))
            self.assertAlmostEqual(r['dp_Pa'],2178.8695149418083,places=7)
            self.assertAlmostEqual(r['error_pct'],0.,places=9)
        self.assertAlmostEqual(d['section_sum_minus_total_Pa'],0.)

    def test_nonuniform_entrance_and_signed_error(self):
        x=self.cp['X'][:,2]
        p=.96*self.cp['p']+(300.*np.maximum(1-x/.2,0.)-1000.)/vm.RHO
        d=bm.compute(self.mesh,dict(self.cp,p=p),self.cfg)
        self.assertFalse(d['converged'])
        self.assertAlmostEqual(d['sections'][1]['dp_Pa']-d['sections'][2]['dp_Pa'],300.)
        self.assertAlmostEqual(d['total']['dp_Pa'],.96*21788.695149418083+300.)
        for row in d['sections'][2:]:self.assertAlmostEqual(row['error_pct'],-4.,places=9)

    def test_reject_changed_inlet_or_fluid(self):
        u=self.cp['u'].copy()
        u[0,2]=35.
        with self.assertRaisesRegex(ValueError,'uniform'):
            bm.compute(self.mesh,dict(self.cp,u=u),self.cfg)
        with self.assertRaisesRegex(ValueError,'density'):
            bm.compute(self.mesh,self.cp,dict(self.cfg,density=1.))
        with self.assertRaises(ValueError):
            bm.check_spec(dict(vm.spec(),windows_D=[[0,500]]))

    def test_live_and_disk(self):
        root=self.root
        np.savez(root/'checkpoint.npz',**self.cp)
        write(root/'result.json',dict(steps=65,converged=True))
        t=live_benchmark.snapshot(root,vm.ID)
        self.assertFalse(t['final'])
        interim=read(root/'benchmark_live'/t['folder']/'moody_sections.json')
        self.assertFalse(interim['converged'])
        write(root/'result.json',dict(steps=80,converged=True,yp=22.))
        t=live_benchmark.snapshot(root,vm.ID)
        self.assertTrue(t['final'])
        d=bm.report(root)
        self.assertTrue(d['converged'])
        self.assertEqual(d['reported_centroid_yplus'],22.)
        self.assertEqual(d['sections'],interim['sections'])
        with (root/'moody_sections.csv').open() as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),11)
        self.assertEqual(rows[0]['scope'],'total')
        self.assertEqual(rows[-1]['scope'],'section')
        self.assertEqual(rows[-1]['published_dp_Pa'],'')
        with (root/'moody_stations.csv').open() as f:self.assertEqual(len(list(csv.DictReader(f))),11)
