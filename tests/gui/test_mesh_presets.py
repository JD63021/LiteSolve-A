# SPDX-License-Identifier: GPL-3.0-or-later
import tempfile
import unittest
from pathlib import Path
from nodals_gui import mesh_presets as catalog
from nodals_gui.unified_core import write


class SavedMeshTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cylinder(self, hour, method='gmsh', **overrides):
        project = self.root / f'DFG_3D1Z_{hour}'
        run = project / f'run_3d1z_20261228_{hour:02}0000_123456'
        run.mkdir(parents=True)
        settings = dict(method=method, h=.015, sectors=80, span=40,
                        gpu=3, solver_root='/private', cap=1300000)
        write(run/'case.json',dict(benchmark_spec=dict(id=catalog.CYLINDER_ID,settings=settings)))
        write(run/'result.json',{**catalog.TARGET,'converged':True,'steps':224,'tets':101,**overrides})
        return run

    def test_match_all_three_values_and_method(self):
        exact = self.cylinder(12)
        self.cylinder(13, method='swept')
        self.cylinder(14, cd=5.8652027, steps=189)
        self.cylinder(15, cl=-.0100494362)
        self.cylinder(16, dp=.17)
        self.cylinder(17, converged=False)
        entries,_ = catalog.discover([self.root])
        preset = entries[catalog.CYLINDER_ID]
        self.assertEqual(preset.run,exact)
        self.assertEqual(preset.data['h'],.015)
        self.assertFalse({'solver_root','gpu'} & set(preset.data))
        self.assertFalse(catalog.check_raw(preset))

    def test_no_substitute(self):
        self.cylinder(9, steps=189)
        self.assertEqual(catalog.discover([self.root])[0],{})

    def test_steps_stay_separate(self):
        for i,key in enumerate([catalog.STEP_ID,catalog.SLIP_ID]):
            project = self.root/f'project_{i}'
            project.mkdir()
            write(project/'mesh_request.json',dict(source='ve_step',step_id=key,
                  cap=2000000,structured=True,up=38,near=125,tail=50,lower=8,
                  upper=32,span=96 if i==0 else 16,floor_first=.01143,wall_first=.006))
            for hour in [13,12,15,14,16]:
                run=project/'runs'/f'solution_perf13_simple_20261228_{hour}0000_000001'
                run.mkdir(parents=True)
                write(run/'case.json',dict(mesh='old.npz',benchmark_spec=dict(id=key),
                     flow_model='laminar' if hour==16 else 'rans'))
                if hour!=14:
                    write(run/'result.json',dict(tets=1000+hour,status='FAILED' if hour==15 else 'COMPLETE_FIXED'))
        entries,_=catalog.discover([self.root])
        self.assertEqual(entries[catalog.STEP_ID].tets,1013)
        self.assertEqual(entries[catalog.STEP_ID].data['span'],96)
        self.assertEqual(entries[catalog.SLIP_ID].data['span'],16)
        self.assertAlmostEqual(entries[catalog.SLIP_ID].data['step_first'],.00381)
