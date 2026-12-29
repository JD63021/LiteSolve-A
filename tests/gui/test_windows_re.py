# SPDX-License-Identifier: GPL-3.0-or-later
"""Qt to prepared CPU and GPU inputs, without calling either solver."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from nodals_gui import unified_benchmark as bm, unified_bridge, symmetric_mesh
from nodals_gui.unified_core import read,write


class Reynolds(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from nodals_gui.windows_workspace import WindowsWorkspace
        self.app=QApplication.instance() or QApplication([])
        tmp=tempfile.TemporaryDirectory(prefix='Re test ')
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)
        settings=QSettings(str(self.path/'user.ini'),QSettings.Format.IniFormat)
        with patch('nodals_gui.unified_launcher.QSettings',return_value=settings), \
             patch('nodals_gui.unified_gui.QSettings',return_value=settings):
            self.w=WindowsWorkspace()
            self.w.open_mode('benchmark/'+bm.PIPE_ID)
        self.addCleanup(self.w.close)
        self.c=self.w.stack.currentWidget()
        self.c.output_root.setText(tmp.name)

    def test_rescan_not_required(self):
        from PySide6.QtCore import QSignalBlocker
        c=self.c
        with patch.object(c,'launch'):
            c.scan()
        write(c.project/'geometry.json',dict(source='cylinder',gmsh_version='5.0',
              faces=[dict(id=str(i),label=n,suggested=n,area=1.)
                     for i,n in enumerate(['wall','outlet','inlet'],1)]))
        c.scan_complete()
        self.assertIn('100,000',c.yplus_label.text())
        self.assertIn('OFF',c.layer_input_label.text())
        c.layer_table.cellWidget(0,3).setChecked(True)
        self.assertNotIn('OFF',c.layer_input_label.text())
        c.prepared_key='stale'
        for value in ('1000000','1M','1e6','1,000,000','1000k'):
            c.target_re.setText(value)
            _,bc=c.get_boundaries()
            self.assertAlmostEqual(float(bc['inlet']['speed']),164.312148481,8)
            self.assertAlmostEqual(float(bc['inlet']['k']),101.24430802,7)
            self.assertAlmostEqual(float(bc['inlet']['omega']),2952.05795865,6)
            self.assertAlmostEqual(float(c.thickness.text()),.0009320436133,11)
            self.assertIn('1,000,000',c.yplus_label.text())
            self.assertIsNone(c.prepared_key)
        c.fields['nu'].setText('1.e-5')
        self.assertAlmostEqual(float(c.get_boundaries()[1]['inlet']['speed']),10/.0889,7)
        c.bc_table.item(2,2).setText('20')
        self.assertAlmostEqual(float(c.target_re.text()),177800.)
        c.get_boundaries()
        with QSignalBlocker(c.bc_table):c.bc_table.item(2,2).setText('21')
        with self.assertRaisesRegex(ValueError,'disagrees'):c.get_boundaries()
        c.target_re.setText('1e')
        self.assertFalse(c.thickness.text())
        with self.assertRaises(ValueError):c.require_geometry()

    def test_prepared_inputs(self):
        from cpu_mpi import runner as cpu
        from perf13 import runner as gpu
        c=self.c
        c.method.setCurrentIndex(c.method.findData(True))
        with patch.object(c,'launch'):c.scan()
        symmetric_mesh.run(c.scan_req,c.project,True)
        c.scan_complete()
        c.grid_first.setText('0.006')
        c.grid_axial.setText('2')
        c.grid_sectors.setText('16')
        with patch.object(c,'launch'):c.generate_mesh()
        symmetric_mesh.run(read(c.project/'mesh_request.json'),c.project,False)
        c.mesh_complete()
        c.mpi_cores.setValue(1)
        for mode,re in [('mpi_simple',100000),('mpi_simple',1000000),('perf13_simple',1000000)]:
            c.mode.setCurrentIndex(c.mode.findData(mode))
            c.target_re.setText(str(re))
            self.assertEqual(c.grid_first.text(),'0.006')
            with patch.object(c,'launch'):c.prepare()
            unified_bridge.prepare(self.path,c.project)
            c.prepare_complete()
            c.require_prepared()
            case=c.project/'model.case'
            cfg=cpu.load_case(case,1) if mode=='mpi_simple' else gpu.configure(gpu.load_case(case),threads=1)
            with np.load(cfg['mesh'],allow_pickle=False) as m:
                area,flux,_,_=bm.inlet_flux(m,m['inlet_velocity'])
            measured=flux/area*.0889/cfg['nu']
            self.assertAlmostEqual(measured/re,1.,places=6)
            self.assertIn(f'{re:,}',c.review_info.text())
            print(mode,'prepared inlet Re',measured)
            if re==100000:
                c.target_re.setText('1M')
                with self.assertRaises(ValueError):c.require_prepared()

if __name__=='__main__':unittest.main()
