# SPDX-License-Identifier: GPL-3.0-or-later
import unittest,tempfile
from pathlib import Path
import numpy as np
from nodals_gui.enayet import DEFAULT,RUN,build,prepare,read
from nodals_gui.enayet_report import sample,reference

class Enayet(unittest.TestCase):
    def test_bend(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);build(d,DEFAULT)
            h=read(d/'mesh.json')
            self.assertTrue(h['mirror_verified'])
            self.assertEqual(h['tets'],8748)
            cfg=prepare(d,dict(RUN,tau_floor_s=1e-10,integrated_budget=True))
            self.assertEqual(cfg['tau_floor_s'],1e-10)
            self.assertTrue(cfg['integrated_budget'])
            x,ex=reference('experimental')[:,1:-1]
            fl=np.interp(x,*reference('fluent'))
            self.assertAlmostEqual(float(np.mean((ex-fl)**2)**.5),.07491156374448628)
            with np.load(d/'mesh.npz') as m:
                X=m['X'];U=X/10+1;ang=np.deg2rad(75)
                q=np.linspace(0,1,101)
                v,s=sample(X,m['E'],m['wall_faces'],U,q)
                xyz=np.array([0.,2.8,0.])+(q[:,None]-3.3)*np.array([-np.sin(ang),np.cos(ang),0.])
                np.testing.assert_allclose(v,np.linalg.norm(1+xyz/10,axis=1),atol=1e-8)

    def test_gpu_benchmarks_keep_their_own_defaults(self):
        import os
        from unittest.mock import patch
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication,QMessageBox
        from nodals_gui.unified_launcher import ModeWorkspace
        from nodals_gui import vmfl003 as vm
        app=QApplication.instance() or QApplication([])
        with patch.dict(os.environ,dict(LITESOLVE_ENAYET_PIPE='',LITESOLVE_ENAYET_TETS='',LITESOLVE_ENAYET_MESH='')), patch.object(QMessageBox,'critical',side_effect=AssertionError):
            w=ModeWorkspace()
            self.addCleanup(w.close)
            w.open_mode('family/rans')
            w.rans_solver.setCurrentIndex(w.rans_solver.findData('mpi_simple'))
            w.open_mode('benchmark/'+vm.ID)
            pipe=w.stack.currentWidget()
            self.assertEqual(pipe.mode.currentData(),'perf13_simple')
            self.assertEqual(float(pipe.fields['tau_floor_s'].text()),1e-12)
            self.assertTrue(pipe.is_vmfl)
            w.open_mode('benchmark/enayet_vmfl030')
            bend=w.stack.currentWidget()
            self.assertEqual(bend.engine.currentData(),'perf10')
            self.assertEqual(bend.inlet.currentData(),'power')
            self.assertEqual(bend.model.currentIndex(),0)
