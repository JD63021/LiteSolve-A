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
            fl=np.interp(x,*reference('commercial'))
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
        from nodals_gui import pipe_500d as vm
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
            self.assertTrue(pipe.is_pipe_500d)
            w.open_mode('benchmark/enayet_bend_90')
            bend=w.stack.currentWidget()
            self.assertEqual(bend.engine.currentData(),'perf10')
            self.assertEqual(bend.inlet.currentData(),'power')
            self.assertEqual(bend.model.currentIndex(),0)
            bend.method.setCurrentIndex(3)
            self.assertEqual(bend.geom()['downstream_pct'],25)
            bend.extent.setCurrentIndex(2)
            self.assertEqual(bend.geom()['downstream_pct'],50)
            bend.engine.setCurrentIndex(bend.engine.findData('bf3p0'))
            self.assertFalse(bend.inlet.isEnabled())
            self.assertEqual(bend.samples['omega'].currentData(),'centroid')
            bend.method.setCurrentIndex(1)
            self.assertEqual(bend.geom()['method'],'gmsh')

class EnayetExtensions(unittest.TestCase):
    def test_hybrid_physical_extent(self):
        from nodals_gui.enayet_ogrid import DEFAULTS as grid, outlet_grid
        from nodals_gui.enayet_hybrid import DEFAULTS as hy, extension, sizes
        for count in (4, 29, 60, 120):
            stations, _ = outlet_grid(36, count, True)
            self.assertTrue(np.all(np.diff(stations)>0))
            self.assertEqual(stations[-1],15.)
            counts=[]
            for pct in (0,25,50):
                cfg=dict(grid,**hy,o_down=count,downstream_pct=pct,cap=1000000,height=.05)
                slabs,length=extension(cfg)
                self.assertEqual(np.r_[0.,stations][slabs],15*pct/100)
                self.assertEqual(length,15*pct/100)
                counts.append(sizes(cfg))
            self.assertTrue(counts[0]>counts[1]>counts[2])
        with self.assertRaises(ValueError):
            sizes(dict(cfg,downstream_pct=75))

    def test_bf3_ogrid_preflight(self):
        from nodals_gui import enayet_bf3 as bf, enayet_ogrid as grid
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            build(d,dict(grid.DEFAULTS,method='ogrid',height=.05,core=4,o_up=4,o_down=8,o_bend=12,cap=100000))
            self.assertTrue((d/'parent_hex.vtu').is_file())
            s=dict(RUN,engine='bf3p0',momentum='centroid',omega='point',
                   omega_mm=15,fg_rtol=.01,fg_restart=12,fg_max=50)
            with patch.object(bf,'BIN',d/'absent'),patch.object(bf,'decode_tool',side_effect=AssertionError):
                bf.run(d,s,True)
                with self.assertRaisesRegex(RuntimeError,'No build attempted'):
                    bf.run(d,s,False)
            out=next(d.glob('check_bf3p0_*'))
            case=read(out/'case.json')
            self.assertEqual(case['sampling'],'U centroid / ω 15 mm ray')
            X,E,dof,nv=bf.topology(out/case['topology'])
            self.assertEqual(len(E),6*read(d/'mesh.json')['parent_hexes'])
            self.assertEqual(dof.shape,(len(E),8))
            self.assertGreater(nv,len(X))

    def test_bf3_face_bubbles_at_75(self):
        # The structured 75° line follows mesh edges, where face bubbles
        # vanish. Instead put a tetrahedron centroid on that line so all
        # four shape functions are exactly 27/64.
        t=np.deg2rad(75.)
        center=2.8*np.array([np.sin(t),1-np.cos(t),0.])
        X=center+.04*np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])
        dof=np.arange(8)[None,:]
        u=np.zeros((8,3));u[:4,0]=1
        u[4:,0]=[.1,.2,.3,.4]
        speed,_=sample(X,dof[:,:4],None,u,np.array([.5]),dof)
        np.testing.assert_allclose(speed,[1+27/64])
