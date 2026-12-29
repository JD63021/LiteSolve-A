# SPDX-License-Identifier: GPL-3.0-or-later
"""Geometry recipes, optional FreeCAD round trip and Stepwise handoff. No CFD."""
from collections import Counter
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest

from nodals_gui import cad_design as cad
from nodals_gui.cad_engine import discover, build
from nodals_gui.unified_core import write


class Recipes(unittest.TestCase):
    def test_ports(self):
        model=cad.validate(cad.manifold())
        caps=list(cad.caps(model))
        self.assertEqual([f['group'] for f in caps[:2]],['inlet_left','inlet_right'])
        self.assertEqual([round(f['center'][0]*1000,2) for f in caps],
                         [-220,220,-112.5,-67.5,-22.5,22.5,67.5,112.5])
        self.assertTrue(all(f['center'][2]==.1 for f in caps[2:]))
        self.assertAlmostEqual(caps[-1]['area'],.00015393804)

    def test_reassign_and_rebuild(self):
        model=cad.manifold()
        faces=[dict(f,id=str(i)) for i,f in enumerate(cad.caps(model))]
        meta=dict(faces=faces)
        model['overrides']=[cad.assignment(faces[2],'branch_A','outlet')]
        faces.reverse()
        for i,face in enumerate(faces):
            face['id']=str(i+40)
        self.assertEqual(cad.label_faces(meta,model),[])
        self.assertEqual(faces[-3]['label'],'branch_A')
        faces[-3]['center']=[1.,2.,3.]
        self.assertEqual(cad.label_faces(meta,model),['outlet_1','branch_A'])
        self.assertEqual(faces[-3]['suggested'],'wall')
        faces.append(dict(faces[-1],id='1234'))
        self.assertIn('inlet_left',cad.label_faces(meta,model))
        self.assertEqual(faces[-1]['suggested'],'wall')
        faces[-1].update(label='inlet_right')
        with self.assertRaises(ValueError):
            cad.validate_groups(meta)

    def test_reject_invalid_dimensions(self):
        for fields in [dict(direction=[0,0,0]),dict(diameter=-1),dict(length=float('nan')),
                       dict(count=2,pitch=[0,0,0]),dict(count=0),dict(name='inlet_left'),
                       dict(operation='Cut'),dict(name='my part'),dict(kind='Macro')]:
            with self.subTest(fields=fields),self.assertRaises(ValueError):
                model=cad.manifold()
                model['features'][0].update(fields)
                cad.validate(model)


@unittest.skipUnless(discover() and importlib.util.find_spec('gmsh'),'FreeCADCmd and Gmsh are optional')
class RoundTrip(unittest.TestCase):
    def test_manifold(self):
        import numpy as np
        with tempfile.TemporaryDirectory(prefix='CAD example ') as tmp:
            folder=Path(tmp)
            write(folder/'design.json',cad.manifold())
            meta=build(folder,discover())
            self.assertFalse(meta['unmatched'])
            self.assertEqual(Counter(cad.validate_groups(meta).values()),dict(inlet=2,outlet=6,wall=1))
            self.assertAlmostEqual(meta['volume_m3'],.00072727223,delta=1.e-7)
            for name in ['Fluid.FCStd','Fluid.step','preview.npz']:
                self.assertGreater((folder/name).stat().st_size,0)
            with np.load(folder/'preview.npz',allow_pickle=False) as mesh:
                for tag,key in meta['preview_ids'].items():
                    f=next(a for a in meta['faces'] if a['id']==key)
                    if f['suggested']=='wall':
                        continue
                    points=mesh['X'][np.unique(mesh['face_'+tag])]
                    index=cad.source_feature(cad.manifold(),points)
                    self.assertEqual(index,{'inlet_left':1,'inlet_right':2}.get(f['label'],3))
            with self.assertRaises(ValueError):
                build(folder,discover())


@unittest.skipUnless(importlib.util.find_spec('PySide6'),'Requires Qt')
class Stepwise(unittest.TestCase):
    def test_editor(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication
        from nodals_gui.cad_editor import DesignEditor
        from nodals_gui.windows_workspace import WindowsWorkspace
        app=QApplication.instance() or QApplication([])
        win=WindowsWorkspace()
        self.addCleanup(win.close)
        win.open_mode('guided')
        editor=DesignEditor(win.workspaces['guided'])
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            data=editor.recipe
            meta=dict(faces=[dict(f,id=str(i)) for i,f in enumerate(cad.caps(data))],
                      preview_ids={str(i+1):str(i) for i in range(8)},volume_m3=.000727)
            meta['unmatched']=cad.label_faces(meta,data)
            write(folder/'geometry.json',meta)
            editor.folder=editor.job=folder
            editor.set_busy(True)
            editor.proc.start(sys.executable,['-c','pass'])
            self.assertTrue(editor.proc.waitForFinished(15000))
            app.processEvents()
            self.assertIsNone(editor.job)
            self.assertTrue(editor.use_btn.isEnabled())
            editor.pick(5)
            self.assertEqual(editor.selected()[0]['label'],'outlet_3')
            editor.group.setText('branch_A')
            editor.assign()
            self.assertEqual(data['overrides'][0]['group'],'branch_A')
            editor.tabs.setCurrentIndex(0)
            editor.sizes['diameter'].setValue(55.)
            self.assertIsNone(editor.meta)
            self.assertFalse(editor.use_btn.isEnabled())
            editor.dirty=False
            editor.reject()
