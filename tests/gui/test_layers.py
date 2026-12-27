# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
import numpy as np
from nodals_gui.unified_layer_audit import measure_columns
from nodals_gui.unified_mesh import plugin_layers

class LayerAudit(unittest.TestCase):
    def prism_fixture(self,z):
        X=np.array([[x,y,h] for h in z for x,y in [(0.,0.),(1.,0.),(0.,1.)]])
        conn=np.array([np.arange(3*i,3*i+6) for i in range(len(z)-1)])
        return X,{6:conn},{'1':[np.array([0,1,2])]}, {'1':dict(first=.01,layers=3,ratio=1.2)}
    def test_graded_prism(self):
        X,blocks,patches,req=self.prism_fixture([0,.01,.022,.0364]);r=measure_columns(X,blocks,patches,req)['1']
        self.assertEqual(r['actual_layer_count_min_median_max'],[3.,3.,3.]);np.testing.assert_allclose(r['actual_first_height_m_min_median_max'],.01);np.testing.assert_allclose(r['actual_total_thickness_m_min_median_max'],.0364);self.assertFalse(r['warnings'])
    def test_compression_and_count(self):
        X,blocks,patches,req=self.prism_fixture([0,.008,.016]);r=measure_columns(X,blocks,patches,req)['1'];self.assertEqual(r['actual_layer_count_min_median_max'],[2.,2.,2.]);self.assertEqual(len(r['warnings']),3)
    def test_hex(self):
        X=np.array([[x,y,z] for z in [0,.01,.022,.0364] for x,y in [(0.,0.),(1.,0.),(1.,1.),(0.,1.)]])
        r=measure_columns(X,{5:np.array([np.arange(4*i,4*i+8) for i in range(3)])},{'1':[[0,1,2,3]]},{'1':dict(first=.01,layers=3,ratio=1.2)})['1'];self.assertEqual(r['actual_layer_count_min_median_max'],[3.,3.,3.]);np.testing.assert_allclose(r['actual_total_thickness_m_min_median_max'],.0364)
    def test_rotation(self):
        X,blocks,patches,req=self.prism_fixture([0,.01,.022,.0364]);q,_=np.linalg.qr(np.random.default_rng(3).normal(size=(3,3)));r=measure_columns(X@q.T+[5,3,-2],blocks,patches,req)['1'];np.testing.assert_allclose(r['actual_first_height_m_min_median_max'],.01);self.assertFalse(r['warnings'])
    def test_untraced(self):
        X,blocks,patches,req=self.prism_fixture([0,.01]);r=measure_columns(X,{},patches,req)['1'];self.assertEqual(r['traced_polygons'],0);self.assertIsNone(r['actual_first_height_m_min_median_max']);self.assertTrue(r['warnings'])
    def test_plugin_failure_context(self):
        class Plugin:
            def setNumbers(self,*a):pass
            def setNumber(self,*a):pass
            def run(self,*a):raise RuntimeError('mock insertion error')
        class G:__version__='5.0.0';plugin=Plugin()
        with self.assertRaisesRegex(RuntimeError,'faces \\[1\\].*mock insertion error'):plugin_layers(G,dict(volume=1,faces=[dict(id='1')]),{'1':dict(enabled=True,first=.01,layers=3,ratio=1.2)})
