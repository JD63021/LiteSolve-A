# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from nodals_gui.unified_benchmark import guidance, layer_input_advice

class HeightAdviceTests(unittest.TestCase):
    def test_user_pipe(self):
        D=.5;nu=1.460735e-5;g=guidance(D,nu,1e5*nu/D)
        main,detail=layer_input_advice(g)
        self.assertIn('First normal thickness [m]',main)
        self.assertIn('0.0126527 m',main)
        self.assertIn('0.126527 m',main)
        self.assertIn('Suggested starting value to enter: 0.0421757 m',main)
        self.assertIn('0.0632635 m',main)
        self.assertIn('0.00316318 m',detail)
        self.assertIn('Do not enter the centroid distance',detail)
        self.assertNotIn('0.00316318',main)
    def test_rescaled_pipe(self):
        D=.25;nu=1.460735e-5;g=guidance(D,nu,1e5*nu/D)
        main,_=layer_input_advice(g)
        self.assertIn('0.0210878 m (target y+',main)
    def test_lower_re_geometry_limit(self):
        g=guidance(1.,1e-5,.04001)
        # Synthetic tighter geometric limit tests the impossible-height branch.
        g['radius_m']=.2
        main,detail=layer_input_advice(g)
        self.assertIn('No feasible first-layer height',main)
        self.assertIn('WARNING',detail)
    def test_only_lower_target_feasible(self):
        main,detail=layer_input_advice(guidance(1.,1e-5,.10))
        self.assertIn('target y+ ≈ 30',main)
        self.assertIn('WARNING',detail)
    def test_no_automatic_changes(self):
        g=guidance(.5,1e-5,2.)
        old=repr(g);main,detail=layer_input_advice(g)
        self.assertEqual(repr(g),old)
        self.assertIn('No settings are changed automatically.',detail)

if __name__=='__main__':unittest.main()
