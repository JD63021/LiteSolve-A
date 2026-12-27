# SPDX-License-Identifier: GPL-3.0-or-later
import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'resident'))
from run_resident import translated,validate
from nodals_gui.unified_core import configure
class ResidentContract(unittest.TestCase):
 def case(self,mode='resident_simple',**kw):
    s=dict(physics='rans',scheme='steady',wall='bf3',backend='gpu',mode=mode);s.update(kw)
    b=dict(inlet=dict(type='velocity_inlet',speed_m_s=1.,k=.01,omega=2.),outlet=dict(type='pressure_outlet',pressure_Pa=0.),wall=dict(type='wall_function'))
    return configure({},s,b,'mesh','out')
 def test_segregated(self):
    c=self.case();d=translated(c);self.assertEqual(d['resident_linear'],'simple');self.assertEqual(d['perf5_mode'],2);self.assertEqual(d['momentum_sweeps'],2);self.assertEqual(d['pressure_rtol'],.1);self.assertEqual(d['amg_rebuild_every'],50);self.assertFalse(d['fixed_iterations'])
 def test_coupled(self):
    c=self.case('resident_coupled',fg_tol=1e-4);d=translated(c);self.assertEqual(d['resident_linear'],'fgmres');self.assertEqual(d['fgmres_rtol'],1e-4);self.assertEqual(d['inlet_tau'],.5);self.assertEqual(d['scalar_solver'],'fgs-fixed')
 def test_nonzero_traction(self):
    c=self.case();c['boundaries']['outlet']['pressure_Pa']=1.;self.assertRaises(ValueError,validate,c,False)
 def test_different_inlet_turbulence(self):
    c=self.case();c['boundaries']['inlet2']=dict(type='velocity_inlet',speed_m_s=2.,k=.03,omega=2.);self.assertRaises(ValueError,validate,c,False)
 def test_multiple_equal_inlet_turbulence(self):
    c=self.case();c['boundaries']['inlet2']=dict(type='velocity_inlet',speed_m_s=2.,k=.01,omega=2.);c['boundaries']['outlet2']=dict(type='pressure_outlet',pressure_Pa=0.);self.assertEqual(validate(c,False),(.01,.5))
 def test_reject_dcc_cpu_transient(self):
    for kw in (dict(wall='dcc'),dict(backend='cpu'),dict(scheme='bdf2'),dict(physics='laminar')):
        with self.subTest(kw=kw),self.assertRaises(ValueError):self.case(**kw)
 def test_assembled_unchanged(self):
    c=self.case('simple_full',wall='dcc',backend='cpu');self.assertNotIn('resident_engine',c);self.assertEqual(c['wall_normal'],'dcc')
if __name__=='__main__':unittest.main()
