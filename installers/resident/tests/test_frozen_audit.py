# SPDX-License-Identifier: GPL-3.0-or-later
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'resident'))
from resident_audit import k_load_scale,k_rhs_error,shear_probe
from patch_frozen_audit import transform
class FrozenAudit(unittest.TestCase):
 def test_units_and_scale(self):
    X=np.eye(4,3,k=-1); E=np.array([[0,1,2,3]]);k=np.ones(4)*.01;t=np.ones(4)*.1
    self.assertAlmostEqual(k_load_scale(X,E,k,t),2*(1/24)*.9*.01/.1)
 def test_zero_reference_roundoff(self):
    e,d=k_rhs_error(np.zeros(4),np.ones(4)*1e-17,1e-3,2e-4);self.assertTrue(d['passed']);self.assertTrue(d['near_zero'])
 def test_zero_reference_real_error(self):
    e,d=k_rhs_error(np.zeros(4),np.ones(4)*1e-8,1e-3,2e-4);self.assertFalse(d['passed'])
 def test_nonzero_relative_unchanged(self):
    x=np.array([1e-4,2e-4]);e,d=k_rhs_error(x,1.0003*x,1e-3,2e-4);self.assertAlmostEqual(e,.0003);self.assertFalse(d['passed']);self.assertFalse(d['near_zero'])
 def test_shear_probe_separate(self):
    X=np.eye(4,3,k=-1);u=np.ones(12);k=np.ones(4);t=np.ones(4);orig=u.copy();z=shear_probe(X,u,k,t);self.assertTrue(np.array_equal(u,orig));self.assertGreater(np.linalg.norm(z-u),0)
 def test_nonfinite_rejected(self):
    with self.assertRaises(ValueError):k_rhs_error(np.zeros(4),np.ones(4)*np.nan,1.,2e-4)
 def test_patch_refuses_unknown(self):
    with self.assertRaises(RuntimeError):transform('unexpected file')
if __name__=='__main__':unittest.main()
