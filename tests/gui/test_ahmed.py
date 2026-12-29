# SPDX-License-Identifier: GPL-3.0-or-later
import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
from nodals_gui import unified_ahmed as ah
from nodals_gui.ahmed_mesh import KINDS,BODY,SLIP
from nodals_gui.unified_core import configure,group_faces,read
from nodals_gui.unified_surface import group_arrays
from run_resident import validate,translated


class Ahmed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ah.ARCHIVE,allow_pickle=False) as inp:
            cls.m={k:inp[k] for k in inp.files}
        m=cls.m
        m['inlet_faces']=m['inlet_patch_inlet']
        m['outlet_faces']=m['outlet_patch_outlet']
        m['wall_faces']=np.concatenate([m['patch_'+k] for k in BODY+SLIP+('ground',)])
        m['traction_faces']=np.concatenate([m['patch_'+k] for k in BODY+('ground',)])
        m['turbulence_wall_faces']=m['traction_faces']
        m['inlet_velocity']=np.zeros_like(m['X'])
        m['inlet_velocity'][np.unique(m['inlet_faces']),0]=ah.SPEED
        cls.seed=m['initial_velocity'].copy()

    def setUp(self):
        cond={k:dict(type=t,speed=40,k=.24,omega=44.366428124995835,pressure=0) for k,t in KINDS.items()}
        names={k:k for k in KINDS}
        _,bc=group_faces({k:np.zeros((1,3),int) for k in names},names,cond,'rans')
        settings=dict(physics='rans',scheme='steady',wall='bf3',backend='gpu',mode='resident_simple',density=1.225,nu=ah.NU)
        self.cfg=configure({},settings,bc,'model.npz','runs/solution')
        ah.attach_case(self.cfg,self.m,ah.spec(True))

    def test_archived_mesh_and_solver(self):
        self.assertEqual(self.m['E'].shape,(613056,4))
        self.assertEqual(self.m['X'].shape,(121544,3))
        np.testing.assert_allclose(self.m['initial_velocity'],self.seed,rtol=0,atol=1e-13)
        self.assertEqual(translated(self.cfg)['resident_linear'],'simple')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'m.npz'
            self.cfg['mesh']=str(path)
            np.savez(path,**self.m)
            validate(self.cfg)
            np.savez(path,**dict(self.m,traction_faces=self.m['wall_faces']))
            with self.assertRaisesRegex(ValueError,'physical wall coverage'):validate(self.cfg)

    def test_tunnel_patch_and_reference_guards(self):
        faces=group_arrays(self.m,self.cfg)
        faces['ground'],faces['ground_upstream_slip']=faces['ground_upstream_slip'],faces['ground']
        with self.assertRaisesRegex(ValueError,'ground slip'):ah.check_geometry(self.m['X'],faces)
        with self.assertRaises(ValueError):ah.validate(self.cfg,dict(ah.spec(),frontal_area_m2=1))
        self.cfg['boundaries']['body_base']['type']='slip'
        with self.assertRaises(ValueError):ah.validate(self.cfg,ah.spec())
        with self.assertRaises(ValueError):validate(self.cfg,False)

    def test_closed_body_linear_pressure(self):
        X=self.m['X']
        E=self.m['E']
        # Constant pressure offsets cancel. For p/rho = C - g.x, the body
        # force divided by density is g times the displaced volume.
        u=np.zeros_like(X)
        cp=dict(X=X,E=E,p=700.-200*X[:,0]-260*X[:,2],u=u,nut=np.zeros(len(X)),it=50)
        d,=ah.compute(self.m,cp,self.cfg,{})
        self.assertFalse(d['converged'])
        self.assertEqual({r['patch'] for r in d['patches']},set(BODY))
        for r,g,target in zip(d['comparisons'],[200,260],[.299,.345]):
            self.assertAlmostEqual(r['experiment'],target)
            self.assertAlmostEqual(r['cfd'],g*.11076763002292586/(800*ah.AREA),delta=1.e-4)
            self.assertAlmostEqual(r['error_pct'],100*(r['cfd']/target-1))
            self.assertAlmostEqual(r['cfd'],r['pressure'])
            self.assertEqual(r['shear'],0.)
        with tempfile.TemporaryDirectory() as tmp:
            ah.write_report(Path(tmp),d)
            self.assertEqual(read(Path(tmp)/'summary.json')['checkpoint_step'],50)
            with (Path(tmp)/'drag_lift.csv').open() as f:
                self.assertEqual([r['coefficient'] for r in csv.DictReader(f)],['CD','CL'])

    def test_early_rejection_of_mixed_checkpoints(self):
        with self.assertRaisesRegex(ValueError,'differ'):
            ah.compute(self.m,dict(X=self.m['X']+1.,E=self.m['E'],u=self.seed,p=np.zeros(len(self.seed))),self.cfg,{})


if __name__=='__main__':unittest.main()
