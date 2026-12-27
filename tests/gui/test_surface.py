# SPDX-License-Identifier: GPL-3.0-or-later
import tempfile, unittest, json
from pathlib import Path
import numpy as np
from nodals_gui.unified_core import LOCAL,write,save_raw
from nodals_gui.unified_surface import (integrate,combine,face_snapshot,group_arrays,validate_original,original_arrays,report,topology,volume_rule,face_rule,PREFIX)
from nodals_gui.unified_mesh import plugin_layers

class Surface(unittest.TestCase):
    def setUp(self):
        self.X=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        self.E=np.array([[0,1,2,3]],np.int32);self.faces={f'face{i}':self.E[:,ix] for i,ix in enumerate(LOCAL)};self.assign={k:k for k in self.faces}
        self.cfg=dict(flow_model='laminar',time_scheme='steady',nu=.2,density=2.3,graddiv=1.,supg=1.,boundaries={k:{'type':'no_slip'} for k in self.faces});self.m=dict(X=self.X,E=self.E,**{'patch_'+k:v for k,v in self.faces.items()});self.cp=dict(X=self.X,E=self.E,u=np.zeros_like(self.X),p=np.full(4,3.7),nut=np.zeros(4),it=1)
    def calculate(self,cp=None,cfg=None):return integrate(self.m,self.cp if cp is None else cp,self.cfg if cfg is None else cfg,self.faces,self.assign)[0]
    def assert_vec(self,a,b,tol=2e-11):np.testing.assert_allclose(a,b,atol=tol,rtol=tol)
    def test_quadrature(self):
        self.assertAlmostEqual(sum(w for N,w in face_rule()),1.);self.assertAlmostEqual(sum(w for N,w in volume_rule()),1.);self.assertAlmostEqual(sum(w*27*np.prod(N) for N,w in face_rule()),.45)
    def test_constant_pressure(self):
        rows=self.calculate();F,owner,opp,n,a,labels=topology(self.X,self.E,self.faces)
        for r,(_,ii) in zip(rows,labels):
            exact=self.cfg['density']*3.7*np.sum(a[ii,None]*n[ii],0);self.assertAlmostEqual(r['pressure_mean_Pa'],self.cfg['density']*3.7);self.assert_vec(r['direct_force_N'],exact);self.assert_vec(r['reaction_force_N'],exact)
        self.assert_vec(combine(rows,'direct_force_N')['force_N'],[0,0,0]);self.assert_vec(combine(rows,'reaction_force_N')['force_N'],[0,0,0]);self.assertAlmostEqual(combine(rows,'direct_force_N')['pressure_mean_Pa'],8.51)
    def test_affine_shear(self):
        cp=dict(self.cp,u=np.column_stack([.7*self.X[:,1],np.zeros(4),np.zeros(4)]));rows=self.calculate(cp);S=np.array([[0,.7,0],[.7,0,0],[0,0,0]])
        F,owner,opp,n,a,labels=topology(self.X,self.E,self.faces)
        for r,(_,ii) in zip(rows,labels):
            exact=self.cfg['density']*np.sum(a[ii,None]*(3.7*n[ii]-self.cfg['nu']*(n[ii]@S)),0);self.assert_vec(r['direct_force_N'],exact);self.assert_vec(r['reaction_force_N'],exact)
    def test_bdf1_bdf2_acceleration(self):
        p=1.7+1.2*self.X[:,0];v=np.broadcast_to([.5,0.,0.],self.X.shape).copy();dt=.2
        for order in (1,2):
            cfg=dict(self.cfg,time_scheme='bdf2' if order==2 else 'bdf1');old=v+np.array([1.2*dt,0,0]);older=old+np.array([1.2*dt,0,0]);cp=dict(self.cp,u=v,p=p,dt=dt,u_previous=old,u_older=older,bdf_order=order)
            for r in self.calculate(cp,cfg):self.assert_vec(r['reaction_force_N'],r['direct_force_N'])
    def test_rotation_bf3_and_dcc(self):
        rng=np.random.default_rng(5);Q,_=np.linalg.qr(rng.normal(size=(3,3)));Q[:,0]*=np.linalg.det(Q);P=rng.normal(size=4)+1.2;U=rng.normal(size=(4,3))*.15
        for mode in ('bf3','dcc'):
            cfg=dict(self.cfg,flow_model='rans',wall_sampling='centroid',wall_normal=mode,bf3=True,boundaries={k:{'type':'wall_function'} if k in ('face1','face2') else {'type':'pressure_outlet'} for k in self.faces});cp=dict(self.cp,u=U,p=P,nut=np.array([.001,.002,.003,.001]),u_physical_cells=(U[self.E]*.7));a=self.calculate(cp,cfg);X=self.X@Q.T+[1.,3.,2.];m=dict(self.m,X=X);b,_=integrate(m,dict(cp,X=X,u=U@Q.T,u_physical_cells=cp['u_physical_cells']@Q.T),cfg,self.faces,self.assign)
            for ar,br in zip(a,b):
                for key in ('direct_force_N','reaction_force_N','resolved_force_N','model_shear_N'):
                    self.assert_vec(np.asarray(ar[key])@Q.T,br[key],1e-10)
                self.assertAlmostEqual(ar['pressure_mean_Pa'],br['pressure_mean_Pa'])
    def test_dcc_uses_corrected_field(self):
        cfg=dict(self.cfg,flow_model='rans',wall_sampling='centroid',wall_normal='dcc',boundaries={k:{'type':'wall_function'} for k in self.faces});cp=dict(self.cp,u=np.ones((4,3))*10,u_physical_cells=np.zeros((1,4,3)))
        for r in self.calculate(cp,cfg):self.assert_vec(r['model_shear_N'],np.zeros(3));self.assert_vec(r['direct_force_N'],r['reaction_force_N'])
    def test_snapshot_grouped_and_report(self):
        assign=dict(self.assign,face0='walls',face1='walls');cfg=dict(self.cfg,boundaries={k:{'type':'no_slip'} for k in ('walls','face2','face3')});m=dict(X=self.X,E=self.E,patch_walls=np.concatenate([self.faces['face0'],self.faces['face1']]),patch_face2=self.faces['face2'],patch_face3=self.faces['face3']);m.update(face_snapshot(self.X,self.E,self.faces,assign,m))
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'run';run.mkdir();mp=Path(tmp)/'mesh.npz';np.savez(mp,**m);write(run/'case.json',dict(cfg,mesh=str(mp)));write(run/'result.json',{'converged':True});np.savez(run/'checkpoint.npz',**self.cp);d=report(run);self.assertEqual(len(d['faces']),4);self.assertEqual(len(d['groups']),3);self.assertTrue((run/'surface_integrals.csv').is_file());self.assertTrue(d['converged']);self.assert_vec(d['groups'][0]['direct_force_N'],np.sum([r['direct_force_N'] for r in d['faces'] if r['group']=='walls'],0))
    def test_old_run_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);save_raw(p/'raw.npz',self.X,self.E,self.faces);write(p/'prepare.json',{'assignments':self.assign});f,a,note=original_arrays(self.m,self.cfg,p/'mesh.npz');self.assertEqual(a,self.assign);self.assertEqual(set(f),set(self.faces));write(p/'prepare.json',{'assignments':dict(self.assign,face0='face1')});f,a,note=original_arrays(self.m,self.cfg,p/'mesh.npz');self.assertIn('unavailable',note)
    def test_mismatched_checkpoint_refused(self):
        with self.assertRaises(ValueError):self.calculate(dict(self.cp,X=self.X+.01))
    def test_plugin_count(self):
        class Plugin:
            def __init__(self):self.calls=[]
            def setNumbers(self,*a):self.calls.append(a)
            def setNumber(self,*a):self.calls.append(a)
            def run(self,*a):self.calls.append(a)
        class G:__version__='5.0.0';plugin=Plugin()
        specs={'1':dict(enabled=True,first=.01,layers=4,ratio=1.2),'2':dict(enabled=True,first=.02,layers=2,ratio=1.1)};plugin_layers(G,dict(volume=3,faces=[dict(id='1'),dict(id='2')]),specs)
        self.assertEqual(G.plugin.calls.count(('BoundaryLayer','NumExactLayers',1)),2);self.assertEqual(G.plugin.calls.count(('BoundaryLayer',)),2)
        thickness=[c[-1] for c in G.plugin.calls if c[:2]==('BoundaryLayer','Thickness')];np.testing.assert_allclose(thickness,[.01*sum(1.2**j for j in range(4)),.02*(1+1.1)])
if __name__=='__main__':unittest.main()
