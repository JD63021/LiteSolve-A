# SPDX-License-Identifier: GPL-3.0-or-later
import json, tempfile, unittest
from pathlib import Path
import numpy as np
from nodals_gui.unified_core import *
from nodals_gui.unified_split import split,det
from nodals_gui.unified_mesh import layer_groups,mesh_sizes,plugin_layers,from_import


def box():
    # Two adjacent hexes, converted with a common ordering.
    X=np.array([[i,j,k] for i in range(3) for j in range(2) for k in range(2)],float)
    def ix(i,j,k):return 4*i+2*j+k
    H=np.array([[ix(i,0,0),ix(i+1,0,0),ix(i+1,1,0),ix(i,1,0),ix(i,0,1),ix(i+1,0,1),ix(i+1,1,1),ix(i,1,1)] for i in range(2)])
    E=split(5,H);F,c=np.unique(np.sort(E[:,LOCAL].reshape(-1,3),axis=1),axis=0,return_counts=True);F=F[c==1];inlet=(X[F,0]==0).all(1);outlet=(X[F,0]==2).all(1);walls=F[~(inlet|outlet)];wall1=(X[walls,2]==0).all(1)
    return X,E,{'inlet':F[inlet],'outlet':F[outlet],'wall_1':walls[wall1],'wall_2':walls[~wall1]}

class Contract(unittest.TestCase):
    def setUp(self):
        self.X,self.E,self.faces=box();self.assign={k:k for k in self.faces};self.conditions={'inlet':dict(type='inlet',speed=.2,k=.01,omega=2),'outlet':dict(type='outlet',pressure=-.1),'wall_1':dict(type='wall'),'wall_2':dict(type='wall')}
    def cfg(self,**kw):
        _,b=group_faces(self.faces,self.assign,self.conditions,kw.get('physics','laminar'));return configure({'supg':1.,'pspg':1.,'graddiv':1.,'reference':{'kind':'old'}},kw,b,'mesh','run')
    def test_conforming_split(self):
        self.assertEqual(len(self.E),12);self.assertTrue(np.all(det(self.X[self.E])>0));E,faces,r=audit_mesh(self.X,self.E,self.faces);self.assertEqual(r['volume_m3'],2.);self.assertGreater(r['min_quality'],0.)
    def test_prisms(self):
        X=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,0,1],[0,1,1]],float);E=split(6,np.arange(6)[None,:]);self.assertEqual(len(E),3);self.assertAlmostEqual(det(X[E]).sum()/6,.5)
    def test_pyramid(self):
        X=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[.5,.5,1]],float);E=split(7,np.arange(5)[None,:]);self.assertEqual(len(E),2);self.assertAlmostEqual(det(X[E]).sum()/6,1/3)
    def test_grouping(self):
        a=dict(self.assign,wall_1='wall',wall_2='wall');c={k:v for k,v in self.conditions.items() if not k.startswith('wall')};c['wall']={'type':'wall'};g,b=group_faces(self.faces,a,c,'rans');self.assertEqual(len(g['wall']),len(self.faces['wall_1'])+len(self.faces['wall_2']));self.assertEqual(b['wall']['type'],'wall_function');self.assertEqual(b['inlet']['omega'],2);self.assertEqual(b['outlet']['pressure_Pa'],-.1);self.assertEqual(b['inlet']['normalize_flux'],True)
    def test_no_missing_or_overlap(self):
        f=dict(self.faces);del f['wall_2'];self.assertRaises(ValueError,audit_mesh,self.X,self.E,f)
        f=dict(self.faces,extra=self.faces['wall_1']);self.assertRaises(ValueError,audit_mesh,self.X,self.E,f)
        self.assertRaises(ValueError,group_faces,self.faces,dict(self.assign,wall_1='bad name'),self.conditions,'laminar')
    def test_duplicate_and_disconnected(self):
        self.assertRaises(ValueError,audit_mesh,self.X,np.vstack([self.E,self.E[0]]),self.faces)
        self.assertRaises(ValueError,audit_mesh,np.vstack([self.X,self.X+10]),np.vstack([self.E,self.E+len(self.X)]),self.faces)
    def test_npz_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);save_raw(p/'test.npz',self.X,self.E,self.faces);X,E,f=load_npz(p/'test.npz');self.assertEqual(set(f),set(self.faces));self.assertTrue(np.array_equal(E,self.E));from_import(None,dict(path=str(p/'test.npz'),source='import',scale=.001,cap=100),p);r=read(p/'mesh_report.json');self.assertAlmostEqual(r['volume_m3'],2e-9);self.assertTrue((p/'preview.npz').exists())
    def test_steady_choices(self):
        for mode in ('segregated','simple_lower','simple_full','pcd_lower','pcd_full','hybrid'):
            c=self.cfg(mode=mode);solver,schur,factor,clean=MODES[mode];self.assertEqual((c['flow_solver'],c['schur'],c['factorization'],c['pcd_cleanup']),(solver,schur,factor,clean));self.assertEqual(c['wall_sampling'],'none');self.assertNotIn('reference',c);self.assertEqual(c['unified_amg'],'nodals')
    def test_rans(self):
        for w in ('dcc','bf3'):
            c=self.cfg(physics='rans',mode='hybrid',wall=w);self.assertEqual(c['wall_normal'],w);self.assertEqual(c['wall_sampling'],'centroid');self.assertEqual(c['inlet_tau'],.5);self.assertTrue(c['bf3']);self.assertEqual(c['pcd_aux_solver'],'vcycle')
    def test_checkpoint_interval(self):
        self.assertEqual(self.cfg(physics='rans')['checkpoint_every'],50)
        cfg=self.cfg(physics='rans',checkpoint_every='37',vtu='100')
        self.assertEqual((cfg['checkpoint_every'],cfg['vtu_every']),(37,100))
        for invalid in [0,-4,1.5,'invalid']:
            with self.assertRaises(ValueError):self.cfg(physics='rans',checkpoint_every=invalid)

    def test_fast(self):
        c=self.cfg(mode='fast',scheme='bdf2',dt=.05,end=.5);self.assertEqual(c['n_steps'],10);self.assertEqual(c['transient_backend'],'fast_mono');self.assertEqual(c['picard_rtol'],1e-4);self.assertEqual(c['fast_smoother'],'point');self.assertFalse(c['bf3'])
    def test_reject_invalid(self):
        for kw in (dict(physics='rans',scheme='bdf2'),dict(mode='fast'),dict(mode='segregated',scheme='bdf2'),dict(mode='pcd_full',scheme='bdf2'),dict(scheme='bdf2',dt=.3,end=1),dict(nu=-1),dict(fg_tol=1.1),dict(threads=3.2)):
            with self.subTest(kw=kw),self.assertRaises(ValueError):self.cfg(**kw)
    def test_layer_specs(self):
        meta=dict(faces=[dict(id='1'),dict(id='2'),dict(id='3')]);s=dict(enabled=True,first=.01,layers=3,ratio=1.2);g=layer_groups({'1':s,'2':s,'3':dict(s,first=.02)},meta);self.assertEqual(len(g),2);self.assertEqual(list(g.values())[0],[1,2]);self.assertAlmostEqual(list(g)[0][-1],.0364);self.assertRaises(ValueError,layer_groups,{'8':s},meta)
    def test_plugin_options_mock(self):
        class Plugin:
            def __init__(self):self.calls=[]
            def setNumbers(self,*a):self.calls.append(a)
            def setNumber(self,*a):self.calls.append(a)
            def run(self,*a):self.calls.append(a)
        class G:__version__='5.0.0';plugin=Plugin()
        spec=dict(enabled=True,first=.01,layers=2,ratio=1.2);plugin_layers(G,dict(volume=4,faces=[dict(id='1'),dict(id='2')]),{'1':spec,'2':spec});self.assertIn(('BoundaryLayer','Surfaces',[1,2]),G.plugin.calls);self.assertIn(('BoundaryLayer','Volumes',[4]),G.plugin.calls);self.assertIn(('BoundaryLayer',),G.plugin.calls)
        G.__version__='4.15';self.assertRaises(RuntimeError,plugin_layers,G,dict(volume=4,faces=[dict(id='1')]),{'1':spec})
if __name__=='__main__':unittest.main()
