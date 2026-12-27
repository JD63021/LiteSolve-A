# SPDX-License-Identifier: GPL-3.0-or-later
import json,math,tempfile,unittest,sys
from pathlib import Path
import numpy as np
from nodals_gui.unified_benchmark import spec,guidance,smooth_darcy,inlet_defaults,Sections,attach_case,compute,report
from nodals_gui.unified_core import audit_mesh
from patch_benchmark_residual import patch,ANCHOR,OLD,NEW

def cylinder(D=1.,sides=32,zs=(0,1,8,10,18,20,28,30,38,40,48,50)):
    # Straight polygonal cylinder. Each radial triangle forms a prism, split
    # with global vertex ordering (same diagonal on all shared quadrilaterals).
    angles=np.linspace(0,2*np.pi,sides,endpoint=False);ring=D/2*np.c_[np.cos(angles),np.sin(angles)];xy=np.r_[[[0.,0.]],ring];n=len(xy);X=np.c_[np.tile(xy,(len(zs),1)),np.repeat(np.asarray(zs)*D,n)];tri=np.sort(np.array([[0,i+1,(i+1)%sides+1] for i in range(sides)]),axis=1);E=[]
    for j in range(len(zs)-1):
        a,b,c=(tri+j*n).T;A,B,C=a+n,b+n,c+n;E.extend([np.c_[a,b,c,C],np.c_[a,b,B,C],np.c_[a,A,B,C]])
    E=np.concatenate(E).astype(np.int32);neg=np.linalg.det(X[E[:,1:]]-X[E[:,:1]])<0;E[neg,1:3]=E[neg,1:3][:,::-1]
    F,c=np.unique(np.sort(E[:,[[1,2,3],[0,2,3],[0,1,3],[0,1,2]]].reshape(-1,3),axis=1),axis=0,return_counts=True);F=F[c==1];z=X[F,2];a=np.all(z==0,axis=1);b=np.all(z==50*D,axis=1);U=np.zeros_like(X);U[:,2]=2.;mesh=dict(X=X,E=E,inlet_faces=F[a],outlet_faces=F[b],wall_faces=F[~(a|b)],inlet_velocity=U.copy(),initial_velocity=U.copy())
    audit_mesh(X,E,dict(inlet=F[a],outlet=F[b],wall=F[~(a|b)]))
    return mesh,U

def fixture(D=1.,sides=32,zs=(0,1,8,10,18,20,28,30,38,40,48,50)):
    mesh,U=cylinder(D,sides,zs);rho=3.;nu=2*D/1e5;f=smooth_darcy(1e5);grad=f*.5*rho*4/D;X=mesh['X'];p=(1e3-grad*X[:,2]+.9*X[:,0]-.6*X[:,1])/rho
    cfg=dict(flow_model='rans',time_scheme='steady',wall_sampling='centroid',density=rho,nu=nu,boundaries=dict(inlet=dict(type='velocity_inlet',speed_m_s=2.,k=.015,omega=10.),outlet=dict(type='pressure_outlet',pressure_Pa=0.),wall=dict(type='wall_function')))
    attach_case(cfg,mesh,spec(D));cp=dict(X=X.copy(),E=mesh['E'].copy(),u=U,p=p,it=np.array(10));return mesh,cp,cfg

class BenchmarkTests(unittest.TestCase):
 def test_geometry(self):self.assertEqual(spec(.25)['length_m'],12.5);self.assertEqual(spec(.25)['windows_D'][-1],[40.,48.])
 def test_colebrook(self):
    for Re in (4000,1e4,1e5,1e6,1e8):
        f=smooth_darcy(Re);self.assertAlmostEqual(1/math.sqrt(f),2*math.log10(Re*math.sqrt(f)/2.51),places=12)
    self.assertRaises(ValueError,smooth_darcy,1000)
 def test_yplus(self):
    g=guidance(.0889,1.460735e-5,1e5*1.460735e-5/.0889);self.assertAlmostEqual(g['Re'],1e5);np.testing.assert_allclose(np.asarray(g['centroid_y_m'])*g['u_tau_m_s']/g['nu'],[30,300]);np.testing.assert_allclose(g['ideal_tet_height_m'],4*np.array(g['centroid_y_m']))
 def test_inlet(self):
    v=inlet_defaults(.1,1e-6,1e5);self.assertAlmostEqual(v['speed_m_s'],1.);self.assertAlmostEqual(v['k'],.00375);self.assertGreater(v['omega'],0)
 def test_exact_aligned_planes(self):
    m,cp,c=fixture();d=compute(m,cp,c,{'converged':True,'yp':150.})
    self.assertEqual(len(d['sections']),5);self.assertTrue(d['converged']);self.assertAlmostEqual(d['Re'],1e5);self.assertEqual(d['reported_centroid_yplus'],150.)
    for r in d['sections']:self.assertAlmostEqual(r['error_pct'],0,places=9)
    A=32*.25*math.sin(2*math.pi/32)/2
    for r in d['stations']:self.assertAlmostEqual(r['area_m2'],A,places=12)
 def test_unaligned_planes(self):
    m,cp,c=fixture(.27,zs=(0,.3,9.2,21.3,37.8,49.1,50));d=compute(m,cp,c)
    self.assertFalse(d['converged']);self.assertTrue(d['warnings']);self.assertLess(max(abs(r['error_pct']) for r in d['sections']),1e-8)
 def test_pressure_gauge_and_signed_error(self):
    m,cp,c=fixture();cp['p']=cp['p']*1.12-321.;d=compute(m,cp,c)
    for r in d['sections']:self.assertAlmostEqual(r['error_pct'],12.,places=9)
 def test_shuffled_connectivity(self):
    m,cp,c=fixture();rng=np.random.default_rng(31);E=m['E'][rng.permutation(len(m['E']))];E=E[:,[2,3,1,0]];m['E']=cp['E']=E;d=compute(m,cp,c);self.assertLess(max(abs(r['error_pct']) for r in d['sections']),1e-8)
 def test_bad_mesh(self):
    m,cp,c=fixture();cp['X'][0,0]+=1e-6;self.assertRaises(ValueError,compute,m,cp,c)
 def test_wrong_bc(self):
    m,cp,c=fixture();m['outlet_faces'],m['inlet_faces']=m['inlet_faces'],m['outlet_faces'];self.assertRaises(ValueError,compute,m,cp,c)
 def test_inlet_scale(self):
    m,cp,c=fixture();self.assertGreater(c['benchmark_continuity_scale'],0);self.assertLess(c['benchmark_continuity_scale'],math.pi/2)
 def test_report(self):
    m,cp,c=fixture()
    with tempfile.TemporaryDirectory() as t:
        t=Path(t);c['mesh']=str(t/'mesh.npz');np.savez(t/'mesh.npz',**m);np.savez(t/'checkpoint.npz',**cp);(t/'case.json').write_text(json.dumps(c));(t/'result.json').write_text('{"converged":true}');d=report(t);self.assertTrue(d['converged']);self.assertEqual(len((t/'moody_sections.csv').read_text().splitlines()),6);self.assertEqual(len((t/'moody_stations.csv').read_text().splitlines()),11)
 def test_residual_patch(self):
    s='def run(cfg):\n    '+"d.update(resident_engine='perf10')\n    x=cfg.get('resident_unified')\n"+ANCHOR+'\n    for step in range(1):\n'+''.join('        '+OLD+'\n' for _ in range(3));t=patch(s);self.assertEqual(t.count(NEW),3);self.assertEqual(t,patch(t));compile(t,'fixture.py','exec');self.assertRaises(ValueError,patch,'other version')
 def test_residual_base_function(self):
    from patch_benchmark_residual import BODY
    import textwrap
    ns={'np':np};exec('def wrapper(cfg):\n'+BODY+'    return benchmark_residual_base\n',ns)
    w=ns['wrapper'];self.assertEqual(w({})((3.,1e-14)),(3.,1e-14));self.assertEqual(w({'resident_unified':True,'benchmark_spec':spec(1.),'benchmark_continuity_scale':.01})((3.,1e-14)),(3.,.01));self.assertEqual(w({'resident_unified':True,'benchmark_spec':spec(1.),'benchmark_continuity_scale':.01})((3.,.02)),(3.,.02))
if __name__=='__main__':unittest.main()
