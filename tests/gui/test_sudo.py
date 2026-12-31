# SPDX-License-Identifier: GPL-3.0-or-later
"""Numerical regressions for the circular bend, independent of the CUDA backend."""
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np

from nodals_gui import unified_sudo as bend
from nodals_gui import sudo_report as post
from nodals_gui import unified_benchmark as bm
from nodals_gui.unified_core import read, write


def disk():
    n=24
    a=2*np.pi*np.arange(n)/n
    v=np.c_[np.cos(a),np.sin(a)]
    pts=np.vstack([[0.,0.],v*bend.D/4,v*bend.D/2])
    x=np.c_[np.full(len(pts),-bend.UP),pts]
    i=np.arange(n)+1
    j=np.roll(i,-1)
    faces=np.r_[np.c_[i*0,i,j],np.c_[i,j,i+n],np.c_[i+n,j+n,j]]
    return dict(X=x,inlet_faces=faces)


class SudoTests(unittest.TestCase):
    def test_references(self):
        self.assertEqual(len(post.STATIONS),37)
        x,y,s,k,z=post.references()
        self.assertAlmostEqual(np.interp(0.,x,y),.0496)
        self.assertAlmostEqual(post.fit(x,s)['beta'],.1913200411)
        self.assertAlmostEqual(post.fit(k,z)['beta'],.2085104773)
        self.assertIsNone(post.fit(k,z*0.))
        self.assertEqual(tuple(post.ref.STATIONS),(1,3,5,7,10))
        self.assertEqual(len(post.ref.SUDO_Z)*len(post.ref.STATIONS),65)

    def test_geometry_and_height(self):
        self.assertAlmostEqual(bend.spec()['length_m'],(20+math.pi)*.104)
        self.assertEqual(set(bm.BENCHMARKS),{bend.SUDO_ID,bm.PIPE_ID,bm.PIPE_500D_ID,bm.CHOI_ID,bm.AHMED_ID,bm.STEP_ID,bm.SLIP_ID})
        u=bm.inlet_defaults(bend.D,bend.NU,60000)
        self.assertAlmostEqual(u['speed_m_s'],8.7)
        self.assertAlmostEqual(u['k'],.2838375)
        self.assertAlmostEqual(1/u['omega'],.00748440224193)
        g=bm.guidance(bend.D,bend.NU,bend.UB)
        h,y=bm.target_height(g,30)
        self.assertAlmostEqual(h,.004153145879403)
        self.assertEqual(h,4*y)
        self.assertAlmostEqual(bm.target_height(g,60)[0],2*h)
        for target in [0,-3,1e9,float('nan')]:
            with self.assertRaises(ValueError):bm.target_height(g,target)

    def test_inlet_area_and_assembled_parity(self):
        m=disk()
        v,a=bend.inlet(m,bend.UB)
        f=m['inlet_faces']
        self.assertAlmostEqual(np.average(v[f,0].mean(1),weights=a),8.7)
        np.testing.assert_allclose(v[25:],0.)
        np.testing.assert_allclose(v[1:25,0]/v[0,0],.5**(1/7))
        path=Path(__file__).resolve().parents[2]/'solver_overlays/nodals_lite_stage1/unified/ports_normal.py'
        spec=importlib.util.spec_from_file_location('ports_test',path)
        ports=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ports)
        b=dict(speed_m_s=8.7,normalize_flux=True)
        normals=np.tile([-1.,0.,0.],(len(f),1))
        args=(m['X'],f,a,normals,np.unique(f))
        np.testing.assert_allclose(ports.normal_values(*args,b)[:,0],8.7)
        b.update(profile=bend.PROFILE,radius_m=bend.D/2)
        np.testing.assert_allclose(ports.normal_values(*args,b),v,atol=1e-12)

    def test_cut_exact_quadratic_and_discontinuous_field(self):
        # Horizontal right-triangle cut with legs 0.5. Secondary u_x=x,
        # section mean x^2=1/24, axial velocity 3. Plane not grid-aligned.
        X=np.array([[0.,0.,0.],[1.,0.,0.],[0.,0.,1.],[0.,1.,0.]])
        E=np.array([[0,1,2,3]])
        u=np.c_[X[:,0],np.full(4,3.),np.zeros(4)]
        s=(.5-bend.RC)/bend.D
        d=post.section(X,E,u,s,1.)
        self.assertAlmostEqual(d['area_m2'],.125)
        self.assertAlmostEqual(d['flux_m3_s'],.375)
        self.assertAlmostEqual(d['Is'],1/24)
        d=post.section(X,E,0*u,s,1.,cells=u[E])
        self.assertAlmostEqual(d['Is'],1/24)
        # On the cut B = 27 * 0.5^3 times the three triangle basis functions.
        co=np.zeros((1,4,3))
        co[0,3,0]=1.
        d=post.section(X,E,0*u,s,1.,coef=co)
        self.assertAlmostEqual(d['Is'],(27*.5**3)**2*2*2**3/math.factorial(8))

    def test_center_cut(self):
        X=np.array([[0.,0.,-.5],[1.,0.,-.5],[0.,1.,-.5],[0.,0.,.5]])
        E=np.array([[0,1,2,3]])
        u=np.zeros_like(X)
        u[:,1]=1.+2*X[:,2]
        z=np.array([-.4,-.1,.05,.28])
        s=(.2-bend.RC)/bend.D
        np.testing.assert_allclose(post.vertical(X,E,u,s,1.,z),1.+2*z*bend.D)

    def test_actual_gmsh_and_report(self):
        try:import gmsh as gm
        except (ImportError,OSError):self.skipTest('Optional Gmsh Python package unavailable')
        from nodals_gui.unified_mesh import cad_scan,cad_mesh
        from nodals_gui.unified_core import load_npz
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            req=dict(source='sudo90',diameter=bend.D,length=bend.spec()['length_m'])
            gm.initialize([],readConfigFiles=False)
            try:
                gm.option.setNumber('General.Terminal',0)
                cad_scan(gm,req,root)
                faces=read(root/'geometry.json')['faces']
                self.assertEqual(sorted(f['suggested'] for f in faces),['inlet','outlet','wall','wall','wall'])
                gm.clear()
                req.update(h=bend.D/5,cap=500000,mesh_threads=1,local={f['id']:0 for f in faces})
                cad_mesh(gm,req,root)
            finally:
                gm.finalize()
            X,E,boundaries=load_npz(root/'raw.npz')
            m=dict(X=X,E=E)
            for kind in ['inlet','outlet','wall']:
                m[kind+'_faces']=np.concatenate([boundaries[f['id']] for f in faces if f['suggested']==kind])
            cfg=dict(flow_model='rans',time_scheme='steady',wall_sampling='centroid',resident_engine='perf10',
                     nu=bend.NU,mesh='mesh.npz',boundaries={'inlet':dict(type='velocity_inlet',speed_m_s=8.7),
                     'outlet':dict(type='pressure_outlet'),'wall':dict(type='wall_function')})
            bm.attach_case(cfg,m,bend.spec())
            cp=dict(it=7,X=X,E=E,u=m['initial_velocity'].copy())
            u=cp['u']
            s=(X[:,1]-bend.RC)/bend.D
            select=s>-.4
            u[select,0]=.2*bend.UB*np.exp(-.1*s[select])
            u[select,1]=bend.UB
            u[select,2]=0.
            np.savez(root/'mesh.npz',**m)
            np.savez(root/'checkpoint.npz',**cp)
            write(root/'case.json',cfg)
            report=post.report(root)
            self.assertFalse(report['converged'])
            self.assertAlmostEqual(report['fits']['LiteSolve']['beta'],.2,delta=.005)
            dest=root/read(root/'sudo_report.json')['directory']
            for path in ['decay.png','profiles.png','sections.csv','profiles.csv','matched.csv','rmse.csv','decay_fits.csv','summary.json']:
                self.assertTrue((dest/path).stat().st_size>50)
            self.assertEqual(len((dest/'matched.csv').read_text().splitlines()),66)
            from nodals_gui.live_benchmark import snapshot
            before=(root/'sudo_report.json').read_bytes()
            ticket=snapshot(root,bend.SUDO_ID)
            live=root/'benchmark_live'/ticket['folder']
            self.assertEqual(ticket['step'],7)
            self.assertFalse(ticket['final'])
            self.assertEqual((root/'sudo_report.json').read_bytes(),before)
            self.assertEqual(read(live/'summary.json')['fits'],report['fits'])
            for name in ['matched.csv','rmse.csv','sections.csv','decay_fits.csv','matched_decay.csv']:
                self.assertEqual((live/name).read_bytes(),(dest/name).read_bytes())
            for name in ['decay.png','profiles.png']:
                self.assertTrue((live/name).stat().st_size>5000)
            cp['u'][np.unique(m['inlet_faces']),0]=8.7
            with self.assertRaisesRegex(ValueError,'one-seventh inlet'):
                post.compute(m,cp,cfg,{})
            m['inlet_faces'],m['outlet_faces']=m['outlet_faces'],m['inlet_faces']
            with self.assertRaisesRegex(ValueError,'assignment'):
                bm.attach_case(cfg,m,bend.spec())
