# SPDX-License-Identifier: GPL-3.0-or-later
"""Small named-mesh contracts. No compiler, solver process, Gmsh or GPU."""
from pathlib import Path
import tempfile
import unittest
import numpy as np

from cpu_mpi import runner as cpu
from cpu_mpi.mpi import prepare as mpi
from perf10 import runner as perf10
from perf13 import runner as perf13
from nodals_gui import unified_bridge, unified_mesh
from nodals_gui.unified_core import read, save_raw, write
from nodals_gui.unified_surface import original_arrays, report as surface_report, topology


def example(folder):
    # Three unit cubes with deliberately mixed winding, then a rigid rotation.
    # The end caps feed two separate outlets on the middle cube.
    X=np.array([[i,j,k] for i in range(4) for j in range(2) for k in range(2)],float)
    cell=np.array([[0,4,6,7],[0,4,5,7],[0,2,6,7],[0,2,3,7],[0,1,5,7],[0,1,3,7]])
    E=np.vstack([cell+4*i for i in range(3)])
    F=mpi.exterior(E)[0]
    x,y,_=X[F].mean(1).T
    masks=dict(left=x==0,right=x==3,top=(x>1)&(x<2)&(y==1),bottom=(x>1)&(x<2)&(y==0))
    walls=F[~np.logical_or.reduce(list(masks.values()))]
    faces={n:F[mask,::-1] for n,mask in masks.items()}
    faces.update(shell1=walls[:4],shell2=walls[4:])
    X=X@np.array([[.6,.8,0],[-.8,.6,0],[0,0,1]])
    # Import a file with an unused vertex and coordinates expressed in mm.
    path=folder/'mesh with spaces.npz'
    save_raw(path,np.vstack(([0.,0.,0.],X))*1000,E+1,{n:f+1 for n,f in faces.items()})
    unified_mesh.from_import(None,dict(source='import',path=str(path),scale=.001),folder)
    return dict(settings=dict(physics='rans',scheme='steady',mode='mpi_simple',backend='mpi',
                              wall='bf3',threads=1,nu=1.46e-5,density=1.225,
                              case_kind='general_rans',bundled_rans=True,pressure_relaxation=.45),
                assignments={n:'shell' if n.startswith('shell') else n for n in faces},
                conditions=dict(left=dict(type='inlet',speed=2.,k=.1,omega=50.),
                                right=dict(type='inlet',speed=3.,k=.1,omega=50.),
                                top=dict(type='outlet',pressure=0.),
                                bottom=dict(type='outlet',pressure=0.),shell=dict(type='wall')))


class GeneralRans(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(prefix='Custom RANS ')
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.req=example(self.folder)

    def prepare(self):
        write(self.folder/'prepare.json',self.req)
        unified_bridge.prepare(self.folder/'no-linux-installation',self.folder)
        return read(self.folder/'model.case')

    def test_all_engines(self):
        for mode in ('mpi_simple','perf13_simple','resident_simple','resident_coupled'):
            with self.subTest(mode=mode):
                self.req['settings'].update(mode=mode,backend='mpi' if mode=='mpi_simple' else 'gpu')
                case=self.prepare()
                self.assertNotIn('benchmark_spec',case)
                self.assertEqual(case['case_kind'],'general_rans')
                self.assertGreater(case['benchmark_continuity_scale'],0.)
                if mode=='mpi_simple':
                    cfg=cpu.load_case(self.folder/'model.case',1)
                    mpi.validate(cfg)
                    cpu_mesh=mpi.Case(cfg)
                    self.assertEqual(cpu_mesh.inlet.sum(),8)
                else:
                    engine=perf13 if mode=='perf13_simple' else perf10
                    cfg=engine.configure(case,threads=1)
                    expected='fgmres' if mode=='resident_coupled' else 'simple'
                    self.assertEqual(cfg['resident_linear'],expected)
                self.assertEqual(cfg['pressure_relaxation'],.45)
                self.assertEqual(cfg['case_kind'],'general_rans')
                with np.load(case['mesh'],allow_pickle=False) as mesh:
                    self.assertEqual(len(mesh['X']),16)
                    faces,assign,info=original_arrays(mesh,case,Path(case['mesh']))
                    self.assertEqual(len(faces),6)
                    self.assertEqual(assign,self.req['assignments'])
                    F,_,_,normals,area,patches=topology(mesh['X'],mesh['E'],faces)
                    for n,speed in [('left',2.),('right',3.)]:
                        ids=dict(patches)[n]
                        v=mesh['inlet_velocity'][F[ids]].mean(1)
                        np.testing.assert_allclose(v,-speed*normals[ids],atol=1.e-12)
                        self.assertAlmostEqual(area[ids].sum(),1.)
                    np.testing.assert_array_equal(mesh['inlet_velocity'],mesh['initial_velocity'])
                report=read(self.folder/'boundary_report.json')
                self.assertAlmostEqual(report['inlets']['right']['inward_m3_s'],3.)

    def test_saved_surface_groups(self):
        case=self.prepare()
        write(self.folder/'case.json',case)
        with np.load(case['mesh']) as mesh:
            x=mesh['X']
            np.savez(self.folder/'checkpoint.npz',X=x,E=mesh['E'],it=1,
                     u=np.zeros_like(x),p=np.full(len(x),2.),nut=np.zeros(len(x)))
        report=surface_report(self.folder)
        self.assertEqual(len(report['faces']),6)
        self.assertEqual(len(report['groups']),5)
        wall=next(row for row in report['groups'] if row['name']=='shell')
        self.assertAlmostEqual(wall['pressure_mean_Pa'],2*case['density'])
        self.assertTrue((self.folder/'surface_integrals.csv').is_file())

    def test_uniform_plug_and_inlet_load(self):
        self.req['conditions']['right']=dict(type='outlet',pressure=0.)
        self.req['assignments'].update(top='shell',bottom='shell')
        del self.req['conditions']['top'],self.req['conditions']['bottom']
        case=self.prepare()
        with np.load(case['mesh']) as mesh:
            expected=np.tile([1.2,1.6,0.],(len(mesh['X']),1))
            np.testing.assert_allclose(mesh['initial_velocity'],expected,atol=1.e-12)
            # Two half-area triangles with a shared diagonal, normal speed 2.
            self.assertAlmostEqual(case['benchmark_continuity_scale'],np.sqrt(10.)/3)

    def test_disconnected_and_curved_inlet(self):
        self.req['assignments']['right']='left'
        del self.req['conditions']['right']
        x,e,faces=unified_mesh.load_npz(self.folder/'raw.npz')
        x[1,0]+=.15
        save_raw(self.folder/'raw.npz',x,e,faces)
        case=self.prepare()
        with np.load(case['mesh']) as mesh:
            faces,_,_=original_arrays(mesh,case,Path(case['mesh']))
            F,_,_,normal,area,groups=topology(mesh['X'],mesh['E'],faces)
            ids=np.concatenate([idx for name,idx in groups if name in ('left','right')])
            v=mesh['inlet_velocity'][F[ids]].mean(1)
            flow=-np.einsum('ij,ij,i->',v,normal[ids],area[ids])
            self.assertAlmostEqual(flow/area[ids].sum(),2.)

    def test_bad_boundaries(self):
        for key,value,reason in [('right',dict(k=1.),'same k'),('top',dict(pressure=3.),'zero')]:
            with self.subTest(reason=reason):
                original=self.req['conditions'][key].copy()
                self.req['conditions'][key].update(value)
                with self.assertRaisesRegex(ValueError,reason):
                    self.prepare()
                self.req['conditions'][key]=original
        self.req['benchmark_spec']={}
        with self.assertRaisesRegex(ValueError,'custom case'):
            self.prepare()
