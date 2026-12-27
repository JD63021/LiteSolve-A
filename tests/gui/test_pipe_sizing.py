# SPDX-License-Identifier: GPL-3.0-or-later
import csv, math, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from nodals_gui.unified_mesh import cylinder_distances, mesh_sizes, pipe_wall_bins, write_wall_bins

META={'faces':[{'id':'7','suggested':'wall','type':'Cylinder'},{'id':'9','suggested':'outlet','type':'Plane'},{'id':'3','suggested':'inlet','type':'Plane'}]}
REQ={'source':'cylinder','diameter':.9,'length':45.}

class Field:
    def __init__(self):self.types={};self.values={};self.bg=None
    def add(self,typ):i=len(self.types)+1;self.types[i]=typ;return i
    def setNumber(self,i,k,v):self.values[i,k]=v
    def setNumbers(self,i,k,v):self.values[i,k]=v
    def setString(self,i,k,v):self.values[i,k]=v
    def setAsBackgroundMesh(self,i):self.bg=i

def gmsh_stub():
    f=Field();o=SimpleNamespace(values={});o.setNumber=lambda k,v:o.values.update({k:v});return SimpleNamespace(option=o,model=SimpleNamespace(mesh=SimpleNamespace(field=f))),f

def calc(s,r,z,theta=0):
    return eval(s,{'__builtins__':{},'sqrt':math.sqrt},{'x':r*math.cos(theta),'y':r*math.sin(theta),'z':z})

class PipeSizing(unittest.TestCase):
    def test_wall_axially_and_azimuthally_invariant(self):
        expr=cylinder_distances(META,REQ)['7']
        for z in np.linspace(0,45,1001):
            for r in (.45,.4,.25,0.):
                self.assertAlmostEqual(calc(expr,r,z,.73),.45-r,places=14)
    def test_caps(self):
        d=cylinder_distances(META,REQ)
        self.assertAlmostEqual(calc(d['3'],.2,3),3)
        self.assertAlmostEqual(calc(d['9'],.2,3),42)
    def test_face_tags_and_threshold(self):
        g,f=gmsh_stub();d=mesh_sizes(g,.15,{'7':.1,'9':0,'3':0},exact_distances=cylinder_distances(META,REQ))
        self.assertEqual(f.types,{1:'MathEval',2:'Threshold',3:'Min'})
        self.assertEqual(f.values[2,'InField'],1)
        self.assertEqual(f.values[2,'DistMin'],.1);self.assertEqual(f.values[2,'DistMax'],.4)
        self.assertEqual(f.values[2,'SizeMin'],.1);self.assertEqual(f.values[2,'SizeMax'],.15)
        self.assertEqual(d['7']['kind'],'analytic_cylinder')
        self.assertAlmostEqual(calc(f.values[1,'F'],.45,20.17),0)
    def test_h_zero_unchanged(self):
        g,f=gmsh_stub();self.assertEqual(mesh_sizes(g,.15,{'7':0},exact_distances=cylinder_distances(META,REQ)),{})
        self.assertEqual(f.types,{});self.assertEqual(g.option.values['Mesh.MeshSizeMax'],.15)
    def test_imported_CAD_and_box_unchanged(self):
        self.assertEqual(cylinder_distances(META,{'source':'cad'}),{})
        g,f=gmsh_stub();p=mesh_sizes(g,.15,{'7':.1},box={'lo':[0,0,0],'hi':[1,1,1],'h':.07})
        self.assertEqual(f.types,{1:'Distance',2:'Threshold',3:'Box',4:'Min'})
        self.assertEqual(f.values[1,'Sampling'],40);self.assertEqual(f.values[4,'FieldsList'],[2,3]);self.assertEqual(p['7']['kind'],'sampled_CAD')
    def test_unexpected_geometry_rejected(self):
        with self.assertRaises(ValueError):cylinder_distances({'faces':META['faces'][:2]},REQ)
    def test_axial_audit_and_csv(self):
        X=np.array([[0,0,.1],[1,0,.1],[0,1,.1],[0,0,.3], [0,0,.6],[2,0,.6],[0,2,.6],[0,0,1.0]])
        E=np.array([[0,1,2,3],[4,5,6,7]]);F=E[:,:3];rows=pipe_wall_bins(X,E,F,{tuple(F[0]):0,tuple(F[1]):1},1.,1.)
        self.assertEqual(len(rows),2);self.assertEqual([r['faces'] for r in rows],[1,1]);self.assertAlmostEqual(rows[0]['tet_centroid_distance_m_p50'],.05);self.assertAlmostEqual(rows[1]['tet_centroid_distance_m_p50'],.1)
        self.assertAlmostEqual(rows[1]['wall_edge_m_p50']/rows[0]['wall_edge_m_p50'],2.)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'audit.csv';write_wall_bins(p,rows)
            with p.open() as f:self.assertEqual(len(list(csv.DictReader(f))),2)
    def test_empty_bins(self):
        X=np.array([[0,0,.1],[1,0,.1],[0,1,.1],[0,0,.3]])
        E=np.array([[0,1,2,3]]);rows=pipe_wall_bins(X,E,E[:,:3],{(0,1,2):0},1.,2.)
        self.assertEqual(len(rows),4);self.assertIsNone(rows[3]['wall_edge_m_p50'])
