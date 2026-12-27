# SPDX-License-Identifier: GPL-3.0-only
"""Resolve saved solution series and preserve the exterior of DCC tet meshes."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def solution_files(solution):
    root=Path(solution).resolve(); pvd=root/'flow.pvd'
    if pvd.is_file():
        candidates=[]
        for ds in ET.parse(pvd).getroot().iter('DataSet'):
            p=(root/ds.attrib['file']).resolve()
            if p.is_file() and p.suffix.lower()=='.vtu':
                candidates.append((float(ds.attrib.get('timestep',0)),p))
        if candidates:return max(candidates,key=lambda x:x[0])[1],pvd
    files=sorted((root/'vtu').glob('flow_*.vtu'))
    if not files:raise ValueError('No completed VTU in '+str(root))
    return files[-1],files[-1]


def exterior_faces(connectivity,global_ids):
    """Original node IDs identify shared faces even if DCC has split their points."""
    local=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
    faces=np.asarray(connectivity)[...,local].reshape(-1,3)
    keys=np.sort(np.asarray(global_ids)[faces],axis=1)
    _,idx,counts=np.unique(keys,axis=0,return_index=True,return_counts=True)
    if np.any(counts>2):raise ValueError('Nonmanifold original mesh')
    return faces[np.sort(idx[counts==1])]


def load_result(path,density):
    from vtkmodules.util.numpy_support import vtk_to_numpy,numpy_to_vtk,numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonDataModel import vtkPolyData,vtkCellArray
    from .vtk_data import read_grid
    g=read_grid(path,density);pd=g.GetPointData()
    u=pd.GetArray('U_DCC')
    if u is not None:
        speed=numpy_to_vtk(np.linalg.norm(vtk_to_numpy(u),axis=1),deep=True);speed.SetName('speed_m_s');pd.RemoveArray('speed_m_s');pd.AddArray(speed)
    cells=g.GetCells();offsets=vtk_to_numpy(cells.GetOffsetsArray());conn=vtk_to_numpy(cells.GetConnectivityArray())
    if not np.all(np.diff(offsets)==4) or not np.all(vtk_to_numpy(g.GetCellTypesArray())==10):raise ValueError('Adaptive viewer expects tetrahedral cells')
    ids=pd.GetArray('global_node_id');ids=vtk_to_numpy(ids).reshape(-1) if ids is not None else np.arange(g.GetNumberOfPoints())
    faces=exterior_faces(conn.reshape(-1,4),ids)
    # Preserve cell-local point values, including the one-sided DCC velocity.
    # Compact the surface point arrays so color ranges are genuinely exterior.
    used,inv=np.unique(faces,return_inverse=True);face_conn=inv.reshape(-1).astype(np.int64)
    from vtkmodules.vtkCommonCore import vtkPoints
    points=vtkPoints();points.SetData(numpy_to_vtk(vtk_to_numpy(g.GetPoints().GetData())[used],deep=True))
    surface=vtkPolyData();surface.SetPoints(points);polys=vtkCellArray();polys.SetData(numpy_to_vtkIdTypeArray(np.arange(0,len(face_conn)+1,3,dtype=np.int64),deep=True),numpy_to_vtkIdTypeArray(face_conn,deep=True));surface.SetPolys(polys)
    for i in range(pd.GetNumberOfArrays()):
        a=pd.GetArray(i)
        if a is None:continue
        b=numpy_to_vtk(np.ascontiguousarray(vtk_to_numpy(a)[used]),deep=True);b.SetName(a.GetName());surface.GetPointData().AddArray(b)
    return g,surface
