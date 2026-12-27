"""Read existing NodalS VTU output; add derived SI pressure and speed."""
import numpy as np
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
from vtkmodules.util.numpy_support import vtk_to_numpy,numpy_to_vtk


def read_grid(path,density):
    reader=vtkXMLUnstructuredGridReader();reader.SetFileName(str(path));reader.Update()
    grid=reader.GetOutput()
    if not grid.GetNumberOfCells():raise ValueError('Empty or invalid VTU file.')
    pd=grid.GetPointData()
    def add(name,v):
        a=numpy_to_vtk(np.ascontiguousarray(v),deep=True);a.SetName(name);pd.AddArray(a)
    if density is not None and pd.GetArray('p_Pa') is None:
        p=pd.GetArray('p_kinematic') or pd.GetArray('p')
        if p is not None:add('p_Pa',density*vtk_to_numpy(p))
    u=pd.GetArray('U_P1') or pd.GetArray('U')
    if u is not None:add('speed_m_s',np.linalg.norm(vtk_to_numpy(u),axis=1))
    return grid


def scalar_names(grid):
    pd=grid.GetPointData()
    preferred=['T','speed_m_s','p_Pa','p_kinematic','p','k','tau','omega','nut']
    return [n for n in preferred if pd.GetArray(n) is not None and pd.GetArray(n).GetNumberOfComponents()==1]


def select_region(grid,region):
    if region is None:return grid
    from vtkmodules.vtkFiltersCore import vtkThreshold
    from vtkmodules.vtkCommonDataModel import vtkDataObject
    if grid.GetCellData().GetArray('material_id') is None:raise ValueError('No material_id in this VTU')
    f=vtkThreshold();f.SetInputData(grid);f.SetInputArrayToProcess(0,0,0,vtkDataObject.FIELD_ASSOCIATION_CELLS,'material_id');f.SetLowerThreshold(float(region));f.SetUpperThreshold(float(region));f.SetThresholdFunction(vtkThreshold.THRESHOLD_BETWEEN);f.Update();return f.GetOutput()


def surface_grid(grid):
    """Explicit exterior extraction; preserve region IDs and point fields.

    The three CHT regions have deliberately distinct point IDs, so each
    region's interface remains visible when that region is selected.
    """
    from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
    f=vtkDataSetSurfaceFilter();f.SetInputData(grid);f.Update()
    out=f.GetOutput()
    if not out.GetNumberOfCells():raise ValueError('No exterior surface cells to display')
    return out


def preview_file(run=None,loaded=None,cht=False):
    """Resolve an actual view file, not a solver-output filename assumption."""
    from pathlib import Path
    if loaded and Path(loaded).is_file():return Path(loaded)
    if not run:return None
    r=Path(run)
    if cht:
        for name in ('CHT_complete.vtu','saved_temperature.vtu','region_mesh.vtu','cad_preview.vtu'):
            p=r/name
            if p.is_file():return p
        files=list(r.glob('CHT_update*.vtu'))
        return max(files,key=lambda p:(p.stat().st_mtime_ns,p.name)) if files else None
    from .core import latest_vtu
    return latest_vtu(r)
