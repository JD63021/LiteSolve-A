"""Tessellate the three input STEP surfaces for preview only, not a solver mesh."""
import argparse
from pathlib import Path
import numpy as np
from .cht_snapshot import write_regions
from .cht_core import REGIONS


def preview(paths,out):
    import gmsh
    regs=[]
    gmsh.initialize([],readConfigFiles=False)
    try:
        for name,path in zip(REGIONS,paths):
            gmsh.clear();gmsh.model.add(name);gmsh.option.setString('Geometry.OCCTargetUnit','MM')
            gmsh.model.occ.importShapes(str(Path(path).expanduser().resolve()),highestDimOnly=True);gmsh.model.occ.synchronize()
            vols=gmsh.model.getEntities(3)
            if len(vols)!=1:raise ValueError(name+': expected one solid')
            b=np.array(gmsh.model.getBoundingBox(*vols[0]));h=np.linalg.norm(b[3:]-b[:3])/65
            gmsh.option.setNumber('Mesh.MeshSizeMax',h);gmsh.option.setNumber('Mesh.MeshSizeMin',h/8);gmsh.option.setNumber('Mesh.MeshSizeFromCurvature',12);gmsh.option.setNumber('Mesh.ElementOrder',1)
            gmsh.model.mesh.generate(2);tags,coords,_=gmsh.model.mesh.getNodes();tags=np.asarray(tags);X=np.asarray(coords).reshape(-1,3);order=np.argsort(tags);tags=tags[order];X=X[order]*.001
            types,_,nodes=gmsh.model.mesh.getElements(2)
            if list(types)!=[2]:raise ValueError(name+': expected linear surface triangles')
            raw=np.asarray(nodes[0]);idx=np.searchsorted(tags,raw)
            if np.any(idx>=len(tags)) or not np.array_equal(tags[idx],raw):raise ValueError('Missing node')
            used,E=np.unique(idx.reshape(-1,3),return_inverse=True);regs.append((name,{'X':X[used],'E':E.reshape(-1,3)}))
        write_regions(regs,out,False,None,cell_width=3,cell_type=5)
    finally:gmsh.finalize()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('hot');p.add_argument('cold');p.add_argument('solid');p.add_argument('output');a=p.parse_args();preview([a.hot,a.cold,a.solid],a.output)
