"""Read only saved Spherex mesh/thermal checkpoint; export separate region DOFs.
No CUDA, Gmsh, or solver imports. Never overwrites original run files.
"""
import argparse,os,struct,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from .cht_core import REGIONS

def load(run,thermal):
    run=Path(run);regs=[];off=0;T=None;update=None
    if thermal:
        with np.load(run/'thermal_checkpoint.npz',allow_pickle=False) as d:
            T=np.asarray(d['T']);update=int(d['update'])
        if T.ndim!=1 or not np.isfinite(T).all():raise ValueError('Invalid saved temperature field')
    for name in REGIONS:
        with np.load(run/(name+('_frozen.npz' if thermal else '.npz')),allow_pickle=False) as d:
            r={k:d[k] for k in ('X','E')}
            if thermal:
                r.update({k:d[k] for k in ('U','p_kinematic','nut','k','tau','it')})
        X,E=r['X'],r['E'];n=len(X)
        if X.ndim!=2 or X.shape[1]!=3 or not np.isfinite(X).all() or E.ndim!=2 or E.shape[1]!=4 or E.dtype.kind not in 'iu' or not len(E) or E.min()<0 or E.max()>=n:raise ValueError('Invalid region mesh '+name)
        if thermal:
            if r['U'].shape!=(n,3) or any(r[k].shape!=(n,) for k in ('p_kinematic','nut','k','tau')):raise ValueError('Frozen field dimensions differ from mesh '+name)
            if not all(np.isfinite(r[k]).all() for k in ('U','p_kinematic','nut','k','tau')):raise ValueError('Nonfinite frozen fields '+name)
            r['T']=T[off:off+n]
            if len(r['T'])!=n:raise ValueError('Thermal checkpoint length mismatch')
        off+=n;regs.append((name,r))
    if thermal and off!=len(T):raise ValueError('Thermal checkpoint length mismatch')
    return regs,update

def export(run,dst,thermal):
    regs,update=load(run,thermal)
    return write_regions(regs,dst,thermal,update)

def write_regions(regs,dst,thermal,update,cell_width=4,cell_type=10):
    dst=Path(dst).resolve();dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():raise ValueError('Refusing to overwrite existing export: '+str(dst))
    n=sum(len(d['X']) for _,d in regs);ne=sum(len(d['E']) for _,d in regs)
    root=ET.Element('VTKFile',type='UnstructuredGrid',version='1.0',byte_order='LittleEndian',header_type='UInt64');piece=ET.SubElement(ET.SubElement(root,'UnstructuredGrid'),'Piece',NumberOfPoints=str(n),NumberOfCells=str(ne));pd=ET.SubElement(piece,'PointData');cd=ET.SubElement(piece,'CellData');pts=ET.SubElement(piece,'Points');cells=ET.SubElement(piece,'Cells');arrays=[];offset=0
    def add(parent,name,parts,dtype,vt,comp=1):
        nonlocal offset
        parts=[np.ascontiguousarray(p,dtype=dtype) for p in parts];size=sum(p.nbytes for p in parts)
        ET.SubElement(parent,'DataArray',Name=name,type=vt,NumberOfComponents=str(comp),format='appended',offset=str(offset));arrays.append((size,parts));offset+=8+size
    add(pts,'Points',[d['X'] for _,d in regs],'<f8','Float64',3);shift=0;conn=[]
    for _,d in regs:conn.append(d['E'].astype(np.int64)+shift);shift+=len(d['X'])
    add(cells,'connectivity',conn,'<i8','Int64');add(cells,'offsets',[cell_width*np.arange(1,ne+1,dtype=np.int64)],'<i8','Int64');add(cells,'types',[np.full(ne,cell_type,np.uint8)],'u1','UInt8')
    add(cd,'material_id',[np.full(len(d['E']),i,np.int32) for i,(_,d) in enumerate(regs)],'<i4','Int32')
    if thermal:
        for k in ('T','U','p_kinematic','nut','k','tau'):add(pd,k,[d[k] for _,d in regs],'<f8','Float64',3 if k=='U' else 1)
        add(cd,'checkpoint_it',[np.full(len(d['E']),int(d['it']),np.int32) for _,d in regs],'<i4','Int32');add(cd,'flow_valid',[np.full(len(d['E']),name!='solid',np.uint8) for name,d in regs],'u1','UInt8')
    head=ET.tostring(root,encoding='utf-8');tmp=dst.with_name(dst.name+'.tmp')
    try:
        with tmp.open('wb') as f:
            f.write(b'<?xml version="1.0"?>\n'+head[:-len(b'</VTKFile>')]+b'\n<AppendedData encoding="raw">_')
            for size,parts in arrays:
                f.write(struct.pack('<Q',size))
                for p in parts:p.tofile(f)
            f.write(b'\n</AppendedData>\n</VTKFile>\n')
        os.replace(tmp,dst)
    finally:tmp.unlink(missing_ok=True)
    print('EXPORTED',dst,'nodes',n,'cells',ne,'thermal update',update,flush=True)
    return dst

def main():
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('destination');p.add_argument('--thermal',action='store_true');a=p.parse_args();export(a.run,a.destination,a.thermal)
if __name__=='__main__':main()
