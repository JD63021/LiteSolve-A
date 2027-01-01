"""Run in solver Python: use its own importer, then audit topology and flux."""
import json,sys
from pathlib import Path
import numpy as np


def mesh_quality(X,E):
    # Face-connected single region check; union-find via sparse graph.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    local=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
    keys=np.sort(E[:,local].reshape(-1,3),axis=1);o=np.lexsort(keys.T[::-1]);k=keys[o];same=np.all(k[1:]==k[:-1],axis=1);a=o[:-1][same]//4;b=o[1:][same]//4
    graph=coo_matrix((np.ones(len(a)),(a,b)),shape=(len(E),len(E))).tocsr();ncomp,_=connected_components(graph,directed=False)
    if ncomp!=1:raise ValueError('Mesh has disconnected fluid regions.')
    J=X[E[:,1:]]-X[E[:,:1]];V=np.linalg.det(J)/6
    pairs=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]]);length2=np.sum((X[E[:,pairs[:,0]]]-X[E[:,pairs[:,1]]])**2,axis=2);quality=12*(3*V)**(2/3)/length2.sum(1)
    if not np.isfinite(quality).all() or np.any(quality<=0):raise ValueError('Invalid tetrahedral quality.')
    return V,quality,ncomp


def write_mesh_vtu(path,X,E,*,hexahedra=False,quadratic=False,structured_count=None,point_data=None,cell_data=None):
    width,cell_type=(8,12) if hexahedra else (10,24) if quadratic else (4,10)
    if E.ndim!=2 or E.shape[1]!=width:raise ValueError('Unexpected VTU cell connectivity')
    import base64,struct,xml.etree.ElementTree as ET
    root=ET.Element('VTKFile',type='UnstructuredGrid',version='0.1',byte_order='LittleEndian',header_type='UInt32')
    piece=ET.SubElement(ET.SubElement(root,'UnstructuredGrid'),'Piece',NumberOfPoints=str(len(X)),NumberOfCells=str(len(E)))
    def add(parent,name,a,typ,components=1):
        a=np.ascontiguousarray(a,dtype={'Float64':'<f8','Int32':'<i4','UInt8':'u1'}[typ]);raw=a.tobytes()
        if len(raw)>=2**32:raise ValueError('VTU array exceeds UInt32 size')
        item=ET.SubElement(parent,'DataArray',Name=name,type=typ,NumberOfComponents=str(components),format='binary');item.text=base64.b64encode(struct.pack('<I',len(raw))+raw).decode('ascii')
    add(ET.SubElement(piece,'Points'),'Points',X,'Float64',3);c=ET.SubElement(piece,'Cells');add(c,'connectivity',E.ravel(),'Int32');add(c,'offsets',width*np.arange(1,len(E)+1),'Int32');add(c,'types',np.full(len(E),cell_type),'UInt8')
    for tag,arrays in [('PointData',point_data),('CellData',cell_data)]:
        if arrays:
            data=ET.SubElement(piece,tag)
            for name,array in arrays.items():
                add(data,name,array,'Float64',1 if array.ndim==1 else array.shape[1])
    if structured_count is not None:
        data=ET.SubElement(piece,'CellData',Scalars='Delaunay')
        add(data,'Delaunay',np.arange(len(E))>=structured_count,'UInt8')
    tmp=path.with_suffix('.tmp');ET.ElementTree(root).write(tmp,encoding='utf-8',xml_declaration=True);tmp.replace(path)


def convert(root,out):
    cfg=json.loads((out/'model.case').read_text())
    sys.path.insert(0,str(root/('wall_sst' if cfg.get('backend')=='gpu' else 'generalized_cpu')))
    from named_mesh import build_mesh, exterior
    from generalized_patches import Ports
    if cfg.get('backend')=='gpu':
        from run_wall_sst import resolve
        cfg=resolve(cfg)
        (out/'model.case').write_text(json.dumps(cfg,indent=2)+'\n')
        print('GPU wall-SST case resolver: PASS',flush=True)
    m=np.load(out/'raw_mesh.npz',allow_pickle=False)
    d=build_mesh(m['X'],m['E'],{name:m['patch_'+name] for name in cfg['boundaries']},cfg,1.)
    X,E=d['X'],d['E'];F,owner=exterior(E);index={tuple(f):i for i,f in enumerate(F)};tags=np.full(len(F),-1,dtype=int)
    for j,key in enumerate(('wall_faces','inlet_faces','outlet_faces')):tags[[index[tuple(f)] for f in d[key]]]=j
    p=Ports(cfg,d,X,E,F,owner,tags)
    U=d['inlet_velocity'].copy()
    if cfg['flow_model']=='laminar':
        from laminar_boundary import prepare_laminar
        g=prepare_laminar(cfg,d);U=g['bc']
    ports=p.diagnostics(U,np.zeros(len(X)),cfg['density'])
    for name in p.inlets:
        q=ports[name]
        if q['flow_m3_s']>=0 or q['reverse_flow_m3_s']>1e-8*abs(q['flow_m3_s']):raise ValueError('Inlet '+name+' velocity must point into the fluid on all its faces.')
    V,quality,ncomp=mesh_quality(X,E)
    report=dict(nodes=len(X),tets=len(E),components=int(ncomp),volume_m3=float(V.sum()),quality_mean_ratio_min=float(quality.min()),quality_mean_ratio_p01=float(np.quantile(quality,.01)),quality_mean_ratio_median=float(np.median(quality)),patches={})
    for name,b in cfg['boundaries'].items():
        f=d[('inlet_patch_' if b['type']=='velocity_inlet' else 'outlet_patch_' if b['type']=='pressure_outlet' else 'patch_')+name];v=X[f];area=np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1).sum()/2
        report['patches'][name]=dict(triangles=len(f),area_m2=float(area),**(ports[name] if name in ports else {}))
    if 'section_nodes' in m:
        if not np.array_equal(X,m['X']): raise ValueError('Structured mesh node ordering changed')
        for k in ('section_nodes','section_tri','section_area','section_s','axis','diameter'): d[k]=m[k]
        # Geometry-specific diagnostics are only meaningful for the axial test.
        first=next(b for b in cfg['boundaries'].values() if b['type']=='velocity_inlet')
        if len(p.inlets)==1 and len(p.outlets)==1 and np.allclose(np.asarray(first['velocity'])[:2],0) and first['velocity'][2]>0:
            d['initial_velocity']=np.tile(first['velocity'],(len(X),1))
            cfg['pipe50_diagnostics']=cfg['flow_model']!='laminar'
        else:
            for k in ('section_nodes','section_tri','section_area','section_s','axis','diameter'): d.pop(k,None)
        (out/'model.case').write_text(json.dumps(cfg,indent=2)+'\n')
    np.savez(out/'mesh.npz',**d);write_mesh_vtu(out/'mesh.vtu',X,E);(out/'mesh_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':convert(Path(sys.argv[1]),Path(sys.argv[2]))
