"""Binary VTU with physical DCC traces or P1 and BF3 face coefficients."""
import numpy as np, pathlib, base64, struct, xml.etree.ElementTree as ET

def write_vtu(path,X,E,u,p,k,tau,nut,wall_owner,wall_opp,wall_normal,bf,partition=None,dcc_plan=None):
    path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True);N=len(X);C=len(E)
    root=ET.Element('VTKFile',type='UnstructuredGrid',version='0.1',byte_order='LittleEndian',header_type='UInt32');grid=ET.SubElement(root,'UnstructuredGrid');piece=ET.SubElement(grid,'Piece',NumberOfPoints=str(N),NumberOfCells=str(C))
    def data(parent,name,a,typ='Float64'):
        a=np.ascontiguousarray(a,dtype={'Float64':'<f8','Int32':'<i4','UInt8':'u1'}[typ]);raw=a.tobytes();assert len(raw)<2**32;d=ET.SubElement(parent,'DataArray',type=typ,Name=name,NumberOfComponents=str(a.shape[1] if a.ndim==2 else 1),format='binary');d.text=base64.b64encode(struct.pack('<I',len(raw))+raw).decode('ascii')
    if dcc_plan is not None:
        from .dcc_geometry import local_velocity
        g=dcc_plan
        # Duplicate only vertices in wall-owner cells to preserve one-sided tangential traces.
        ids=E[g.cells].ravel()
        keep=np.unique(E[g.slot<0])
        new_ids=np.r_[keep,ids]
        X=X[new_ids]
        inverse=np.full(N,-1,dtype=E.dtype)
        inverse[keep]=np.arange(len(keep))
        E=inverse[E]
        E[g.cells]=len(keep)+np.arange(len(ids)).reshape(-1,4)
        piece.set('NumberOfPoints',str(len(X)))
        pt=ET.SubElement(piece,'PointData',Vectors='U_DCC',Scalars='p')
        data(pt,'U_DCC',np.vstack((u[keep],local_velocity(g,u).reshape(-1,3))))
        for name,v in [('p',p),('k',k),('tau',tau),('omega',1/np.maximum(tau,1e-30)),('nut',nut)]:
            data(pt,name,v[new_ids])
        data(pt,'global_node_id',new_ids,'Int32')
        cd=ET.SubElement(piece,'CellData')
        data(cd,'global_cell_id',np.arange(C),'Int32')
        data(cd,'wall_face_count',np.bincount(wall_owner,minlength=C),'Int32')
    else:
        pt=ET.SubElement(piece,'PointData',Vectors='U_P1',Scalars='p');data(pt,'U_P1',u);data(pt,'p',p);data(pt,'k',k);data(pt,'tau',tau);data(pt,'omega',1/np.maximum(tau,1e-30));data(pt,'nut',nut);data(pt,'global_node_id',np.arange(N),'Int32')
        cd=ET.SubElement(piece,'CellData',Vectors='U_centroid_BF3');coeff=np.zeros((C,4,3));local=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])[wall_opp];trace=u[E[wall_owner[:,None],local]];alpha=-20/27*np.einsum('fja,fa->f',trace,wall_normal) if bf else np.zeros(len(wall_owner));coeff[wall_owner,wall_opp]=alpha[:,None]*wall_normal;data(cd,'U_centroid_BF3',u[E].mean(1)+27/64*coeff.sum(1));data(cd,'BF3_face_coefficients',coeff.reshape(C,12));data(cd,'wall_face_count',np.bincount(wall_owner,minlength=C),'Int32');data(cd,'global_cell_id',np.arange(C),'Int32');
    if partition is not None:data(cd,'partition',partition,'Int32')
    pts=ET.SubElement(piece,'Points');data(pts,'Points',X);cells=ET.SubElement(piece,'Cells');data(cells,'connectivity',E.ravel(),'Int32');data(cells,'offsets',4*np.arange(1,C+1),'Int32');data(cells,'types',np.full(C,10),'UInt8');tmp=path.with_suffix('.tmp');ET.ElementTree(root).write(tmp,encoding='utf-8',xml_declaration=True);tmp.replace(path)
