import numpy as np
def write_floor(path,X,faces,probe,w,ux):
    """Floor triangles at their physical mesh coordinates in H units."""
    import base64, struct
    from xml.etree import ElementTree as ET
    f=faces[probe.floor].copy()
    a,b,c=X[f].transpose(1,0,2)
    flip=np.cross(b-a,c-a)[:,1]<0
    f[flip]=f[flip,::-1]
    ids,local=np.unique(f.ravel(),return_inverse=True)
    n=len(f)
    root=ET.Element('VTKFile',type='UnstructuredGrid',version='0.1',byte_order='LittleEndian',header_type='UInt32')
    piece=ET.SubElement(ET.SubElement(root,'UnstructuredGrid'),'Piece',NumberOfPoints=str(len(ids)),NumberOfCells=str(n))
    def add(parent,name,v,typ='Float64'):
        a=np.ascontiguousarray(v,dtype={'Float64':'<f8','Int32':'<i4','UInt8':'u1'}[typ])
        d=ET.SubElement(parent,'DataArray',type=typ,Name=name,NumberOfComponents=str(a.shape[1] if a.ndim==2 else 1),format='binary')
        d.text=base64.b64encode(struct.pack('<I',a.nbytes)+a.tobytes()).decode('ascii')
    cd=ET.SubElement(piece,'CellData',Scalars='Cf_x')
    cf=2*w[probe.floor,0]*w[probe.floor,5]
    add(cd,'Cf_x',cf)
    add(cd,'U_x_owner_DCC',ux)
    add(cd,'Centroid_yplus',w[probe.floor,6])
    add(cd,'U_x_centroid_tangential',w[probe.floor,0])
    add(ET.SubElement(piece,'Points'),'Points',X[ids])
    cells=ET.SubElement(piece,'Cells')
    add(cells,'connectivity',local.ravel(),'Int32')
    add(cells,'offsets',3*np.arange(1,n+1),'Int32')
    add(cells,'types',np.full(n,5),'UInt8')
    tmp=path.with_suffix('.tmp')
    ET.ElementTree(root).write(tmp,encoding='utf-8',xml_declaration=True)
    tmp.replace(path)

