# SPDX-License-Identifier: GPL-3.0-or-later
"""Isolated Gmsh worker. Face IDs are separate from BC groups throughout."""
import argparse, csv, math, sys
from pathlib import Path
import numpy as np
from .unified_core import (read,write,positive,integer,load_npz,save_raw,audit_mesh,mesh_fingerprint)
from .unified_split import split,NODES,det
from .unified_layer_audit import measure_columns


def cad_model(g,req):
    g.model.add('fluid')
    if req['source']=='ve_step':
        from .step_mesh import geometry,STEP_ID
        return geometry(g,req.get("step_id",STEP_ID))
    if req['source']=='ahmed25':
        from .ahmed_mesh import geometry
        return geometry(g)
    if req['source']=='sudo90':
        from .unified_sudo import add_solid, spec
        if req['diameter']!=spec()['diameter_m'] or req['length']!=spec()['length_m']:
            raise ValueError('Unsupported Sudo bend dimensions')
        add_solid(g.model.occ)
    elif req['source']=='cylinder':
        D=positive(req['diameter'],'Diameter');L=positive(req['length'],'Length');g.model.occ.addCylinder(0,0,0,0,0,L,D/2)
    else:
        g.option.setString('Geometry.OCCTargetUnit','M');g.model.occ.importShapes(str(Path(req['path']).resolve()))
    g.model.occ.synchronize();vols=g.model.getEntities(3)
    if len(vols)!=1:raise ValueError('Exactly one closed fluid solid is required')
    v=int(vols[0][1]);ids=sorted(abs(t) for d,t in g.model.getBoundary(vols,oriented=False) if d==2)
    if len(set(ids))!=len(ids) or set(ids)!={int(t) for d,t in g.model.getEntities(2)}:raise ValueError('Unsupported internal/duplicate CAD surfaces')
    faces=[]
    for t in ids:
        center=list(g.model.occ.getCenterOfMass(2,t));label='face_'+str(t);typ='wall'
        if req['source']=='cylinder':
            if g.model.getType(2,t)=='Plane':
                typ='inlet' if abs(center[2])<1e-8*max(1,L) else 'outlet';label=typ
            else:label='wall_'+str(t)
        if req['source']=='sudo90':
            from .unified_sudo import face_name
            label,typ=face_name(g.model.getType(2,t),center)
        faces.append(dict(id=str(t),label=label,suggested=typ,area=float(g.model.occ.getMass(2,t)),center=center,type=g.model.getType(2,t)))
    return dict(volume=v,volume_m3=float(g.model.occ.getMass(3,v)),faces=faces,bounds=list(g.model.getBoundingBox(3,v)),gmsh_version=g.__version__)


def nodes(g):
    tags,x,_=g.model.mesh.getNodes();tags=np.asarray(tags);o=np.argsort(tags);tags=tags[o];X=np.asarray(x).reshape(-1,3)[o]
    if len(tags)==0 or len(np.unique(tags))!=len(tags):raise ValueError('Missing/duplicate mesh nodes')
    def index(c,w):
        c=np.asarray(c).reshape(-1,w);i=np.searchsorted(tags,c)
        if np.any(i>=len(tags)) or not np.array_equal(tags[i],c):raise ValueError('Missing mesh node')
        return i.astype(np.int32)
    return X,index


def surface_polygons(g,tag,index):
    types,_,cc=g.model.mesh.getElements(2,int(tag));out=[]
    for k,c in zip(types,cc):
        if k==2:out.append(index(c,3))
        elif k==3:out.append(index(c,4))
        else:raise ValueError(f'Unsupported surface element {k}: use first order triangles/quads')
    if not out:raise ValueError('No surface elements on '+str(tag))
    return out


def surface(g,tag,index):
    out=[]
    for q in surface_polygons(g,tag,index):
        if q.shape[1]==3:out.append(q)
        else:
            q=q[np.arange(len(q))[:,None],(q.argmin(1)[:,None]+np.arange(4))%4];out.extend((q[:,[0,1,2]],q[:,[0,2,3]]))
    return np.concatenate(out)


def volume(g,index,cap):
    types,ets,cc=g.model.mesh.getElements(3);chunks=[];parent=[];counts={};total=0
    for k,et,c in zip(types,ets,cc):
        k=int(k)
        if k not in NODES:raise ValueError('Only linear tetrahedron/prism/pyramid/hex parents: '+str(k))
        if not len(et):continue
        total+=len(et)*{4:1,5:6,6:3,7:2}[k]
        if total>cap:raise ValueError('Tetrahedron cap exceeded before conversion')
        qual=np.asarray(g.model.mesh.getElementQualities(et,'minSICN'))
        if not np.isfinite(qual).all() or (qual<=0).any():raise ValueError(f'Invalid Gmsh parent element type {k}: {int(np.sum(~np.isfinite(qual)|(qual<=0)))}/{len(qual)} invalid; minSICN={float(np.min(qual)):.6g}. Reduce layer total thickness or increase smoothing rings.')
        t=split(k,index(c,NODES[k]));counts[str(k)]=len(et);chunks.append(t);parent.append(np.full(len(t),k,dtype=np.uint8))
    if not chunks:raise ValueError('No volume elements')
    return np.concatenate(chunks).astype(np.int32),np.concatenate(parent),counts


def cylinder_distances(meta,req):
    """Exact distances inside the generated z-axis cylinder (not imported CAD).

    Use the actual CAD face classification, never a guessed numeric face tag.
    The lateral field has no z dependence. The planar cap fields use z only.
    Gmsh MathEval accepts sqrt and ordinary arithmetic; avoid sampled Distance.
    """
    if req['source']!='cylinder':return {}
    R=positive(req['diameter'],'Diameter')/2;L=positive(req['length'],'Length')
    kinds={}
    for face in meta['faces']:
        typ=face['suggested'];tag=str(face['id'])
        if typ in kinds:raise ValueError('Unexpected generated cylinder face classification')
        if typ=='wall' and face['type']!='Cylinder':raise ValueError('Expected cylindrical side face')
        if typ in ('inlet','outlet') and face['type']!='Plane':raise ValueError('Expected planar cylinder end cap')
        kinds[typ]=tag
    if set(kinds)!={'wall','inlet','outlet'}:raise ValueError('Expected one cylinder wall and two end caps')
    r=f'(sqrt(x*x+y*y)-({R:.17g}))';z=f'(z-({L:.17g}))'
    return {kinds['wall']:f'sqrt({r}*{r})',kinds['inlet']:'sqrt(z*z)',kinds['outlet']:f'sqrt({z}*{z})'}


def mesh_sizes(g,h,local,box=None,threads=4,exact_distances=None,analytic_kind='analytic_cylinder',ahmed=None):
    g.option.setNumber('Mesh.ElementOrder',1);g.option.setNumber('Mesh.Algorithm',6);g.option.setNumber('Mesh.Algorithm3D',1)
    g.option.setNumber('General.NumThreads',threads);g.option.setNumber('Mesh.MeshSizeMax',h)
    g.option.setNumber('Mesh.MeshSizeMin',min([h]+[float(v) for v in local.values() if float(v)>0]+([float(box['h'])] if box else []))*.1)
    for k in ('Mesh.MeshSizeFromPoints','Mesh.MeshSizeFromCurvature','Mesh.MeshSizeExtendFromBoundary'):g.option.setNumber(k,0)
    f=g.model.mesh.field;ids=[];exact_distances=exact_distances or {};policy={}
    for name,value in local.items():
        v=float(value)
        if not math.isfinite(v) or v<0:raise ValueError('Invalid local h')
        if 0<v<h:
            expr=exact_distances.get(str(name))
            if expr is not None:
                d=f.add('MathEval');f.setString(d,'F',expr)
                policy[str(name)]={'kind':analytic_kind,'expression':expr}
            else:
                d=f.add('Distance');f.setNumbers(d,'SurfacesList',[int(name)]);f.setNumber(d,'Sampling',40)
                policy[str(name)]={'kind':'sampled_CAD','sampling':40}
            t=f.add('Threshold');f.setNumber(t,'InField',d)
            print('LOCAL_SIZE_FIELD',name,policy[str(name)],'h_wall',v,'h_bulk',h,'dist_min',v,'dist_max',max(4*v,h),flush=True)
            for k,x in dict(SizeMin=v,SizeMax=h,DistMin=v,DistMax=max(4*v,h)).items():f.setNumber(t,k,x)
            ids.append(t)
    if box:
        v=positive(box['h'],'Box h');a=np.asarray(box['lo'],float);b=np.asarray(box['hi'],float)
        if a.shape!=(3,) or b.shape!=(3,) or not np.isfinite([a,b]).all() or not (b>a).all():raise ValueError('Invalid bulk refinement box')
        t=f.add('Box');f.setNumber(t,'VIn',min(h,v));f.setNumber(t,'VOut',h)
        for ax,lo,hi in zip('XYZ',a,b):f.setNumber(t,ax+'Min',float(lo));f.setNumber(t,ax+'Max',float(hi))
        f.setNumber(t,'Thickness',h);ids.append(t)
    if ahmed:
        from .ahmed_mesh import sizing
        policy['ahmed']=sizing(g,*ahmed,h,ids)
    if ids:t=f.add('Min');f.setNumbers(t,'FieldsList',ids);f.setAsBackgroundMesh(t)
    return policy


def layer_groups(specs,meta):
    groups={};known={f['id'] for f in meta['faces']}
    if set(specs)-known:raise ValueError('Unknown layer face')
    for tag,row in specs.items():
        if not row.get('enabled'):continue
        first=positive(row['first'],'First layer height');ratio=positive(row['ratio'],'Layer growth');n=integer(row['layers'],'Layers',1,50)
        if not 1<=ratio<=3:raise ValueError('Layer ratio must be 1–3')
        thickness=first*sum(ratio**j for j in range(n));groups.setdefault((first,ratio,n,thickness),[]).append(int(tag))
    return groups


def plugin_layers(g,meta,specs,smoothing=6):
    groups=layer_groups(specs,meta)
    if not groups:return
    smoothing=integer(smoothing,'Layer smoothing rings',1,50)
    if not str(g.__version__).startswith('5.') or not hasattr(g.plugin,'setNumbers'):
        raise RuntimeError('3D layer insertion requires Gmsh 5 with the plugin.setNumbers API. Check the selected mesher Python and its Gmsh version: '+str(g.__version__))
    p=g.plugin;name='BoundaryLayer'
    for (first,ratio,n,total),ids in groups.items():
        # NumExactLayers protects HEIGHTS during compression, not layer count.
        # Protect the first requested height; allow later layers to compress.
        # The requested number comes from the geometric sum for Thickness.
        # HighOrder defaults to 1; do not set the optional option on older builds.
        print('BL_GROUP',ids,'first_height_m',first,'requested_layers',n,'ratio',ratio,'total_thickness_m',total,'smoothing_rings',smoothing,'protected_layers',1,'gmsh',g.__version__,flush=True)
        try:
            p.setNumbers(name,'Volumes',[meta['volume']]);p.setNumbers(name,'Surfaces',ids)
            for k,v in dict(Size=first,Ratio=ratio,Thickness=total,SmoothingLayers=smoothing,NumExactLayers=1).items():
                print('BL_OPTION',k,v,flush=True);p.setNumber(name,k,v)
            print('BL_INSERT_BEGIN',ids,flush=True);p.run(name);print('BL_INSERT_END',ids,flush=True)
        except Exception as e:
            raise RuntimeError(f'Gmsh BoundaryLayer plugin failed for faces {ids}: {e}. Check the first height, total thickness and smoothing rings; see BL_OPTION/BL_INSERT_BEGIN above.') from e


def observed_layers(g,X,index,specs):
    active={str(k):v for k,v in specs.items() if v.get('enabled')}
    if not active:return {}
    kinds,_,cc=g.model.mesh.getElements(3)
    blocks={int(k):index(c,NODES[int(k)]) for k,c in zip(kinds,cc) if int(k) in (5,6)}
    polys={tag:[p for block in surface_polygons(g,tag,index) for p in block] for tag in active}
    return measure_columns(X,blocks,polys,active)


def save_preview(out,X,faces,meta):
    mapping={str(i+1):str(f['id']) for i,f in enumerate(meta['faces'])};meta['preview_ids']=mapping
    np.savez_compressed(out/'preview.npz',X=X,**{'face_'+i:faces[k] for i,k in mapping.items()});write(out/'geometry.json',meta)


def from_import(g,req,out):
    path=Path(req['path']).resolve();scale=positive(req.get('scale',1),'Import unit scale');cap=integer(req.get('cap',500000),'Cell cap',1,10000000)
    if path.suffix.lower()=='.npz':X,E,faces=load_npz(path,scale=scale);source={}
    else:
        g.open(str(path));X,ix=nodes(g);X*=scale;E,parent,source=volume(g,ix,cap);faces={}
        for _,tag in g.model.getPhysicalGroups(2):
            name=g.model.getPhysicalName(2,tag)
            if not name or name in faces:raise ValueError('Every physical group must have a unique name')
            faces[name]=np.concatenate([surface(g,t,ix) for t in g.model.getEntitiesForPhysicalGroup(2,tag)])
    if len(E)>cap:raise ValueError('Cell cap exceeded')
    E,faces,audit=audit_mesh(X,E,faces);meta=dict(source=req['source'],signature=mesh_fingerprint(path),faces=[dict(id=n,label=n,suggested='inlet' if n.lower().startswith('in') else 'outlet' if n.lower().startswith('out') else 'wall',area=r['area'],type='Mesh patch') for n,r in audit['faces'].items()],audit=audit,parent_counts=source)
    if req.get('ahmed_archive'):
        from .ahmed_mesh import KINDS
        if set(faces)!=set(KINDS) or len(E)!=613056:raise ValueError('Wrong Ahmed A8 archive')
        for f in meta['faces']:f['suggested']=KINDS[f['label']]
    save_raw(out/'raw.npz',X,E,faces);save_preview(out,X,faces,meta);write(out/'mesh_report.json',audit)


def benchmark(req,out):
    root=Path(req['solver_root']);kind=req.get('benchmark','laminar');cfg=read(root/'cases_unified'/f'{kind}_pipe.case');path=(root/Path(cfg['mesh'])).resolve();X,E,faces=load_npz(path,cfg['boundaries']);E,faces,audit=audit_mesh(X,E,faces)
    meta=dict(source='benchmark',benchmark=kind,signature=mesh_fingerprint(path),reference=cfg.get('reference'),faces=[dict(id=n,label=n,suggested='inlet' if b['type']=='velocity_inlet' else 'outlet' if b['type']=='pressure_outlet' else 'wall',area=audit['faces'][n]['area'],type='Mesh patch',bc=b) for n,b in cfg['boundaries'].items()],audit=audit)
    if req.get('ahmed_archive'):
        from .ahmed_mesh import KINDS
        if set(faces)!=set(KINDS) or len(E)!=613056:raise ValueError('Wrong Ahmed A8 archive')
        for f in meta['faces']:f['suggested']=KINDS[f['label']]
    save_raw(out/'raw.npz',X,E,faces);save_preview(out,X,faces,meta);write(out/'mesh_report.json',audit)


def cad_scan(g,req,out):
    meta=cad_model(g,req);meta['source']=req['source'];meta['source_settings']={k:req.get(k) for k in ('path','diameter','length')};meta['signature']=mesh_fingerprint(req['path']) if req['source']=='cad' else None
    # Cylinder preview size uses transverse dimension so even long pipes display correctly.
    b=np.array(meta['bounds']);d=b[3:]-b[:3];h=max(min(d[d>0])/12,np.linalg.norm(d)/120)
    if req['source'] in ('cylinder','sudo90'):h=min(h,float(req['diameter'])/5)
    mesh_sizes(g,h,{f['id']:.032 for f in meta['faces'] if f['label'].startswith('body_')} if req['source']=='ahmed25' else {});g.model.mesh.generate(2);X,ix=nodes(g);faces={f['id']:surface(g,f['id'],ix) for f in meta['faces']};save_preview(out,X,faces,meta)


def cad_mesh(g,req,out):
    old=read(out/'geometry.json');meta=cad_model(g,req)
    if req['source']=='cad' and mesh_fingerprint(req['path'])!=old.get('signature'):raise ValueError('CAD changed: scan again')
    if old.get('freecad') and (len(old['faces'])!=len(meta['faces']) or any(
            a['type']!=b['type'] or not np.allclose(a['center'],b['center'],rtol=1.e-9,atol=1.e-10)
            for a,b in zip(old['faces'],meta['faces']))):
        raise ValueError('CAD faces changed since selection. Rebuild the design and check the ports.')
    if old.get('source_settings')!={k:req.get(k) for k in ('path','diameter','length')}:raise ValueError('Geometry settings changed: scan again')
    if [x['id'] for x in old['faces']]!=[x['id'] for x in meta['faces']] or not np.allclose([x['area'] for x in old['faces']],[x['area'] for x in meta['faces']],rtol=1e-10,atol=0):raise ValueError('CAD face identity changed: scan again')
    h=positive(req['h'],'Bulk mesh h');cap=integer(req['cap'],'Cell cap',1,10000000)
    # All raw surfaces remain distinct physical entities, even when grouped for BCs later.
    for f in meta['faces']:
        t=int(f['id']);g.model.setPhysicalName(2,g.model.addPhysicalGroup(2,[t]),'face_'+str(t))
    v=meta['volume'];g.model.setPhysicalName(3,g.model.addPhysicalGroup(3,meta.get('volumes',[v])),'fluid')
    distances=cylinder_distances(meta,req)
    if req['source']=='sudo90':
        from .unified_sudo import sizing_fields
        distances=sizing_fields(meta,req['local'])
    if req['source']=='ve_step':
        from .step_mesh import distances as step_distances
        distances=step_distances(meta)
        for f in meta['faces']:
            if f['suggested']=='slip' and req.get('layers',{}).get(f['id'],{}).get('enabled'):
                raise ValueError('Slip sides cannot have wall layers')
    policy=mesh_sizes(g,h,req['local'],req.get('box'),integer(req.get('mesh_threads',4),'Mesh threads',1,64),exact_distances=distances,analytic_kind='analytic_step' if req['source']=='ve_step' else 'analytic_bend' if req['source']=='sudo90' else 'analytic_cylinder',ahmed=(meta,req) if req['source']=='ahmed25' else None);g.model.mesh.generate(3)
    g.write(str(out/'gmsh_bulk.msh'));print('MESH_BULK_READY',out/'gmsh_bulk.msh',flush=True)
    plugin_layers(g,meta,req.get('layers',{}),req.get('layer_smoothing',6));g.write(str(out/'gmsh_final.msh'));print('MESH_HYBRID_READY',out/'gmsh_final.msh',flush=True)
    X,ix=nodes(g);print('MESH_CHECK_PARENTS_AND_SPLIT',flush=True);E,parent,counts=volume(g,ix,cap)
    print('MESH_PARENT_COUNTS',counts,flush=True);measured=observed_layers(g,X,ix,req.get('layers',{}))
    # Non-tet parents must split with consistent positive orientation. Never hide an inverted child.
    dd=det(X[E]);bad=(parent!=4)&(dd<=0)
    if bad.any():raise ValueError(f'{int(bad.sum())} inverted layer child tetrahedra after conformal subdivision (min determinant {float(dd[bad].min()):.6g}). Reduce layer thickness or increase smoothing rings.')
    faces={f['id']:surface(g,f['id'],ix) for f in meta['faces']};E,faces,audit=audit_mesh(X,E,faces)
    if abs(audit['volume_m3']/meta['volume_m3']-1)>.08:raise ValueError('Mesh volume differs from CAD by >8%; refine geometry mesh')
    # Verify selected surfaces actually border non-tet parents, including earlier layer passes.
    local=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]]);ff=np.sort(E[:,local].reshape(-1,3),axis=1);o=np.lexsort(ff.T[::-1]);q=ff[o];same=(q[1:]==q[:-1]).all(1);ext=~(np.r_[False,same]|np.r_[same,False]);index={tuple(f):i//4 for f,i in zip(q[ext],o[ext])}
    for f in meta['faces']:
        name=f['id'];r=audit['faces'][name];r['CAD_area']=f['area']
        if abs(r['area']/f['area']-1)>.12:raise ValueError('Surface area differs from CAD by >12%: '+name)
        if req.get('layers',{}).get(name,{}).get('enabled'):
            owners=[index[tuple(x)] for x in faces[name]];coverage=float(100*np.mean(parent[owners]!=4));r['layer_parent_coverage_pct']=coverage;r['requested_layer']=req['layers'][name]
            r.update(measured.get(name,{}));print('BL_MEASURED',name,r,flush=True)
            if coverage<99.:raise ValueError(f'Boundary layer coverage for face {name}: {coverage:.2f}%; layer insertion not accepted. See BL_MEASURED above.')
    audit['local_size_policy']=policy
    if req['source']=='ahmed25':
        from .ahmed_mesh import wall_stats
        audit['body_centroid_distance_m']=wall_stats(meta,faces,index,E,X)
        print('AHMED_BODY_CENTROID_M quantiles 0 10 50 90 100',audit['body_centroid_distance_m'],flush=True)
    if req['source']=='cylinder':
        side=next(f['id'] for f in meta['faces'] if f['suggested']=='wall')
        rows=pipe_wall_bins(X,E,faces[side],index,float(req['diameter']),float(req['length']))
        filename='axial_wall_mesh.csv';write_wall_bins(out/filename,rows)
        audit['pipe_axial_wall_audit']={'file':filename,'bin_width_D':.5,'note':'Face-centroid bin assignment; edge length is mean of the three triangle edges; tet distance measured normal to the actual planar wall face.'}
        print('PIPE_WALL_AXIAL_AUDIT',out/filename,flush=True)
    audit.update(parent_counts=counts,layer_child_tets=int((parent!=4).sum()),gmsh_version=g.__version__,multi_spec_experimental=len(layer_groups(req.get('layers',{}),meta))>1,requested_bulk_h_m=h,requested_surface_h_m=req['local'],requested_internal_box=req.get('box'),requested_layers=req.get('layers',{}),layer_smoothing_rings=req.get('layer_smoothing',6),layer_measurement_note='Actual parent heights: opposing-face centroid separation projected on local face normal; solver centroid_distance_m is the adjacent child tet centroid distance. Min/median/max in that order.')
    save_raw(out/'raw.npz',X,E,faces);write(out/'mesh_report.json',audit)


def pipe_wall_bins(X,E,faces,index,D,L):
    """Report tangential wall size and normal tet centroid spacing separately.

    No assumed y+ or layer thickness is used. Half-diameter bins can reveal
    axial bands even when the whole-wall mean looks satisfactory.
    """
    D=positive(D,'Diameter');L=positive(L,'Length')
    X=np.asarray(X);E=np.asarray(E);faces=np.asarray(faces)
    tri=X[faces];owner=np.array([index[tuple(sorted(f))] for f in faces],dtype=np.int64)
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);mag=np.linalg.norm(normal,axis=1)
    if np.any(mag<=0):raise ValueError('Degenerate wall triangle in axial audit')
    area=mag/2;z=tri.mean(axis=1)[:,2]/D
    edge=np.linalg.norm(tri[:,[1,2,0]]-tri,axis=2).mean(axis=1)
    dist=abs(np.einsum('ij,ij->i',X[E[owner]].mean(1)-tri[:,0],normal/mag[:,None]))
    nb=max(1,int(math.ceil(2*L/D-1e-10)));which=np.clip(np.floor(2*z).astype(int),0,nb-1)
    rows=[]
    for j in range(nb):
        sel=which==j
        row={'start_D':j/2,'end_D':min((j+1)/2,L/D),'faces':int(sel.sum()),'wall_area_m2':float(area[sel].sum())}
        for key,values in [('wall_edge_m',edge),('tet_centroid_distance_m',dist)]:
            for q in (10,50,90):row[f'{key}_p{q}']=float(np.percentile(values[sel],q)) if sel.any() else None
            row[key+'_area_weighted_mean']=float(np.average(values[sel],weights=area[sel])) if sel.any() else None
        rows.append(row)
    return rows


def write_wall_bins(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['scan','mesh']);p.add_argument('request',type=Path);a=p.parse_args();req=read(a.request);out=a.request.parent
    if req.get('structured') and req['source']=='ve_step':
        from . import step_mesh
        step_mesh.run(req,out,a.action=='scan')
    elif req.get('structured'):
        from . import symmetric_mesh
        symmetric_mesh.run(req,out,a.action=='scan')
    elif req['source']=='benchmark':
        if a.action!='scan':raise ValueError('Benchmark already meshed')
        benchmark(req,out)
    elif req['source']=='import' and Path(req['path']).suffix.lower()=='.npz':from_import(None,req,out)
    else:
        try:import gmsh as g
        except (ImportError,OSError) as e:raise RuntimeError('Gmsh not available in selected mesher Python: '+str(e)) from e
        g.initialize([],readConfigFiles=False)
        try:
            g.option.setNumber('General.Terminal',1);print('GMSH_VERSION',g.__version__,'API',g.__file__,flush=True)
            if req['source']=='import':from_import(g,req,out)
            elif a.action=='scan':cad_scan(g,req,out)
            else:cad_mesh(g,req,out)
        finally:g.finalize()
    if (out/'raw.npz').is_file():
        from .solver_adapter import write_mesh_vtu
        X,E,_=load_npz(out/'raw.npz');write_mesh_vtu(out/'mesh.vtu',X,E)
    print('MESH_STAGE_READY',a.action,out,flush=True)
if __name__=='__main__':main()
