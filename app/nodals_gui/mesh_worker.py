"""Standalone Gmsh worker. Run outside the GUI process."""
import argparse,json,shutil,subprocess,sys
from pathlib import Path
import numpy as np
from .preprocess import digest,check_identity,patch_specs,make_case,remap_nodes,positive


def inspect(gmsh,step):
    gmsh.model.add('fluid');gmsh.option.setString('Geometry.OCCTargetUnit','M')
    gmsh.model.occ.importShapes(str(step));gmsh.model.occ.synchronize()
    vols=gmsh.model.getEntities(3)
    if len(vols)!=1:raise ValueError(f'Expected exactly one closed fluid solid; found {len(vols)} volumes.')
    v=int(vols[0][1]);faces=sorted({abs(int(t)) for d,t in gmsh.model.getBoundary(vols,combined=True,oriented=False,recursive=False) if d==2})
    if not faces or gmsh.model.occ.getMass(3,v)<=0:raise ValueError('Invalid fluid solid.')
    if set(faces)!={int(t) for d,t in gmsh.model.getEntities(2)}:raise ValueError('Extra or internal CAD surfaces are not supported in this single-solid version.')
    return dict(sha256=digest(step),gmsh_version=gmsh.__version__,volume=v,bounds=list(gmsh.model.getBoundingBox(3,v)),volume_m3=gmsh.model.occ.getMass(3,v),surfaces=[dict(tag=t,type=gmsh.model.getType(2,t),area=gmsh.model.occ.getMass(2,t),center=list(gmsh.model.occ.getCenterOfMass(2,t)),bounds=list(gmsh.model.getBoundingBox(2,t))) for t in faces])


def set_sizes(gmsh,h,groups=None,sizes=None):
    gmsh.option.setNumber('Mesh.ElementOrder',1);gmsh.option.setNumber('Mesh.Algorithm',6);gmsh.option.setNumber('Mesh.Algorithm3D',1)
    gmsh.option.setNumber('Mesh.MeshSizeMax',h);gmsh.option.setNumber('Mesh.MeshSizeMin',min([h]+[s for s in (sizes or {}).values() if s>0])*.1)
    gmsh.option.setNumber('Mesh.MeshSizeFromPoints',0);gmsh.option.setNumber('Mesh.MeshSizeFromCurvature',0);gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary',0)
    fields=[];field=gmsh.model.mesh.field
    for name,s in (sizes or {}).items():
        if 0<s<h:
            d=field.add('Distance');field.setNumbers(d,'SurfacesList',groups[name]);field.setNumber(d,'Sampling',30)
            t=field.add('Threshold');field.setNumber(t,'InField',d);field.setNumber(t,'SizeMin',s);field.setNumber(t,'SizeMax',h);field.setNumber(t,'DistMin',s);field.setNumber(t,'DistMax',max(4*s,h));fields.append(t)
    if fields:
        f=field.add('Min');field.setNumbers(f,'FieldsList',fields);field.setAsBackgroundMesh(f)


def elements(gmsh,dim,tag,expected,width):
    types,et,nt=gmsh.model.mesh.getElements(dim,tag)
    if list(types)!=[expected]:raise ValueError(f'Expected only linear element type {expected} at {dim}:{tag}; got {list(types)}')
    return np.asarray(nt[0],dtype=np.int64).reshape(-1,width)


def nodes(gmsh):
    tags,xyz,_=gmsh.model.mesh.getNodes();return np.asarray(tags),np.asarray(xyz).reshape(-1,3)


def boundary_arrays(gmsh,meta,tags):
    return {str(s['tag']):remap_nodes(tags,elements(gmsh,2,s['tag'],2,3),3) for s in meta['surfaces']}


def preview(gmsh,step,out):
    meta=inspect(gmsh,step);b=np.array(meta['bounds']);length=np.linalg.norm(b[3:]-b[:3]);h=positive(length/35,'Preview size')
    set_sizes(gmsh,h);gmsh.model.mesh.generate(2);tags,X=nodes(gmsh);faces=boundary_arrays(gmsh,meta,tags)
    np.savez(out/'preview.npz',X=X,**{'face_'+k:v for k,v in faces.items()});(out/'cad.json').write_text(json.dumps(meta,indent=2))
    print('CAD_SCAN',len(faces),'faces, volume',meta['volume_m3'],'m3',flush=True)


def mesh(gmsh,request):
    req=json.loads(request.read_text());out=request.parent;step=Path(req['step']);meta=inspect(gmsh,step);check_identity(req['metadata'],meta)
    settings=req['settings'];h=positive(settings['h'],'Global mesh size');groups,bcs,sizes=patch_specs(meta,req['assignments'],req['patches'],settings['model'],h)
    cfg=make_case(req.get('template',{}),settings,bcs,out)
    for name,faces in groups.items():gmsh.model.setPhysicalName(2,gmsh.model.addPhysicalGroup(2,faces),name)
    gmsh.model.setPhysicalName(3,gmsh.model.addPhysicalGroup(3,[meta['volume']]),'fluid_volume')
    set_sizes(gmsh,h,groups,sizes);gmsh.option.setNumber('General.NumThreads',min(int(settings['threads']),8));gmsh.model.mesh.generate(3)
    tags,X=nodes(gmsh);E=remap_nodes(tags,elements(gmsh,3,meta['volume'],4,4),4);faces=boundary_arrays(gmsh,meta,tags)
    patches={name:np.concatenate([faces[str(tag)] for tag in ids]) for name,ids in groups.items()}
    np.savez(out/'raw_mesh.npz',X=X,E=E,**{'patch_'+n:f for n,f in patches.items()})
    gmsh.write(str(out/'mesh.msh'));(out/'model.case').write_text(json.dumps(cfg,indent=2)+'\n');shutil.copy2(step,out/'fluid.step')
    # Use the actual solver-side importer in the solver's Python environment.
    subprocess.run([req['solver_python'],str(Path(__file__).with_name('solver_adapter.py')),req['solver_root'],str(out)],check=True)
    print('PROJECT_READY',out/'model.case',flush=True)


def geometry_mesh(gmsh, request):
    """Generate geometry-only tets and retain original CAD face IDs."""
    from .guided_core import mesh_sizes
    from .solver_adapter import write_mesh_vtu
    req=json.loads(request.read_text());out=request.parent;step=Path(req['step'])
    meta=inspect(gmsh,step);check_identity(req['metadata'],meta)
    h,sizes=mesh_sizes(meta,req['h'],req['local'])
    if req.get('structured_pipe'):
        from .pipe_demo import generate, port_names, NAME
        if step.name != NAME: raise ValueError('Structured benchmark is only available for the supplied pipe STEP.')
        if any(sizes.values()): raise ValueError('Local size controls do not apply to the structured benchmark.')
        names=port_names(meta); data,faces=generate()
        np.savez(out/'geometry.npz',**data,**{'face_'+tag:faces[name] for tag,name in names.items()})
        write_mesh_vtu(out/'mesh.vtu',data['X'],data['E']);shutil.copy2(step,out/'fluid.step')
        (out/'geometry_report.json').write_text(json.dumps(dict(nodes=len(data['X']),tets=len(data['E']),structured_pipe=True,h=h),indent=2))
        print('Structured reflection-symmetric pipe ready:',out,flush=True)
        return
    groups={'face_'+str(s['tag']):[s['tag']] for s in meta['surfaces']}
    for name,faces in groups.items():
        gmsh.model.setPhysicalName(2,gmsh.model.addPhysicalGroup(2,faces),name)
    gmsh.model.setPhysicalName(3,gmsh.model.addPhysicalGroup(3,[meta['volume']]),'fluid_volume')
    set_sizes(gmsh,h,groups,sizes);gmsh.option.setNumber('General.NumThreads',4)
    gmsh.model.mesh.generate(3)
    tags,X=nodes(gmsh);E=remap_nodes(tags,elements(gmsh,3,meta['volume'],4,4),4)
    faces=boundary_arrays(gmsh,meta,tags)
    np.savez(out/'geometry.npz',X=X,E=E,**{'face_'+k:v for k,v in faces.items()})
    gmsh.write(str(out/'mesh.msh'));write_mesh_vtu(out/'mesh.vtu',X,E)
    shutil.copy2(step,out/'fluid.step')
    (out/'geometry_report.json').write_text(json.dumps(dict(nodes=len(X),tets=len(E),h=h),indent=2))
    print('Geometry mesh ready:',out,flush=True)


def prepare_guided(request):
    """Use the existing native mesh adapter after physics and BC selection."""
    from .guided_core import prepare_arrays,case_config
    req=json.loads(request.read_text());out=request.parent;source=Path(req['source'])
    original=json.loads((source/'mesh_request.json').read_text())
    meta=original['metadata'];settings=req['settings']
    groups,bcs,_=patch_specs(meta,req['assignments'],req['patches'],settings['model'],positive(original['h'],'Mesh size'))
    cfg=case_config(settings,bcs,out)
    prepare_arrays(source/'geometry.npz',out/'raw_mesh.npz',groups)
    (out/'model.case').write_text(json.dumps(cfg,indent=2)+'\n')
    subprocess.run([req['solver_python'],str(Path(__file__).with_name('solver_adapter.py')),req['solver_root'],str(out)],check=True)
    print('PROJECT_READY',out/'model.case',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('scan','mesh','geometry-mesh','prepare-guided'));p.add_argument('path',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.mode=='prepare-guided':
        prepare_guided(a.path);return
    try:import gmsh
    except (ImportError,OSError) as e:raise SystemExit('Gmsh unavailable in GUI environment: '+str(e))
    gmsh.initialize([],readConfigFiles=False)
    try:
        if a.mode=='scan':a.out.mkdir(parents=True,exist_ok=True);preview(gmsh,a.path,a.out)
        elif a.mode=='geometry-mesh':geometry_mesh(gmsh,a.path)
        else:mesh(gmsh,a.path)
    finally:gmsh.finalize()

if __name__=='__main__':main()
