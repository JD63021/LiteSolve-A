"""Backend-neutral tetrahedral boundary registry. Mesh coordinates in metres.
Pressure outlet is the existing natural zero-traction condition, not nodal p=0.
"""
import numpy as np
from collections import defaultdict
from dcc_geometry import loc,key

def exterior(E):
    f=np.sort(E[:,loc].reshape(-1,3),axis=1)
    order=np.lexsort(f.T[::-1]); f=f[order]
    eq=np.all(f[1:]==f[:-1],axis=1)
    if np.any(eq[1:]&eq[:-1]):raise ValueError('Nonmanifold tetrahedral face')
    keep=~(np.r_[False,eq]|np.r_[eq,False]); ids=order[keep]
    return f[keep],ids//4,ids%4

def geometry(X,E,F,owner):
    a,b,c=X[F].transpose(1,0,2); av=np.cross(b-a,c-a)*.5
    A=np.linalg.norm(av,axis=1)
    if np.any(A<=0):raise ValueError('Degenerate face')
    n=av/A[:,None]; d=X[F].mean(1)-X[E[owner]].mean(1)
    sign=np.sign(np.einsum('ij,ij->i',n,d))
    if np.any(sign==0):raise ValueError('Degenerate owner tetrahedron')
    return A,n*sign[:,None]

def components(F):
    """Edge-connected components; touching only at a vertex is not connectivity."""
    parent=np.arange(len(F)); edges={}
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,f in enumerate(F):
        for a,b in ((f[0],f[1]),(f[0],f[2]),(f[1],f[2])):
            edge=tuple(sorted((int(a),int(b))))
            if edge in edges:parent[find(i)]=find(edges[edge])
            else:edges[edge]=i
    groups=defaultdict(list)
    for i in range(len(F)):groups[find(i)].append(i)
    return [np.array(v) for v in groups.values()]

def prepare(X,E,patch_faces,bc):
    X=np.ascontiguousarray(X,dtype=float); E=np.ascontiguousarray(E,dtype=np.int32).copy()
    det=np.linalg.det(X[E[:,1:]]-X[E[:,:1]])
    if np.any(det==0):raise ValueError('Degenerate tetrahedron')
    E[det<0,1:3]=E[det<0,1:3][:,::-1]
    F,owner,opp=exterior(E); n=len(X); lookup={tuple(f):i for i,f in enumerate(F)}
    if set(patch_faces)!=set(bc):raise ValueError('Every named patch needs exactly one BC')
    seen=set(); groups=defaultdict(list); ports=[]; assigned=np.zeros(n,bool)
    U=np.zeros((n,3)); K=np.zeros(n); T=np.zeros(n)
    for name,spec in bc.items():
        typ=spec['type']; pf=np.sort(np.asarray(patch_faces[name],dtype=np.int32),axis=1)
        if not len(pf):raise ValueError('Empty patch '+name)
        try: ids=np.array([lookup[tuple(f)] for f in pf])
        except KeyError as e:raise ValueError('Not an exterior face in '+name) from e
        if len(set(ids))!=len(ids) or seen.intersection(ids):raise ValueError('Overlapping face labels '+name)
        seen.update(ids);groups[typ].append(pf)
        if typ=='wall':continue
        if typ not in ('plug_normal','pressure_outlet'):raise ValueError('Unsupported BC '+typ)
        if typ=='pressure_outlet' and float(spec.get('pressure',0))!=0:raise ValueError('Only zero natural traction is implemented')
        for j,sel in enumerate(components(pf)):
            f=pf[sel]; own=owner[ids[sel]]; a,norm=geometry(X,E,f,own)
            port=dict(name=name,component=j+1,type=typ,faces=f,owner=own,area=a,normals=norm)
            if typ=='plug_normal':
                speed=float(spec['speed']);I=float(spec.get('intensity',.05));ell=float(spec['length_scale'])
                if not np.isfinite([speed,I,ell]).all() or min(speed,I,ell)<=0:raise ValueError('Positive inlet speed, intensity and length scale required')
                nodes,inv=np.unique(f,return_inverse=True); inv=inv.reshape(f.shape)
                # Area-weighted vertex normal, separately for each connected component.
                av=np.zeros((len(nodes),3));np.add.at(av,inv.ravel(),np.repeat(a[:,None]*norm,3,axis=0))
                mag=np.linalg.norm(av,axis=1)
                if np.any(mag<=1e-12*np.max(mag)):raise ValueError('Ambiguous inlet vertex normal '+name)
                v=-speed*av/mag[:,None]
                q=-np.sum(a*np.einsum('ij,ij->i',v[inv].mean(1),norm))
                if q<=0:raise ValueError('Non-inward inlet '+name)
                # On curved P1 traces this preserves prescribed integrated normal flow.
                v*=speed*a.sum()/q
                k=1.5*(I*speed)**2; tau=.09**.25*ell/np.sqrt(k)
                overlap=assigned[nodes]
                if overlap.any() and not (np.allclose(U[nodes[overlap]],v[overlap],rtol=1e-10,atol=1e-12) and np.allclose(K[nodes[overlap]],k) and np.allclose(T[nodes[overlap]],tau)):
                    raise ValueError('Conflicting inlet values at shared nodes '+name)
                U[nodes]=v;K[nodes]=k;T[nodes]=tau;assigned[nodes]=True
                face_un=np.einsum('fja,fa->fj',v[inv],norm)
                if np.max(face_un)>=0:raise ValueError('Inlet vertex trace not inward; refine/split sharp patch '+name)
                port.update(speed=speed,target_flux=-speed*a.sum(),max_normal_error=float(np.max(abs(face_un+speed))),k=k,tau=tau)
            ports.append(port)
    if len(seen)!=len(F):raise ValueError('Unassigned exterior faces')
    for t in ('wall','plug_normal','pressure_outlet'):
        if not groups[t]:raise ValueError('Missing '+t)
    w,fi,fo=(np.vstack(groups[t]).astype('i4') for t in ('wall','plug_normal','pressure_outlet'))
    if np.intersect1d(fi,fo).size:raise ValueError('Inlet/outlet share nodes; insert a transition patch')
    K[~assigned]=np.mean(K[assigned]);T[~assigned]=np.mean(T[assigned])
    return dict(X=X,E=E,wall_faces=w,traction_faces=w,turbulence_wall_faces=w,inlet_faces=fi,outlet_faces=fo,inlet_velocity=U.copy(),initial_velocity=U.copy(),inlet_k_nodes=K,inlet_tau_nodes=T,ports=ports)

def diagnostics(m,g,u,p):
    rows=[]
    for port in m['ports']:
        F=port['faces'];own=port['owner'];a=port['area'];normal=port['normals']
        v=u[F].copy(); slots=g.slot[own]; take=slots>=0
        if take.any():
            j=(g.E[own[take],:,None]==F[take,None,:]).argmax(1)
            v[take]=np.einsum('fijk,fik->fij',g.L[slots[take,None],j],v[take])
        un=np.einsum('fja,fa->fj',v,normal); q=float(np.sum(a*un.mean(1)))
        r=dict(name=port['name'],component=port['component'],type=port['type'],area=float(a.sum()),flux=q,pressure=float(np.average(p[F].mean(1),weights=a)),reverse_face_area_fraction=float(np.sum(a[un.mean(1)<0])/a.sum()) if port['type']=='pressure_outlet' else float(np.sum(a[un.mean(1)>0])/a.sum()))
        if 'target_flux' in port:r.update(target_flux=float(port['target_flux']),normal_error_max=float(np.max(abs(un+port['speed']))))
        rows.append(r)
    qi=-sum(r['flux'] for r in rows if r['type']=='plug_normal');qo=sum(r['flux'] for r in rows if r['type']=='pressure_outlet')
    return dict(ports=rows,Qin=qi,Qout=qo,flux_error_pct=100*(qo-qi)/qi)
