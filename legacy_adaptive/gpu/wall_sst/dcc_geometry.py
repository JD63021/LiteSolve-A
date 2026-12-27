"""Affine edge lift for the full-width Vogel–Eaton mesh. All lengths scaled by H."""
import numpy as np, json
from pathlib import Path
from types import SimpleNamespace
loc=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
def key(F,n):
    i,j,k=np.sort(F,axis=-1).T
    return (i.astype(np.int64)*n+j)*n+k

def bf3_post_geometry(m,X):
    # No DCC lifts are needed for BF3. Use the face owners saved by the generator.
    W=m['wall_faces']
    E=m['E']
    owner=m['wall_owner']
    a,b,c=X[W].transpose(1,0,2)
    vec=np.cross(b-a,c-a)
    area=np.linalg.norm(vec,axis=1)/2
    normals=vec/(2*area[:,None])
    normals*=np.sign(np.einsum('ij,ij->i',a-X[E[owner]].mean(1),normals))[:,None]
    if not np.array_equal(m['traction_faces'],W):raise ValueError('Expected all walls to use Spalding')
    return SimpleNamespace(X=X,W=W,E=E,owner=owner,phys=np.ones(len(W),bool),area=area,normals=normals)

def setup(m):
    X=np.ascontiguousarray(m['X'],float)
    E=np.ascontiguousarray(m['E'],np.int32)
    n=len(X)
    if n**3>=2**63:raise ValueError("Increase triangle key size")
    W=np.asarray(m['wall_faces'],dtype='i4')
    wk=key(W,n)
    phys=np.isin(wk,key(m['traction_faces'],n))
    keys=np.empty(4*len(E),'i8')
    for j in range(4):keys[j::4]=key(E[:,loc[j]],n)
    order=np.argsort(keys)
    ks=keys[order]
    diff=ks[1:]==ks[:-1]
    if (diff[:-1]&diff[1:]).any():raise ValueError("Nonmanifold")
    a=np.searchsorted(ks,wk)
    assert np.all(ks[a]==wk) and np.all(np.searchsorted(ks,wk,'right')==a+1)
    assert len(set(wk))==len(wk) and len(keys)-2*diff.sum()==len(wk)+len(m['inlet_faces'])+len(m['outlet_faces'])
    owner,opp=np.divmod(order[a],4)
    owner=owner.astype('i4');opp=opp.astype('i4')
    cells,idx=np.unique(owner,return_inverse=True)
    slot=np.full(len(E),-1,np.int32);slot[cells]=np.arange(len(cells))
    mask=np.zeros(len(E),'i4');np.bitwise_or.at(mask,owner,1<<opp)
    np.bitwise_or.at(mask,owner[~phys],16<<opp[~phys])
    # List each neighbouring pair once, including a pair with two corrected cells.
    ii=np.flatnonzero(diff)
    ii=ii[(slot[order[ii]//4]>=0)|(slot[order[ii+1]//4]>=0)]
    links=np.ascontiguousarray(np.c_[order[ii],order[ii+1]],np.int32)
    del keys,order,ks,diff,ii
    tri=X[W];cr=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(cr,axis=1)/2
    normals=cr/(2*area[:,None])
    anchor=X[E[owner,opp]]
    normals*=np.sign(np.einsum('fi,fi->f',tri[:,0]-anchor,normals))[:,None]
    edges=X[E[owner]]-anchor[:,None,:]
    height=np.einsum('fi,fi->f',tri[:,0]-anchor,normals)
    assert np.all(height>0)
    d=edges/height[:,None,None]
    L=np.broadcast_to(np.eye(3),(len(cells),4,3,3)).copy()
    np.add.at(L,idx,-d[:,:,:,None]*normals[:,None,None,:])
    # Remove only shared parameter modes annihilated on *all* incident tetrahedra.
    gram=np.zeros((n,3,3))
    count=np.bincount(E.ravel(),minlength=n)-np.bincount(E[cells].ravel(),minlength=n)
    gram[:]=count[:,None,None]*np.eye(3)
    np.add.at(gram,E[cells],L.swapaxes(-2,-1)@L)
    eigen,v=np.linalg.eigh(gram)
    inactive=eigen<1e-12*np.maximum(1,eigen[:,2,None])
    kernel=(v*inactive[:,None,:])@v.swapaxes(1,2)
    wids=np.full((len(cells),4),-1,'i4');wids[idx,opp]=np.arange(len(W))
    localW=(E[owner,:,None]==W[:,None,:]).argmax(axis=1)
    assert (E[owner[:,None],localW]==W).all()
    return SimpleNamespace(X=X,E=E,W=W,phys=phys,n=n,L=L,slot=slot,links=links,owner=owner,opp=opp,
        area=area,normals=normals,idx=idx,mask=mask,localW=localW,cells=cells,wids=wids,
        kernel=kernel,height=height,ndropped=int(inactive.sum()),amp=float(np.linalg.norm(d,axis=2).max()))

def faces(g):
    return g.L[g.idx[:,None],g.localW]
def audit(g):
    wall=np.einsum('fa,fjab->fjb',g.normals,faces(g))
    out=dict(nodes=g.n,tets=len(g.E),wall_plus_slip=len(g.W),physical=int(g.phys.sum()),
             corrected_tets=len(g.cells),multi_face=int(((g.wids>=0).sum(1)>1).sum()),
             interior_pairs=len(g.links),removed_modes=g.ndropped,edge_factor_max=g.amp,
             wall_normal_basis_max=float(abs(wall).max()))
    peak=0.;tj=0.;nj=0
    for h in range(0,len(g.links),30000):
        a,b=g.links[h:h+30000].T
        i=loc[a%4]; T=g.E[a[:,None]//4,i]; j=(g.E[b//4,:,None]==T[:,None,:]).argmax(1)
        assert (T==g.E[b[:,None]//4,j]).all()
        def maps(q,r):
            s=g.slot[q//4];v=g.L[s[:,None],r];v[s<0]=np.eye(3);return v
        J=maps(a,i)-maps(b,j)
        x,y,z=g.X[T].transpose(1,0,2)
        nr=np.cross(y-x,z-x);nr/=np.linalg.norm(nr,axis=1)[:,None]
        peak=max(peak,abs(np.einsum('fa,fjab->fjb',nr,J)).max())
        tj=max(tj,abs(J).max());nj+=int((abs(J).max((1,2,3))>1e-12).sum())
    out.update(interior_normal_jump_basis_max=float(peak),max_trace_jump_basis=float(tj),faces_with_jump=nj)
    assert peak<1e-10 and out['wall_normal_basis_max']<1e-10
    return out

def trace(g,u,dcc):
    """True area-weighted RMS on every trace, including the BF3 cubic (analytic moments)."""
    v=u[g.W]
    if dcc:v=np.einsum('fjab,fjb->fja',faces(g),v)
    un=np.einsum('fja,fa->fj',v,g.normals)
    alpha=np.zeros(len(v)) if dcc else -20/27*un.sum(1)
    mean=un.mean(1)+.45*alpha
    # triangle averages E[lambda_i^2]=1/6, E[lambda_i lambda_j]=1/12, E[b^2]=729/2520
    sq=(np.sum(un*un,1)+un.sum(1)**2)/12+.30*alpha*un.sum(1)+(729/2520)*alpha**2
    def rms(mask):
        if not mask.any():return None
        return float(np.sqrt(np.average(np.maximum(sq[mask],0),weights=g.area[mask])))
    floor=(g.X[g.W,1]==0).all(1)
    return dict(physical_un_rms=rms(g.phys),floor_un_rms=rms(floor),slip_un_rms=rms(~g.phys),
                left_un_rms=rms((g.X[g.W,2]==g.X[:,2].min()).all(1)),
                right_un_rms=rms((g.X[g.W,2]==g.X[:,2].max()).all(1)),
                max_abs_face_mean=float(abs(mean).max()),max_abs_vertex_un=float(abs(un).max()))
if __name__=='__main__':
    import sys
    for f in sys.argv[1:]:
        with np.load(f) as m:
            g=setup(m);stats=audit(g)
            print(f,json.dumps(stats,indent=2))
            print('Initial velocity',trace(g,m['initial_velocity'],False),trace(g,m['initial_velocity'],True))

def install(native,g,eta):
    import ctypes as ct
    ids=np.flatnonzero(np.trace(g.kernel,axis1=1,axis2=2)>.5).astype('i4')
    values=[g.slot,np.ascontiguousarray(g.L,'f4'),g.links,ids,np.ascontiguousarray(g.kernel[ids],'f4')]
    p=ct.c_void_p
    fn=native.lib.rans_dcc_install
    fn.argtypes=[ct.c_int]*4+[p]*5+[ct.c_float,p,ct.c_int]
    fn.restype=ct.c_int
    native.check(fn(len(g.E),len(g.cells),len(g.links),len(ids),*[p(a.ctypes.data) for a in values],eta,native.msg,1024))
def local_velocity(g,u):
    return np.einsum('ejab,ejb->eja',g.L,u[g.E[g.cells]])
def wall_velocity(g,u):
    return np.einsum('fjab,fjb->fja',faces(g),u[g.W])
def normal_report(g,u,dcc):
    out=trace(g,u,dcc)
    v=wall_velocity(g,u) if dcc else u[g.W]
    un=np.einsum('fja,fa->fj',v,g.normals)
    sq=(np.sum(un*un,1)+un.sum(1)**2)/12
    if not dcc:
        alpha=-20/27*un.sum(1)
        sq+=.30*alpha*un.sum(1)+(729/2520)*alpha**2
    step=(g.X[g.W,0]==0).all(1)
    out['step_un_rms']=float(np.sqrt(np.average(sq[step],weights=g.area[step])))
    return out

def probe_plan(g,m):
    # Probe tetrahedra are stored in their original local vertex order.
    ids=m['probe_ids']
    dt=np.dtype([('i','i4'),('j','i4'),('k','i4'),('l','i4')])
    def keys(x):return np.ascontiguousarray(x,'i4').view(dt).reshape(-1)
    lookup=keys(g.E[g.cells]);order=np.argsort(lookup)
    j=order[np.minimum(np.searchsorted(lookup[order],keys(ids)),len(order)-1)]
    hit=np.all(g.E[g.cells[j]]==ids,axis=1)
    return hit,g.L[j[hit]]
