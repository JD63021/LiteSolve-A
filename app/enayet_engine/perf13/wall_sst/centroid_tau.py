"""Off-wall P1 timescale penalty. Startup audit is independent of native assembly."""
import ctypes as ct
import numpy as np

def install(native, owners, slots, areas, distances, gamma):
    P=ct.c_void_p
    fn=native.lib.rans_tau_centroid_setup
    fn.argtypes=[ct.c_int]*3+[P]*4+[ct.c_int]
    fn.restype=ct.c_int
    v=[np.ascontiguousarray(owners,'i4'),np.ascontiguousarray(slots,'i4'),
       np.ascontiguousarray(gamma*areas/distances,'f4')]
    if not (len(owners)==len(slots)==len(areas)==len(distances) and np.all(distances>0)):
        raise ValueError('Invalid centroid geometry')
    native.check(fn(native.n,native.ne,len(owners),*[P(a.ctypes.data) for a in v],native.msg,1024))

def reference(H,F,data):
    # Independent check of all sixteen coefficients and all four source entries per face.
    E,areas,y,gamma,nu,nut,omega=data
    if not H.has_sorted_indices:raise ValueError('Unsorted tau graph')
    nt=nut[E].astype(float).mean(axis=1)
    weight=gamma*areas*(nu+0.5*nt)/y
    target=1./np.maximum(omega.astype(float),1.e-8)
    n=H.shape[0]
    keys=np.repeat(np.arange(n,dtype=np.int64),np.diff(H.indptr))*n+H.indices
    row=np.repeat(E.astype(np.int64),4,axis=1)
    col=np.tile(E,(1,4))
    q=row*n+col
    pos=np.searchsorted(keys,q)
    if not np.array_equal(keys[pos],q):raise ValueError('Incomplete centroid graph')
    np.add.at(H.data,pos,weight[:,None]/16.)
    np.add.at(F,E,(weight*target)[:,None]/4.)
    print('TAU_CENTROID first assembly | faces',len(E),'| sum of weights',weight.sum(),
          '| sum of loads',weight@target,flush=True)

def check_geometry(m,gamma,nu):
    """Verify face slots, P1 owner load and constant consistency without a flow solve."""
    import dcc_geometry as dc
    from scipy.sparse import coo_matrix
    from host_memory import wall_keys
    g=dc.setup(m)
    keys=wall_keys(g.mask)
    slots=np.searchsorted(keys,4*g.owner+g.opp)
    assert np.array_equal(keys[slots],4*g.owner+g.opp)
    keep=g.phys
    faces=g.E[g.owner[keep]]
    area=g.area[keep]
    distance=g.height[keep]*.25
    assert np.all(distance>0) and len(np.unique(slots[keep]))==len(m['traction_faces'])
    assert not np.intersect1d(slots[keep],slots[~keep]).size
    H=coo_matrix((np.zeros(16*len(faces),np.float32),
                 (np.repeat(faces,4,axis=1).ravel(),np.tile(faces,(1,4)).ravel())),shape=(g.n,g.n)).tocsr()
    rhs=np.zeros(g.n,np.float32)
    nut=np.linspace(0,10*nu,g.n)
    reference(H,rhs,(faces,area,distance,gamma,nu,nut,np.full(len(faces),2.)))
    load=gamma*area*(nu+.5*nut[faces].mean(1))/distance
    assert np.isclose(H.sum(),load.sum(),rtol=2.e-6)
    assert np.isclose(rhs.sum(),.5*load.sum(),rtol=2.e-6)
    err=np.linalg.norm(H@np.full(g.n,.5)-rhs)/np.linalg.norm(rhs)
    if err>2.e-6:raise ValueError('Constant tau centroid penalty check failed')
    print('TAU_CENTROID constant field PASS | relative residual',err,'| physical faces',len(faces),
          '| excluded slip faces',int((~keep).sum()),'| inlet nodes',len(np.unique(m['inlet_faces'])))
