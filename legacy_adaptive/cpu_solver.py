"""FP64 CPU SIMPLE comparison of DCC metrics on the archived 50D pipe."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('OMP_NUM_THREADS','6')
from pathlib import Path
import argparse,ctypes as ct,json,subprocess,time
import numpy as np
from scipy.sparse import csr_matrix,bsr_matrix,coo_matrix
from scipy.sparse.linalg import LinearOperator, cg
from dcc_geometry import setup,audit,local_velocity
from wall_distance import evaluate
from boundary_conditions import diagnostics
from dcc_geometry import trace
import hashlib
from scipy.sparse.linalg import splu
try:
    import pyamg
except ImportError:
    pyamg=None
base=Path(__file__).resolve().parent
P=ct.c_void_p
def ptr(v):
    assert v.flags.c_contiguous and v.dtype in (np.int32,np.float64)
    return P(v.ctypes.data)
class Mesh(ct.Structure):
    _fields_=[(k,ct.c_int) for k in 'n ne nf dcc'.split()]+[(k,P) for k in
        'X E slot mask L links wids rp ci pos M rhs states stat'.split()]+[('nu',ct.c_double),('penalty',ct.c_double),('distance',P),('offset',P),('gamma',ct.c_double)]
def mv(M,x):return np.einsum('nij,nj->ni',M,x)
def graph(E,n):
    # Bound temporary memory when building the nodal graph.
    A=csr_matrix((n,n),dtype=bool)
    for start in range(0,len(E),150000):
        v=E[start:start+150000]
        B=coo_matrix((np.ones(v.size*4,bool),(v.repeat(4,axis=1).ravel(),np.tile(v,(1,4)).ravel())),shape=(n,n)).tocsr()
        A=A.maximum(B)
    A.sort_indices()
    rp=A.indptr;ci=A.indices
    diag=np.flatnonzero(ci==np.repeat(np.arange(n),np.diff(rp)))
    return rp,ci,diag

def ordered_nodes(rp,ci,fixed):
    # Greedy coloring of the reduced structural graph, as on the GPU.
    col=np.full(len(fixed),-1,np.int32)
    for i in np.flatnonzero(~fixed.astype(bool)):
        used=set(col[ci[rp[i]:rp[i+1]]])
        c=0
        while c in used:c+=1
        col[i]=c
    return np.argsort(col,kind='stable').astype('i4')

class Test:
 def __init__(self,m,c,metric):
    self.c=c;self.metric=metric;self.dcc=True
    self.g=g=setup(m);self.info=audit(g);print('GEOMETRY',self.info,flush=True)
    self.lib=lib=ct.CDLL(str(base/'build'/(self.metric+'.so')));lib.check_p1.restype=ct.c_double
    for f in [lib.flow,lib.predictor,lib.fgs,lib.scalar,lib.positions]:f.restype=None
    n=g.n;self.boundary=m
    self.dist,self.off,info=evaluate(g.X,g.E,g.W,g.mask,threads=int(os.environ['OMP_NUM_THREADS']))
    self.info.update(info)
    self.rp,self.ci,self.diag=graph(g.E,n)
    self.pos=np.empty((len(g.E),16),'i4')
    self.M=np.empty((len(self.ci),19));self.rhs=np.empty((n,3))
    self.states=np.empty((len(g.W),8));self.stat=np.empty((0,192))
    self.mesh=Mesh(n,len(g.E),len(g.links),1,*[ptr(a) for a in
      [g.X,g.E,g.slot,g.mask,g.L,g.links,g.wids,self.rp,self.ci,self.pos,self.M,self.rhs,self.states,self.stat]],c['nu'],c['dcc_penalty'],ptr(self.dist),ptr(self.off),c['tau_gamma'] if c['tau_condition']=='centroid' else 0.)
    self.obj=ct.pointer(self.mesh)
    lib.positions(self.obj,ptr(self.pos))
    self.U=m['initial_velocity'].astype(float,order='C');self.p=np.zeros(n)
    self.K=np.full(n,c['inlet_k'],float);self.T=np.full(n,c['inlet_tau'],float)
    self.inlet=ii=np.zeros(n,bool);ii[m['inlet_faces']]=True
    self.K[ii]=m['inlet_k_nodes'][ii];self.T[ii]=m['inlet_tau_nodes'][ii]
    self.wall=w=np.zeros(n,bool);w[g.W[g.phys]]=True
    self.nodes=g.W[g.phys].ravel()
    self.den=np.bincount(self.nodes,weights=np.repeat(g.area[g.phys],3),minlength=n)
    self.fixed=[ii.astype('i4'),(ii|w).astype('i4') if c['tau_condition']=='strong' else ii.astype('i4')]
    order=ordered_nodes(self.rp,self.ci,self.fixed[0])
    self.order=[order,order if c['tau_condition']=='centroid' else ordered_nodes(self.rp,self.ci,self.fixed[1])]
    self.fi=m['inlet_faces'];self.fo=m['outlet_faces'];self.u_fixed=self.U[ii].copy();self.k_fixed=self.K[ii].copy();self.t_fixed=self.T[ii].copy()
    self.val=np.empty(len(self.ci));self.f=np.empty(n)
    self.B=None;self.pc=None
    self.nt=np.zeros(n)
    if c['start']=='plug':
        self.nt=self.scalar(2);self.start=0
    else:
        with np.load(c['start'],allow_pickle=False) as cp:
            for name in ('E','X'):
                if hashlib.sha256(m[name].tobytes()).hexdigest()!=str(cp[name+'_sha256']):raise ValueError('restart mesh mismatch')
            self.start=int(cp['it'])
            u,p,k,tau,nt=(cp[q].astype(float,order='C') for q in ('u','p','k','tau','nut'))
            if str(cp['wall_normal'])!='dcc':raise ValueError('Expected DCC coefficients')
            for x,y in [(u,self.U),(k,self.K),(tau,self.T)]:
                if not np.allclose(x[ii],y[ii],rtol=2e-6,atol=1e-10):raise ValueError('inlet mismatch')
                x[ii]=y[ii]
            self.U,self.p,self.K,self.T,self.nt=u,p,k,tau,nt
    self.U[~ii]-=mv(g.kernel[~ii],self.U[~ii])
    check=lib.check_p1(self.obj,ptr(self.U),ptr(self.nt),ptr(self.K))
    assert check<1e-10,check
    self.info['moment_quad_max_abs']=check
    print('P1 moment quadrature error',check,flush=True)
 def scalar(self,mode,bc=None):
    self.lib.scalar(self.obj,ptr(self.U),ptr(self.K),ptr(self.T),mode,ptr(self.val),ptr(self.f),ptr(self.nt))
    if mode==2:return self.f/self.val[:self.g.n]
    y=(self.K if mode==0 else self.T).copy()
    if mode==1 and self.c["tau_condition"]=="strong":y[self.wall&~self.inlet]=bc[self.wall&~self.inlet]
    self.lib.fgs(self.obj,ptr(self.val),ptr(self.f),ptr(y),ptr(self.fixed[mode]),self.c['scalar_sweeps'],ptr(self.order[mode]))
    return y
 def assemble(self,init):
    self.lib.flow(self.obj,ptr(self.U),ptr(self.nt),ptr(self.K),int(init))
    if self.B is None:
        n=self.g.n
        B=bsr_matrix((self.M[:,15:18].copy()[:,None,:],self.ci,self.rp),shape=(n,3*n))
        self.B=B.tocsr();self.B.eliminate_zeros()
        self.BT=self.B.T.tocsr()
    a=self.M[self.diag,:9].reshape(-1,3,3)
    if self.dcc:
        a+=np.maximum(1e-10,np.linalg.norm(a,axis=(1,2)))[:,None,None]*self.g.kernel
        self.M[self.diag,:9]=a.reshape(-1,9)
    a[self.inlet]=np.eye(3)
    return a
 def step(self,it):
    g=self.g;n=g.n;c=self.c;M=self.M
    a=self.assemble(False)
    inv=np.linalg.inv(a)
    sym=(a+a.transpose(0,2,1))*.5
    if it==1 or it%25==0:
        eig=np.linalg.eigvalsh(sym)[:,0]
        if eig.min()<=0:raise ValueError(('nonpositive momentum block',eig.min(),eig.argmin()))
    Q=np.linalg.inv(sym);Q[self.inlet]=0;inv[self.inlet]=0
    old=self.U.copy();norms=np.empty(2);res=np.empty(n)
    self.lib.predictor(self.obj,ptr(self.U),ptr(self.p),ptr(inv),c['momentum_sweeps'],ct.c_double(c['momentum_damping']),ptr(norms),ptr(res),ptr(self.order[0]))
    C=csr_matrix((M[:,18].copy(),self.ci,self.rp),shape=(n,n))
    def action(v):return C@v+self.B@mv(Q,(self.BT@v).reshape(n,3)).ravel()
    A=LinearOperator((n,n),matvec=action,dtype=float)
    if self.pc is None or (it-1)%c['amg_rebuild_every']==0:
        Qs=bsr_matrix((Q,np.arange(n,dtype='i4'),np.arange(n+1,dtype='i4')),shape=(3*n,3*n))
        S=(C+self.B@(Qs.tocsr()@self.BT)).tocsr()
        S=(S+S.T)*.5
        S.eliminate_zeros();S.sort_indices()
        if pyamg is not None:
            pc=pyamg.ruge_stuben_solver(S,max_coarse=96)
            self.pc=pc.aspreconditioner(cycle='V')
            print('Schur AMG sizes', [q.A.shape[0] for q in pc.levels],flush=True)
        else:
            if n>20000:raise RuntimeError('Install pyamg for meshes above 20000 nodes')
            lu=splu(S.tocsc());self.pc=LinearOperator(S.shape,matvec=lu.solve,dtype=float)
            print('Schur sparse LU preconditioner (small test fallback)',flush=True)
    count=[]
    dp,code=cg(A,res,rtol=c['pressure_rtol'],atol=0,maxiter=c['pressure_maxiter'],M=self.pc,callback=lambda _:count.append(1))
    pres=float(np.linalg.norm(res-action(dp))/max(np.linalg.norm(res),1e-30))
    if code<0:raise ValueError('PCG failed')
    dp*=c['pressure_relaxation']
    self.U-=mv(Q,(self.BT@dp).reshape(n,3))
    self.U[:]=old+c['flow_relaxation']*(self.U-old);self.p+=c['flow_relaxation']*dp
    dU=np.linalg.norm(self.U-old)/np.linalg.norm(self.U)
    om=self.states[g.phys,7]
    num=np.bincount(self.nodes,weights=np.repeat(g.area[g.phys]*np.log(np.maximum(1e-8,om)),3),minlength=n)
    tb=np.exp(-num/np.maximum(self.den,1.e-30))
    if c['tau_condition']=='strong':self.T[self.wall&~self.inlet]=tb[self.wall&~self.inlet]
    ur=c['relaxation'];k=self.scalar(0);negk=int((k<1e-12).sum())
    dk=ur*(np.maximum(1e-12,k)-self.K);self.K+=dk
    t=self.scalar(1,tb);free=self.fixed[1]==0
    new=np.clip(t[free],np.maximum(1e-8,self.T[free]*.5),np.minimum(1e4,2*self.T[free]))
    clipped=int((new!=t[free]).sum());t[free]=new
    dt=ur*(t-self.T);self.T+=dt
    self.nt+=ur*(self.scalar(2)-self.nt)
    if not np.isfinite(self.U.sum()+self.K.sum()+self.T.sum()+self.nt.sum()) or np.max(abs(self.U))>100*max(1.,float(np.max(abs(self.u_fixed)))):raise RuntimeError(f'Diverged at {it}')
    if not (np.array_equal(self.U[self.inlet],self.u_fixed) and np.array_equal(self.K[self.inlet],self.k_fixed) and np.array_equal(self.T[self.inlet],self.t_fixed)):
        raise RuntimeError('Fixed inlet coefficients changed')
    return dict(it=it,mom_pre=norms[0],cont_pre=norms[1],dU=dU,dk=np.linalg.norm(dk)/np.linalg.norm(self.K),
                dtau=np.linalg.norm(dt)/np.linalg.norm(self.T),clipped_k=negk,limited_tau=clipped,pcg_cap=bool(code),pcg=len(count),pressure_rel=pres)
 def report(self):
    g=self.g
    a=self.assemble(False)
    norms=np.empty(2);res=np.empty(g.n)
    inv=np.linalg.inv(a);inv[self.inlet]=0
    self.lib.predictor(self.obj,ptr(self.U),ptr(self.p),ptr(inv),0,ct.c_double(0),ptr(norms),ptr(res),ptr(self.order[0]))
    d=diagnostics(self.boundary,self.g,self.U,self.p)
    d.update(trace(g,self.U,True),yplus=float(np.average(self.states[g.phys,6],weights=g.area[g.phys])))
    centre=local_velocity(g,self.U)[g.idx].mean(1)
    ut=centre-(centre*g.normals).sum(1)[:,None]*g.normals
    d.update(mom_abs=float(norms[0]),cont_abs=float(norms[1]),centroid_check=float(abs(ut-self.states[:,:3]).max()))
    assert d['centroid_check']<1e-10 and d['max_abs_vertex_un']<1e-10
    return d
