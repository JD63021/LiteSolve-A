#!/usr/bin/env python3
"""Internal pre-run native assembly audit: actual CPU and GPU kernels on a tiny tet."""
import ctypes as ct,json,sys,os
import numpy as np
from scipy.sparse import csr_matrix
from native_a4_adaptive import ElementParams,Desc,desc,ptr
from pathlib import Path
cfg=json.loads(Path(sys.argv[1]).read_text())
if cfg.get("turbulence_model")!="ktau_sst":raise ValueError("Expected k-tau SST")
backends=('cpu',) if '--cpu-only' in sys.argv else ('cpu','gpu')
root=Path(__file__).resolve().parent/'build'
libs={b:ct.CDLL(str(root/('libtau11_audit.so' if b=='cpu' else 'librans_a4_adaptive_full32_wall_split.so'))) for b in backends}
from tau_control import configure_floor
from types import SimpleNamespace
for b,lib in libs.items():
    limit=configure_floor(SimpleNamespace(lib=lib),cfg,float(cfg.get('perf13_length_m',1.))/float(cfg.get('perf13_speed_m_s',1.)))
    assert lib.ahmed11_reciprocal_tau()==1 and lib.rans_is_cuda()==int(b=='gpu')
P=ct.c_void_p;I=ct.c_int
X=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype='f4');n=4;nu=float(cfg['nu']);par=ElementParams(nu,float(cfg['graddiv']),float(cfg['supg']),float(cfg['pspg']),1)
D=np.full(27,.08,dtype='f4')
def call(lib,mode,U,K,Tau,mask=0,light=0,split=False):
    U,K,Tau=[np.ascontiguousarray(z,np.float32) for z in (U,K,Tau)]
    cells=np.array([[0,1,2,3,mask]],dtype='i4');M=csr_matrix(np.ones((4,4),np.float32));M.data[:]=0;keep=[];d=desc(M,keep);rhs=np.zeros(n,np.float32);num=np.zeros(n,np.float32);den=np.zeros(n,np.float32);msg=ct.create_string_buffer(1024)
    fn=lib.rans_scalar_variant;fn.argtypes=[I,I,P,P,P,P,P,P,ElementParams,Desc,I,P,P,P,P,I,P,I];fn.restype=I
    args=(n,1,ptr(cells),ptr(X),ptr(U),ptr(K),ptr(Tau),ptr(D),par,d,mode,ptr(M.data),ptr(rhs),ptr(num),ptr(den),light)
    if split:
        group=np.zeros(1,np.int32)
        lib.rans_scalar_split.argtypes=fn.argtypes[:-2]+[P,I,P,I,P,I]
        code=lib.rans_scalar_split(*args,None,27,ptr(group),int(mask==0),msg,1024)
    else:code=fn(*args,msg,1024)
    if code:raise RuntimeError(msg.value.decode())
    if mode==2:return num/den
    return M.toarray(),rhs

def project(lib,U,K,Tau,mask=0,light=0):
    U,K,Tau=[np.ascontiguousarray(z,np.float32) for z in (U,K,Tau)]
    cells=np.array([[0,1,2,3,mask]],dtype='i4');num=np.zeros(n,np.float32);den=np.zeros(n,np.float32);msg=ct.create_string_buffer(1024);fn=lib.rans_nut_project;fn.argtypes=[I,I]+[P]*6+[ElementParams,I,P,I,P,P,P,I];fn.restype=I
    code=fn(n,1,ptr(cells),ptr(X),ptr(U),ptr(K),ptr(Tau),ptr(D),par,light,None,27,ptr(num),ptr(den),msg,1024)
    if code:raise RuntimeError(msg.value.decode())
    return num/den

def compare(a,b,label):
    a=np.asarray(a);b=np.asarray(b);assert np.isfinite(a).all() and np.isfinite(b).all();err=np.linalg.norm(a-b)/max(np.linalg.norm(a),np.linalg.norm(b),1e-30)
    if err>5e-5:raise RuntimeError(f'{label}: relative error {err}')
    print('KTAU_AUDIT PASS',label,'relative',err,flush=True)

# Constant fields, zero velocity: exact row sums, zero production, known viscosity.
U=np.zeros(12);K=np.full(n,.04);Tau=np.full(n,.05);vol=1./6
om=1/max(.05,limit);k=.04;dist=D[0];a11=np.sqrt(k)/(.09*om*dist);a12=500*nu/(dist*dist*om);a13=4*.856*k/(1e-10*dist*dist);F1=np.tanh(min(max(a11,a12),a13,10.)**4);beta=.075*F1+.0828*(1-F1)
for b,lib in libs.items():
    for mode,react in [(0,.09*om),(1,0.)]:
        A,f=call(lib,mode,U,K,Tau);rows=A@np.ones(n)
        if mode==0:
            compare(rows,np.full(n,react*vol/4),b+' exact k reaction')
            assert np.linalg.norm(f)<1.e-12
        else:
            # Uniform k and tau in a stationary fluid. Tau has a beta source
            # with no reaction. A direct omega equation would fail this check.
            assert np.linalg.norm(rows)<1.e-7
            compare(f,np.full(n,beta*vol/4),b+' exact tau source')
    compare(call(lib,2,U,K,Tau),K/om,b+' exact eddy viscosity');compare(project(lib,U,K,Tau),K/om,b+' exact dedicated viscosity')
    probe=np.full(n,.5*limit)
    compare(project(lib,U,K,probe),K*limit,b+' configured tau bound')
# Nonconstant tau/k with positive and negative cross gradients; BF3 and bulk.
U=np.ascontiguousarray(np.array([[.3,.2,.1],[.6,.1,-.2],[.4,-.1,.1],[.8,.2,.2]]).T.ravel());K=np.array([.04,.08,.06,.05]);
for Tau in (1./np.array([20.,32.,24.,26.]),1./np.array([32.,20.,28.,26.])):
    for mask in (0,1):
        for backend,lib in libs.items():
            for mode in (0,1):
                a,f=call(lib,mode,U,K,Tau,mask,1);assert np.isfinite(a).all() and np.isfinite(f).all() and np.all(np.diag(a)>0)
            compare(call(lib,2,U,K,Tau,mask,1),project(lib,U,K,Tau,mask,1),backend+' baseline vs dedicated nut')
        if 'gpu' in libs:
            for mode in (0,1):
                a,f=call(libs['cpu'],mode,U,K,Tau,mask,1);b,g=call(libs['gpu'],mode,U,K,Tau,mask,1);compare(a,b,f'CPU/GPU matrix mode {mode} mask {mask}');compare(f,g,f'CPU/GPU rhs mode {mode} mask {mask}')
            compare(project(libs['cpu'],U,K,Tau,mask,1),project(libs['gpu'],U,K,Tau,mask,1),'CPU/GPU dedicated nut')
print('KTAU_NATIVE AUDIT PASS',backends)

# WF1 patch test on z=0 face, centroid y=1/4. Compare the integrated
# FE load (SUPG sums to zero) to independent scipy inversion and quadrature.
from scipy.optimize import brentq
from scipy.integrate import quad
def reference(yp):
    def Y(u):
        t=.4*u
        return u+np.exp(-2.2)*(np.expm1(t)-t-.5*t*t-t**3/6)
    def inv(y):
        return brentq(lambda u:Y(u)-y,0.,60.)
    def integrand(y):
        t=.4*inv(y)
        D=1/(1+.4*np.exp(-2.2)*(np.expm1(t)-t-t*t/2))
        return D*(1-D)*(1-y/(4*yp))**2
    return inv(yp),quad(integrand,0,yp,epsabs=1e-11)[0]
par.nu=1.e-4
K=np.full(4,10.)
Tau=np.full(4,.001)
for backend,lib in libs.items():
    fn=lib.rans_set_wf1
    fn.argtypes=[I]
    fn.restype=I
    def set_mode(m):
        if fn(m)!=0:raise RuntimeError("WF1 mode upload failed")
    if fn(2)==0:raise RuntimeError("Invalid WF1 mode accepted")
    for yp in [1.,30.,50.,100.,150.,200.,300.]:
        up,integ=reference(yp)
        fr=yp*par.nu/.25
        U=np.zeros(12)
        U[:4]=fr*up
        set_mode(0)
        m0,b0=call(lib,0,U,K,Tau,8,1)
        set_mode(1)
        m1,b1=call(lib,0,U,K,Tau,8,1)
        ms,bs=call(lib,0,U,K,Tau,8,1,True)
        if not (np.allclose(ms,m1,atol=2.e-6,rtol=2.e-5) and np.allclose(bs,b1,atol=1.e-13,rtol=5.e-5)):
            raise RuntimeError("WF1 split wall kernel differs from direct assembly")
        expected=vol*3.*fr**3*integ
        err=abs(b1.sum()/expected-1.)
        if not (err<5.e-4 and abs(b0.sum())<1e-12 and np.array_equal(m0,m1)):
            raise RuntimeError(f'WF1 load or matrix mismatch {backend} {yp} {err} {b1.sum()} {expected}')
        print('WF1 load PASS',backend,'y+',yp,'relative',float(err))
    U[3]+=0.25
    for mask in [0,8,8|128,9]:
        for mode in (0,1,2):
            set_mode(0)
            a=call(lib,mode,U,K,Tau,mask)
            set_mode(1)
            b=call(lib,mode,U,K,Tau,mask)
            if mask==8 and mode==0:
                # Uniform simple shear. The retained outer fraction is 27/64.
                # Match the altered centroid speed at the same y.
                speed=U[:4].mean()
                y=brentq(lambda y:reference(y)[0]*y*par.nu/.25-speed,1.,1000.)
                expected=vol*3.*(y*par.nu/.25)**3*reference(y)[1]
                if not np.isclose(b[1].sum(),expected+27./64*a[1].sum(),rtol=6.e-4,atol=1.e-9):
                    raise RuntimeError('WF1 shear replacement mismatch')
            else:
                for l,r in zip(a,b):
                    if not np.allclose(l,r,rtol=1.e-5,atol=1.e-10):raise RuntimeError('WF1 isolation failure')
    set_mode(0)
    print('WF1 shear replacement and isolation PASS',backend)

# At frozen fields the assembled load must be affine in alpha, including
# the partially capped case. This also tests the split wall kernel.
for backend,lib in libs.items():
    setter=lib.rans_set_alpha
    setter.argtypes=[ct.c_float]
    setter.restype=ct.c_int
    for bad in (-.01,1.01,np.nan,np.inf):
        if setter(bad)==0:raise RuntimeError('Accepted invalid alpha')
    for kval in (10.,.00001):
        K=np.full(4,kval)
        def frozen(a):
            if setter(a):raise RuntimeError('Alpha setup')
            return call(lib,0,U,K,Tau,8,1,True)
        A,b=frozen(0.)
        C,d=frozen(1.)
        if np.array_equal(b,d):raise RuntimeError('Degenerate blend probe')
        for a in (.25,.5,.75):
            M,r=frozen(a)
            compare(M,A,backend+' unchanged k operator')
            compare(r,(1.-a)*b+a*d,backend+' alpha='+str(a))
    if setter(0.):raise RuntimeError('Alpha reset')
    print('ALPHA_AUDIT PASS',backend)

# Exercise the actual momentum assembly and the bootstrap pressure pointer.
# Smooth wall z=0, tangential velocity (1,0), affine p=px*x+py*y+pz*z+c.
def pg_probe(lib,mode,pressure):
    cells=np.array([[0,1,2,3,8]],dtype='i4')
    u=np.zeros(12,'f4');u[:4]=1.
    k=np.full(4,.00375,'f4');nut=np.zeros(4,'f4')
    p=np.array(pressure,'f4')
    lib.rans_pg_set.argtypes=[I,I,P]
    if lib.rans_pg_set(mode,4,ptr(p)):raise RuntimeError('Cannot stage PG')
    blocks=[csr_matrix(np.ones(sh,'f4')) for sh in [(12,12),(4,12),(4,12),(12,4),(4,4)]]
    for m in blocks:m.data[:]=0.
    keep=[];d=(Desc*5)(*[desc(m,keep) for m in blocks]);vals=(P*5)(*[ptr(m.data) for m in blocks])
    rhs=np.zeros(12,'f4');w=np.zeros((4,8),'f4');msg=ct.create_string_buffer(1024)
    lib.rans_flow.argtypes=[I,I,P,P,P,P,P,ElementParams,ct.POINTER(Desc),ct.POINTER(P),P,P,P,I]
    if lib.rans_flow(4,1,ptr(cells),ptr(X),ptr(u),ptr(nut),ptr(k),par,d,vals,ptr(rhs),ptr(w),msg,1024):
        raise RuntimeError(msg.value.decode())
    return np.concatenate([m.data for m in blocks]),rhs.reshape(3,4),w[3]
from scipy.integrate import quad
for name,lib in libs.items():
    b,r,w=pg_probe(lib,0,[0,0,0,0])
    assert w[4]>0 and w[3]==1.
    sp=lambda a:a+np.exp(-2.2)*(np.expm1(.4*a)-.4*a-(.4*a)**2/2-(.4*a)**3/6)
    up=1./float(w[4])
    L=.25*quad(sp,0,up)[0]/(up*sp(up))
    for mode,p,g in [(2,[0,0,0,9],[0,0,0]),(1,[0,.125,.25,0],[.125,0,0]),
                     (2,[4,4.125,4.25,-10],[.125,.25,0]),(2,[0,-.125,0,7],[-.125,0,0])]:
        B,R,W=pg_probe(lib,mode,p)
        shear=w[5]*w[:3]-L*np.array(g)
        np.testing.assert_allclose(W[5]*W[:3],shear,rtol=2e-5,atol=1.e-8)
        np.testing.assert_allclose(W[4]**2,np.linalg.norm(shear),rtol=2e-5)
        np.testing.assert_allclose(R-r,L*np.outer(g,[1,1,1,0])/6,rtol=2e-5,atol=1.e-8)
        np.testing.assert_allclose(B,b,rtol=1e-5,atol=1e-7)
    if lib.rans_pg_set(0,4,None):raise RuntimeError('PG reset failed')
    print('WALL_PG_AUDIT PASS',name,'moment, sign, projection, gauge, stress, load and frozen blocks')

# Enayet two-layer cell average in the actual split-wall scalar path.
probe=np.r_[np.ones(4),np.zeros(8)]
kk=np.full(4,.00375);tt=np.full(4,.04)
for backend,lib in libs.items():
    setint=lib.set_integrated
    setint.argtypes=[I];setint.restype=I
    if setint(0):raise RuntimeError('Cannot reset integrated k')
    basek=call(lib,0,probe,kk,tt,8,1,True)
    baset=call(lib,1,probe,kk,tt,8,1,True)
    if setint(1):raise RuntimeError('Cannot activate integrated k')
    try:
        km,kb=call(lib,0,probe,kk,tt,8,1,True)
        kt,bt=call(lib,1,probe,kk,tt,8,1,True)
        if np.linalg.norm(kb-basek[1])<1.e-10 or not np.isfinite(km).all():raise RuntimeError('Integrated production did not activate')
        compare(kt,baset[0],backend+' unchanged tau matrix')
        compare(bt,baset[1],backend+' unchanged tau load')
        if backend=='cpu':expected_k=km,kb
        else:
            compare(km,expected_k[0],'integrated k matrix')
            compare(kb,expected_k[1],'integrated k load')
    finally:setint(0)
    print('ENAYET_INTEGRATED PASS',backend)
