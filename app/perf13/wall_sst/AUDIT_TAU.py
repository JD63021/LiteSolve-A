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
def call(lib,mode,U,K,Tau,mask=0,light=0):
    U,K,Tau=[np.ascontiguousarray(z,np.float32) for z in (U,K,Tau)]
    cells=np.array([[0,1,2,3,mask]],dtype='i4');M=csr_matrix(np.ones((4,4),np.float32));M.data[:]=0;keep=[];d=desc(M,keep);rhs=np.zeros(n,np.float32);num=np.zeros(n,np.float32);den=np.zeros(n,np.float32);msg=ct.create_string_buffer(1024)
    fn=lib.rans_scalar_variant;fn.argtypes=[I,I,P,P,P,P,P,P,ElementParams,Desc,I,P,P,P,P,I,P,I];fn.restype=I
    code=fn(n,1,ptr(cells),ptr(X),ptr(U),ptr(K),ptr(Tau),ptr(D),par,d,mode,ptr(M.data),ptr(rhs),ptr(num),ptr(den),light,msg,1024)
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
