import ctypes as ct
from pathlib import Path
import numpy as np
from a4_adaptive import AdaptiveSampler,ptr,contiguous,P
class CachedSampler(AdaptiveSampler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.interval=int(self.c.get('adaptive_geometry_refresh',100));assert self.interval>0
        self.step=0;nf=len(self.we)
        self.ref=np.zeros(nf);self.ce=np.full((nf,30),-2,np.int32);self.cb=np.zeros((nf,30,4))
        self.cachelib=ct.CDLL(str(Path(__file__).resolve().parent/'build/libnewton_adaptive_sampler.so'))
        self.cachelib.a7_adaptive_sample.argtypes=[ct.c_int]+[P]*11+[ct.c_double,P]+[ct.c_double]*4+[ct.c_int,P,P,ct.c_int,P,P,P]
        self.cachelib.a7_adaptive_sample.restype=ct.c_int
        print('PERF12 Spalding fitNewton64 | CPU threads',self.threads,'| A7 geometry cache interval',self.interval,'host bytes',self.ref.nbytes+self.ce.nbytes+self.cb.nbytes,flush=True)
    def compute(self,u,k,commit=False,upload=True):
        u=contiguous(u,'f8');k=contiguous(k,'f8');states=np.zeros((len(self.we),8));diag=np.zeros((len(self.we),9));lag=self.lag
        refresh=self.step==0 or (commit and self.step%self.interval==0)
        if refresh:
            print('A7_RAY_REFRESH production_step',self.step+1,flush=True)
        if self.cachelib.a7_adaptive_sample(len(self.we),*[ptr(a) for a in (self.X,self.E,self.g,self.n,self.adj,self.mask,self.we,self.wo,self.phys,u)],ptr(k),self.c['nu'],ptr(lag),self.low,self.high,self.target,self.maxdist,self.threads,ptr(states),ptr(diag),int(refresh),ptr(self.ref),ptr(self.ce),ptr(self.cb)):
            raise RuntimeError('Adaptive wall sampler returned invalid state')
        if upload:
            uploaded=np.ascontiguousarray(states,dtype=np.float32)
            if not np.isfinite(uploaded).all(): raise FloatingPointError("Nonfinite adaptive state")
            code=self.set(len(self.lookup),ptr(self.lookup),len(uploaded),ptr(uploaded))
            if code:raise RuntimeError('Adaptive native state upload failed: '+str(code))
        if commit:self.lag=states[:,4].copy();self.step+=1
        return states,diag
