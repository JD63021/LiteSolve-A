// Host/device two-layer k budget for single-wall tetrahedra.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// PERF10 uses double precision in the direct wall scalar kernel.
static bool integrated_on=false;
#ifdef __CUDACC__
__device__ __constant__ int integrated_device;
#endif
extern "C" int set_integrated(int state){
    if(state!=0 && state!=1)return -1;
#ifdef __CUDACC__
    const auto rc=cudaMemcpyToSymbol(integrated_device,&state,sizeof(int));
    if(rc!=cudaSuccess)return int(rc);
#endif
    integrated_on=(state==1);
    return 0;
}
RD bool active_budget(){
#ifdef __CUDA_ARCH__
    return integrated_device!=0;
#else
    return integrated_on;
#endif
}
struct TwoLayer {bool active; double P, sink;};
RD TwoLayer wall_k_budget(const Work& w,Params p,int mode){
    if(!active_budget() || mode!=0 || w.nf!=1 || p.bf!=1 || w.f[0].free_slip) return {};
    const auto state=wallstate(w.g,w.f,1,0,w.u,w.k,p);
    double kc=0;
    for(int j=0;j<4;++j)kc+=0.25*w.k[j];
    kc=fmax(1.e-12,kc);
    const double ut=state.fr, uk=sqrt(.3*kc), H=4.*w.f[0].y;
    const double kap=.4,nu=p.nu;
    // larger intersection of U+=y+ and U+=log(y+)/0.4+5.5
    constexpr double ystar=11.635056668061782;
    const double yv=ystar*nu/uk;
    const double a=fmin(1.,yv/H),b=1.-a;
    // Average of 1/y over the turbulent part, normalized by the full tet volume.
    const double J=(3./H)*fmax(0.,-log(a)-b-.5*b*b);
    const double eps=(1.-b*b*b)*2.*nu*kc/(yv*yv)+uk*uk*uk*J/kap;
    const double P=ut*ut*ut*ut*J/(kap*uk);
    return {true,fmin(P,10.*eps),eps/kc};
}
