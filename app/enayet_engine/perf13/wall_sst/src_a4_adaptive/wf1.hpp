// SPDX-License-Identifier: GPL-3.0-or-later
// Included in rn. WF1 modifies only the k equation RHS. No new unknowns.
#pragma once
static float wf1_host=0;
#ifdef __CUDACC__
__device__ __constant__ float wf1_device;
#endif
extern "C" int rans_set_alpha(float mode){
    if(!(mode>=0.f && mode<=1.f))return -1;
#ifdef __CUDACC__
    auto rc=cudaMemcpyToSymbol(wf1_device,&mode,sizeof(mode));
    if(rc!=cudaSuccess)return int(rc);
#endif
    wf1_host=mode;
    return 0;
}
extern "C" int rans_set_wf1(int mode){
    return (mode==0 || mode==1)?rans_set_alpha(float(mode)):-1;
}
RD float wf1_alpha(){
#ifdef __CUDA_ARCH__
    return wf1_device;
#else
    return wf1_host;
#endif
}
// Inner slab mean of nu_t*(du/dy)^2. y+=S(u+) from the same Spalding
// law as tet::wallstate. Constant total shear gives nu_t/nu=S'-1.
// Transform to u+ so the quadrature resolves the near-wall peak at high y+.
// Slice area A(y)=A(0)*(1-y/H)^2, H=4*yc, inner volume/tet volume=37/64.
RD float wf1_slab(float speed,float fr,float yc,float nu){
    if(!(speed>1.e-10f && fr>0.f))return 0.f;
    const float x[6]={.1252334085f,.3678314990f,.5873179543f,.7699026742f,.9041172564f,.9815606342f};
    const float w[6]={.2491470458f,.2334925365f,.2031674267f,.1600783285f,.1069393260f,.0471753364f};
    const float half=.5f*speed/fr, yp=yc*fr/nu;
    float sum=0;
    for(int i=0;i<6;++i){
        for(int sign=-1;sign<=1;sign+=2){
            float u=half*(1.f+sign*x[i]), t=.4f*u;
            float rem=fmaxf(0.f,expm1f(fminf(t,80.f))-t-.5f*t*t);
            if(t<.25f)rem=t*t*t*(1.f/6.f+t*(1.f/24.f+t*(1.f/120.f+t/720.f)));
            const float A=.11080315836f; // exp(-2.2)
            float y=u+A*fmaxf(0.f,rem-t*t*t/6.f), d=.4f*A*rem;
            float area=1.f-.25f*fminf(y/yp,1.f);
            sum+=w[i]*area*area*(d/(1.f+d));
        }
    }
    return (48.f/37.f)*(fr*fr*fr/yc)*half*sum;
}
struct WF1K { V n; float slab; float alpha; };
RD WF1K wf1_init(const Work &w,Params p,int mode){
    WF1K z{};
    // Corner tets with multiple wall faces require a partition. Keep WF0 there.
    if(mode!=0 || w.nf!=1 || p.bf!=1 || w.f[0].free_slip || wf1_alpha()==0.f)return z;
    auto s=wallstate(w.g,w.f,1,0,w.u,w.k,p);
    z.n=w.f[0].n;
    z.slab=wf1_slab(s.speed,s.fr,w.f[0].y,p.nu);
    z.alpha=wf1_alpha();
    return z;
}
// Replace the subvolume share of |P_t (grad u + grad u^T) n|^2.
// Preserve other strain components, outer share and original local SST cap.
// This is a volume blend, not a geometric subdivision of the FE basis.
RD float wf1_pk(const WF1K &z,const float gu[3][3],float nt,float pm,float cap){
    if(z.alpha==0.f)return fminf(nt*pm,cap);
    V a{};
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)a[i]+=(gu[i][j]+gu[j][i])*z.n[j];
    float an=dot(a,z.n);
    for(int i=0;i<3;i++)a[i]-=an*z.n[i];
    const float share=37.f/64.f;
    float shear=fminf(pm,dot(a,a));
    const float wf1=fminf(nt*(pm-share*shear)+share*z.slab,cap);
    if(z.alpha==1.f)return wf1;
    // Blend the two individually limited sources at identical frozen fields.
    return (1.f-z.alpha)*fminf(nt*pm,cap)+z.alpha*wf1;
}
