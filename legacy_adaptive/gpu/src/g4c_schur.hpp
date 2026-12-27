#pragma once
// Included in simple_native.cpp after the shared numerical kernels.
namespace smp {
// B has three identical scalar graphs concatenated within each pressure row.
#ifdef __CUDACC__
__global__
#else
inline
#endif
void g4c_horizontal_schur(int nnz,const int* er,const int* col,const int* br,const int* bc,const float* b,const float* q,float* s){
#ifdef __CUDACC__
 for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<nnz;k+=blockDim.x*gridDim.x){
#else
 for(int k=0;k<nnz;++k){
#endif
 int i=er[k],j=col[k];if(i>j){int t=i;i=j;j=t;}int a=br[i],d=br[j],ni=(br[i+1]-a)/3,nj=(br[j+1]-d)/3,ae=a+ni,de=d+nj;float v=s[k];
 while(a<ae&&d<de){int x=bc[a],y=bc[d];if(x<y){++a;continue;}if(y<x){++d;continue;}const float*h=q+9*x;float z=0;for(int u=0;u<3;++u){float w=0;for(int t=0;t<3;++t)w+=h[3*u+t]*b[d+t*nj];z+=b[a+u*ni]*w;}v+=z;++a;++d;}s[k]=v;
 }
}

#ifdef __CUDACC__
__global__ void g4c_scatter(int n,const int* ids,const float* v,float* s){for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)s[ids[i]]=v[i];}
#else
inline void g4c_scatter(int n,const int* ids,const float* v,float* s){for(int i=0;i<n;++i)s[ids[i]]=v[i];}
#endif
inline void g4c_prepare(const SchurInput& in,Mat<float>& S,const Mat<float>& C,const Mat<float>& B,Buf<float>& iv,int n,float* stats){
 if(n<=0||n>INT_MAX/18||in.nc!=C.v.n||B.n!=S.n||B.m!=3*n)throw std::runtime_error("G4C incompatible Schur input");
 auto t=Clock::now();int sentinel=INT_MAX;Buf<int> failure(1,&sentinel);if(in.H)g4b::upload(iv.p,in.H,9*n);sync();stats[0]=elapsed(t);
 t=Clock::now();launch_nodal_inverse(n,iv.p,iv.p,iv.p+9*n,failure.p);int bad;failure.get(&bad);if(bad!=INT_MAX)throw std::runtime_error("G4C invalid nodal inverse at free node "+std::to_string(bad/4)+" code "+std::to_string(bad%4));stats[1]=elapsed(t);
 t=Clock::now();Buf<int> er(S.v.n,in.er),cs(in.nc,in.cslots);sync();stats[2]=elapsed(t);
 t=Clock::now();S.v.set(nullptr);
#ifdef __CUDACC__
 if(in.nc)g4c_scatter<<<(in.nc+127)/128,128>>>(in.nc,cs.p,C.v.p,S.v.p);
 // C contribution is initialized in S; each Schur thread reads/writes only its own slot.
 if(S.v.n)g4c_horizontal_schur<<<(S.v.n+127)/128,128>>>(S.v.n,er.p,S.c.p,B.r.p,B.c.p,B.v.p,iv.p+9*n,S.v.p);ck(cudaGetLastError());
#else
 g4c_scatter(in.nc,cs.p,C.v.p,S.v.p);g4c_horizontal_schur(S.v.n,er.p,S.c.p,B.r.p,B.c.p,B.v.p,iv.p+9*n,S.v.p);
#endif
 sync();stats[3]=elapsed(t);
#ifdef __CUDACC__
 stats[5]=(in.H?72.f*n:0.f)+4.f*(1.f+er.n+cs.n);stats[6]=4.f;
#endif
 if(in.refS&&in.refInv){
  std::vector<float> hs(S.v.n),hi(iv.n);S.v.get(hs.data());iv.get(hi.data());
  auto rel=[](const std::vector<float>& v,const float* ref){float a=0,b=0;for(size_t i=0;i<v.size();++i){float d=v[i]-ref[i];a+=d*d;b+=ref[i]*ref[i];}return sqrtf(a/std::max(b,1.17549435e-38f));};
  float es=rel(hs,in.refS),ei=rel(hi,in.refInv);printf("G4C_SCHUR_INVERSE_AUDIT S_rel=%.16g inv_rel=%.16g\n",es,ei);fflush(stdout);if(!(es<1e-11f&&ei<1e-11f))throw std::runtime_error("G4C device Schur/inverse audit failed");
#ifdef __CUDACC__
  stats[6]+=4.f*(S.v.n+float(iv.n));
#endif
 }
 stats[7]=float(peak_bytes);
}
}
