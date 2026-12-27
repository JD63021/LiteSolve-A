// SPDX-License-Identifier: GPL-3.0-or-later
// Affine P1/P1 laminar Oseen assembly. Same invariant metric, four-point
// quadrature, deviatoric diffusion, SUPG/PSPG and grad-div as NodalS/TGV.
// Full nodal matrices before velocity Dirichlet elimination.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <memory>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __device__ inline
inline void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
#else
#define HD inline
#endif
namespace tr {
struct Phys {double nu,gd,supg,pspg,alpha,invdt;};
// geom: volume, 4x3 gradients, 3x3 invariant metric, m2, g2.
constexpr int GS=24;
HD void add(double* p,double v){
#ifdef __CUDA_ARCH__
 atomicAdd(p,v);
#elif defined(_OPENMP) && !defined(__CUDACC__)
 #pragma omp atomic update
 *p+=v;
#else
 *p+=v;
#endif
}
HD double dot3(const double*a,const double*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
HD void element(int e,int n,int nz,const int* E,const int* slots,const double* geo,
 const double* u,const double* hist,Phys p,double* mat,double* rhs){
 const int* id=E+4*e;const int* slot=slots+16*e;const double* gg=geo+GS*e;
 const double vol=gg[0],*grad=gg+1,*metric=gg+13,m2=gg[22],g2=gg[23];
 double N[4][4],adv[4][4],tau[4],tc=0,tm=0,hq[4][3]={};
 for(int q=0;q<4;q++){
  double w[3]={};
  for(int j=0;j<4;j++){
   const double z=q==j?.58541019662496845446:.13819660112501051518;N[q][j]=z;
   for(int a=0;a<3;a++){w[a]+=z*u[a*n+id[j]];hq[q][a]+=z*hist[a*n+id[j]];}
  }
  double den=36*p.nu*p.nu*m2+4*p.invdt*p.invdt;
  for(int a=0;a<3;a++)for(int b=0;b<3;b++)den+=w[a]*metric[3*a+b]*w[b];
  double t=1./sqrt(den);tau[q]=.25*vol*t;tm+=tau[q];tc+=.25*vol/(t*g2);
  for(int j=0;j<4;j++)adv[q][j]=dot3(w,grad+3*j);
 }
 for(int i=0;i<4;i++){
  const double* gi=grad+3*i;double fm[3]={},fp=0;
  for(int q=0;q<4;q++){
   for(int a=0;a<3;a++)fm[a]+=(.25*vol*N[q][i]+p.supg*tau[q]*adv[q][i])*hq[q][a];
   fp-=p.pspg*tau[q]*dot3(gi,hq[q]);
  }
  for(int a=0;a<3;a++)add(rhs+a*n+id[i],fm[a]);add(rhs+3*n+id[i],fp);
  for(int j=0;j<4;j++){
   const double* gj=grad+3*j;const int k=slot[4*i+j];double scalar=0,su=0,ps=0;
   for(int q=0;q<4;q++){
    const double l=adv[q][j]+p.alpha*N[q][j];
    scalar+=(.25*vol*N[q][i]+p.supg*tau[q]*adv[q][i])*l;
    su+=tau[q]*adv[q][i];ps+=tau[q]*l;
   }
   double gdot=dot3(gi,gj);
   for(int a=0;a<3;a++){
    for(int b=0;b<3;b++){
     double v=vol*p.nu*((a==b?gdot:0.)+gi[b]*gj[a]-2./3*gi[a]*gj[b])+p.gd*tc*gi[a]*gj[b]+(a==b?scalar:0.);
     add(mat+size_t(4*a+b)*nz+k,v);
    }
    add(mat+size_t(4*a+3)*nz+k,-.25*vol*gi[a]+p.supg*su*gj[a]);
    add(mat+size_t(12+a)*nz+k,-.25*vol*gj[a]-p.pspg*ps*gi[a]);
   }
   // Store positive C; the physical lower-right block is -C.
   add(mat+size_t(15)*nz+k,p.pspg*tm*gdot);
  }
 }
}
#ifdef __CUDACC__
__global__ void assembly(int ne,int n,int nz,const int*E,const int*s,const double*g,const double*u,const double*h,Phys p,double*m,double*r){int e=blockIdx.x*blockDim.x+threadIdx.x;if(e<ne)element(e,n,nz,E,s,g,u,h,p,m,r);}
#else
void assembly(int ne,int n,int nz,const int*E,const int*s,const double*g,const double*u,const double*h,Phys p,double*m,double*r){
 #pragma omp parallel for schedule(static) if(ne>=256)
 for(int e=0;e<ne;e++)element(e,n,nz,E,s,g,u,h,p,m,r);
}
#endif
template<class T> struct Buffer{
 T* p=nullptr;size_t n;
 Buffer(size_t size,const T*src=nullptr):n(size){
#ifdef __CUDACC__
  check(cudaMalloc((void**)&p,n*sizeof(T)));try{if(src)put(src);}catch(...){cudaFree(p);throw;}
#else
  p=new T[n];if(src)put(src);
#endif
 }
 ~Buffer(){
#ifdef __CUDACC__
  if(p)cudaFree(p);
#else
  delete[]p;
#endif
 }
 Buffer(const Buffer&)=delete;Buffer&operator=(const Buffer&)=delete;
 void put(const T*x){
#ifdef __CUDACC__
  check(cudaMemcpy(p,x,n*sizeof(T),cudaMemcpyHostToDevice));
#else
  std::copy(x,x+n,p);
#endif
 }
 void zero(){
#ifdef __CUDACC__
  check(cudaMemset(p,0,n*sizeof(T)));
#else
  std::fill(p,p+n,T{});
#endif
 }
 void get(T*x){
#ifdef __CUDACC__
  check(cudaMemcpy(x,p,n*sizeof(T),cudaMemcpyDeviceToHost));
#else
  std::copy(p,p+n,x);
#endif
 }
};
struct Session{
 int n,ne,nz;Buffer<int>E,s;Buffer<double>g,u,h,m,r;
 Session(int N,int NE,int NZ,const int*e,const int*slots,const double*geo):n(N),ne(NE),nz(NZ),E(size_t(NE)*4,e),s(size_t(NE)*16,slots),g(size_t(NE)*GS,geo),u(size_t(N)*3),h(size_t(N)*3),m(size_t(NZ)*16),r(size_t(N)*4){}
 void run(const double*wind,const double*hist,Phys p,double*mat,double*rhs){u.put(wind);h.put(hist);m.zero();r.zero();
#ifdef __CUDACC__
 assembly<<<(ne+127)/128,128>>>(ne,n,nz,E.p,s.p,g.p,u.p,h.p,p,m.p,r.p);check(cudaGetLastError());
#else
 assembly(ne,n,nz,E.p,s.p,g.p,u.p,h.p,p,m.p,r.p);
#endif
 m.get(mat);r.get(rhs);}
};
}
extern "C" int transient_is_cuda(){
#ifdef __CUDACC__
 return 1;
#else
 return 0;
#endif
}
extern "C" void* transient_create(int n,int ne,int nz,const int*e,const int*s,const double*g,char*msg,int cap){try{if(n<=0||ne<=0||nz<=0)throw std::runtime_error("empty transient mesh");return new tr::Session(n,ne,nz,e,s,g);}catch(const std::exception&ex){snprintf(msg,cap,"%s",ex.what());return nullptr;}}
extern "C" int transient_assemble(void* ptr,const double*u,const double*h,tr::Phys p,double*m,double*r,char*msg,int cap){try{if(!ptr||!(p.nu>0)||p.alpha<0||p.invdt<0)throw std::runtime_error("invalid transient parameters");static_cast<tr::Session*>(ptr)->run(u,h,p,m,r);return 0;}catch(const std::exception&ex){snprintf(msg,cap,"%s",ex.what());return 1;}}
extern "C" void transient_destroy(void*p){delete static_cast<tr::Session*>(p);}
