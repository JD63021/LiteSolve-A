#pragma once
// G4A: shared FP64 arithmetic; device entry accepts existing device buffers.
// Include after simple_native.hpp. Input and raw inverse may alias, Q must not.
#include <climits>
namespace smp {
#ifdef __CUDACC__
#define NB_HD __host__ __device__ inline
#define NB_KERNEL __global__
#else
#define NB_HD inline
#define NB_KERNEL inline
#endif
NB_HD bool nb_finite(float x){return x==x && fabsf(x)<=3.402823466e38f;}
// 1: invalid/nonfinite input or inverse; 2: singular raw block; 3: non-SPD sym block.
NB_HD int invert_nodal_one(const float* h,float* raw,float* q){
 float a[9],s[9],r[9]={1,0,0,0,1,0,0,0,1};float scale=0;
 for(int k=0;k<9;++k){a[k]=h[k];if(!nb_finite(a[k]))return 1;scale=fmaxf(scale,fabsf(a[k]));}
 if(!(scale>0))return 2;
 for(int k=0;k<9;++k)a[k]/=scale;
 for(int i=0;i<3;++i)for(int j=0;j<3;++j)s[3*i+j]=0.5f*a[3*i+j]+0.5f*a[3*j+i];
 // Raw inverse by partial-pivoted Gauss-Jordan (no determinant threshold).
 for(int j=0;j<3;++j){int p=j;for(int i=j+1;i<3;++i)if(fabsf(a[3*i+j])>fabsf(a[3*p+j]))p=i;
  if(a[3*p+j]==0)return 2;
  if(p!=j)for(int k=0;k<3;++k){float t=a[3*j+k];a[3*j+k]=a[3*p+k];a[3*p+k]=t;t=r[3*j+k];r[3*j+k]=r[3*p+k];r[3*p+k]=t;}
  float d=a[3*j+j];if(!nb_finite(d))return 1;
  for(int k=0;k<3;++k){a[3*j+k]/=d;r[3*j+k]/=d;}
  for(int i=0;i<3;++i)if(i!=j){float v=a[3*i+j];for(int k=0;k<3;++k){a[3*i+k]-=v*a[3*j+k];r[3*i+k]-=v*r[3*j+k];}}
 }
 // Square-root-free Cholesky (LDL^T) of the scaled symmetric part.
 // Avoid sqrt roundoff turning exactly zero pivots into positive pivots.
 float l[9]={1,0,0,0,1,0,0,0,1},d[3]={};
 for(int j=0;j<3;++j){float v=s[3*j+j];for(int k=0;k<j;++k)v-=l[3*j+k]*l[3*j+k]*d[k];
  if(!nb_finite(v))return 1;if(!(v>0))return 3;d[j]=v;
  for(int i=j+1;i<3;++i){v=s[3*i+j];for(int k=0;k<j;++k)v-=l[3*i+k]*l[3*j+k]*d[k];l[3*i+j]=v/d[j];}
 }
 // Inverse via inverse unit lower triangular L; Q = L^-T D^-1 L^-1 / scale.
 float t[9]={},z[9];
 for(int j=0;j<3;++j)for(int i=j;i<3;++i){float v=(i==j?1.f:0.f);for(int k=j;k<i;++k)v-=l[3*i+k]*t[3*k+j];t[3*i+j]=v;}
 for(int i=0;i<3;++i)for(int j=i;j<3;++j){float v=0;for(int k=j;k<3;++k)v+=t[3*k+i]*t[3*k+j]/d[k];z[3*i+j]=z[3*j+i]=v/scale;}
 for(int k=0;k<9;++k){r[k]/=scale;if(!nb_finite(r[k])||!nb_finite(z[k]))return 1;}
 for(int k=0;k<9;++k){raw[k]=r[k];q[k]=z[k];}return 0;
}
NB_KERNEL void nodal_inverse_kernel(int n,const float* h,float* raw,float* q,int* failure){
#ifdef __CUDACC__
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x){
#else
 for(int i=0;i<n;++i){
#endif
  int err=invert_nodal_one(h+9*i,raw+9*i,q+9*i);if(err){
#ifdef __CUDACC__
   atomicMin(failure,4*i+err);
#else
   *failure=std::min(*failure,4*i+err);
#endif
  }
 }
}
// No host descriptor or allocation here. Caller owns all pointers, initializes
// failure=INT_MAX, and synchronizes before reading it. Default CUDA stream.
inline void launch_nodal_inverse(int n,const float* h,float* raw,float* q,int* failure){
 if(n<=0)return;
#ifdef __CUDACC__
 nodal_inverse_kernel<<<(n+127)/128,128>>>(n,h,raw,q,failure);ck(cudaGetLastError());
#else
 nodal_inverse_kernel(n,h,raw,q,failure);
#endif
}
// Temporary G4A host bridge. Raw overwrites input on device, avoiding a third
// 9*n buffer. Outputs are contiguous [R all nodes, Q all nodes] on host.
inline void nodal_inverse_bridge(int n,const float* h,float* out,float* stats){
 if(n<0||n>INT_MAX/9)throw std::runtime_error("G4A invalid block count");
 for(int i=0;i<7;++i)stats[i]=0;
 if(!n)return;
 reset_profile();auto start=Clock::now();int sentinel=INT_MAX;
 Buf<float> raw(9*n),q(9*n);Buf<int> failure(1);sync();stats[0]=elapsed(start);
 auto t=Clock::now();raw.set(h);failure.set(&sentinel);sync();stats[1]=elapsed(t);
 t=Clock::now();launch_nodal_inverse(n,raw.p,raw.p,q.p,failure.p);sync();stats[2]=elapsed(t);
 t=Clock::now();int bad;failure.get(&bad);if(bad!=INT_MAX){const char* why=bad%4==3?"nonpositive symmetric nodal block for Schur":(bad%4==2?"singular raw nodal block":"nonfinite nodal block or inverse");throw std::runtime_error(std::string("G4A ")+why+" at free node "+std::to_string(bad/4));}
 raw.get(out);q.get(out+9*n);sync();stats[3]=elapsed(t);
#ifdef __CUDACC__
 stats[4]=9.f*n*sizeof(float)+sizeof(int);stats[5]=18.f*n*sizeof(float)+sizeof(int);
#endif
 stats[6]=float(peak_bytes);
}
#undef NB_HD
#undef NB_KERNEL
}
