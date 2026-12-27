// SPDX-License-Identifier: GPL-3.0-or-later
// Host-only mock of PERF10 primitives. Compiles the identical adapter and
// saddle-point test; actual CUDA/PMIS version is tested separately by install.py.
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <memory>
#include <numeric>
#include <iostream>
#include <string>
#include "resident_fgmres_core.hpp"
#define K inline
#define LOOP(n) for(int i=0;i<(n);++i)
#define RUN(k,n,...) k(n,__VA_ARGS__)
#define SMP_PMIS
namespace smp {
template<class T>struct Buf{std::vector<T>a;T*p;int n;Buf(int n_,const T*s=nullptr):a(n_),p(a.data()),n(n_){if(s)std::copy_n(s,n,p);}void get(T*d){std::copy_n(p,n,d);}};
struct Desc{int n,m,nnz;const int*r,*c;const double*v;};
template<class T>struct View{int n;const int*r,*c;const T*v;};
template<class T>struct Mat{int n,m;Buf<int>r,c;Buf<T>v;Mat(Desc d):n(d.n),m(d.m),r(n+1,d.r),c(d.nnz,d.c),v(d.nnz,d.v){}View<T>view(){return{n,r.p,c.p,v.p};}};
template<class T>void mv(int n,View<T>a,const T*x,T*y,T alpha,T beta){LOOP(n){T s=0;for(int j=a.r[i];j<a.r[i+1];++j)s+=a.v[j]*x[a.c[j]];y[i]=alpha*s+(beta?beta*y[i]:0);}}
template<class T>void assign(int n,T*x,const T*y){LOOP(n)x[i]=y[i];}template<class T>void zero(int n,T*x){LOOP(n)x[i]=0;}template<class T>void axpy(int n,T*x,const T*y,T a){LOOP(n)x[i]+=a*y[i];}
void gs(int n,View<double>A,const int*ids,int np,const double*inv,const double*diag,const double*b,double*x,double damp,int comp){(void)diag;(void)comp;LOOP(n){int j=ids[i];double r[3]={},dx[3]={};for(int a=0;a<3;++a){int row=a*np+j;r[a]=b[row];for(int k=A.r[row];k<A.r[row+1];k++)r[a]-=A.v[k]*x[A.c[k]];}for(int a=0;a<3;++a)for(int c=0;c<3;++c)dx[a]+=inv[9*j+3*a+c]*r[c];for(int a=0;a<3;++a)x[a*np+j]+=damp*dx[a];}}
void corr(int n,double*u,const double*t,const double*q,double a){LOOP(n){for(int j=0;j<3;++j){double v=0;for(int k=0;k<3;++k)v+=q[9*i+3*j+k]*t[k*n+i];u[j*n+i]-=a*v;}}}
void update_p(int n,double*p,double*z,const double*r,double beta){(void)r;LOOP(n)p[i]=z[i]+beta*p[i];}
double inner(int n,const double*a,const double*b,Buf<double>&s){(void)s;return std::inner_product(a,a+n,b,0.);}double norm(int n,const double*a,Buf<double>&s){return std::sqrt(inner(n,a,a,s));}
struct Params{int mode,sweeps,cap,steps;double damp,alpha,ptol,mscale,cscale,tol;};struct Result{double rm,rc,mrel,pr;int pcg,miss;};
struct Perf4SimpleSpace{Mat<double>A,B,D,G,C,Bt,S;int nv,np,n;Buf<double>U,P,F,H,di,iv,b,rr,t,r,dp,z,q,ap,sum;Buf<int>id;Perf4SimpleSpace(const Desc*m,const int*ids,const double*diag,const double*inv,const double*f,const double*g,const double*u,const double*p):A(m[0]),B(m[1]),D(m[2]),G(m[3]),C(m[4]),Bt(m[5]),S(m[6]),nv(A.n),np(C.n),n(nv/3),U(nv,u),P(np,p),F(nv,f),H(np,g),di(nv,diag),iv(18*n,inv),b(nv),rr(nv),t(nv),r(np),dp(np),z(np),q(np),ap(np),sum(1),id(n,ids){}};
struct PMISSession{std::vector<double>d;void build(Desc s,int,double,int,int,double,int){d.resize(s.n);for(int i=0;i<s.n;i++)for(int j=s.r[i];j<s.r[i+1];j++)if(s.c[j]==i)d[i]=s.v[j];}void apply(const double*b,double*x,double){for(size_t i=0;i<d.size();i++)x[i]=b[i]/d[i];}};static std::unique_ptr<PMISSession>pmis_session;
#include "resident_fgmres_adapter.inc"
}
#include "resident_native_test.inc"
int main(){setenv("NODALS_RESIDENT_FG_TOL","1e-10",1);setenv("NODALS_RESIDENT_FG_RESTART","4",1);char msg[1024]={};if(simple_resident_fg_selftest(msg,sizeof(msg))){std::cerr<<msg<<'\n';return 1;}double out[6];simple_resident_fg_stats(out);std::cout<<"PASS production adapter on host mock: FG "<<out[0]<<" true scaled relative "<<out[1]<<" pressure PCG "<<out[3]<<"\n";}
