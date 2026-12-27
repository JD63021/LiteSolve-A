// SPDX-License-Identifier: GPL-3.0-or-later
// Native double precision, assembled validation solver. CUDA and OpenMP share kernels.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
inline void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
#define K __global__
#define LOOP(n) for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<(n);i+=blockDim.x*gridDim.x)
#define RUN(fn,n,...) do{int sz=(n);if(sz>0){fn<<<std::min(1024,(sz+255)/256),256>>>(sz,__VA_ARGS__);ck(cudaGetLastError());}}while(0)
#else
#define K static
#define LOOP(n) _Pragma("omp parallel for if(n > 1024) schedule(static)") for(int i=0;i<(n);++i)
#define RUN(fn,n,...) do{if((n)>0)fn((n),__VA_ARGS__);}while(0)
#endif

template<class T> struct Buf{
 int n;T*p=nullptr;
 explicit Buf(int n_,const T*h=nullptr):n(n_){if(!n)return;
#ifdef __CUDACC__
 ck(cudaMalloc((void**)&p,sizeof(T)*n));if(h)ck(cudaMemcpy(p,h,sizeof(T)*n,cudaMemcpyHostToDevice));
#else
 p=new T[n];if(h)std::copy(h,h+n,p);
#endif
 }
 ~Buf(){
#ifdef __CUDACC__
 if(p)cudaFree(p);
#else
 delete[] p;
#endif
 }
 Buf(const Buf&)=delete;Buf& operator=(const Buf&)=delete;
 void get(T*h)const{
#ifdef __CUDACC__
 if(n)ck(cudaMemcpy(h,p,sizeof(T)*n,cudaMemcpyDeviceToHost));
#else
 if(n)std::copy(p,p+n,h);
#endif
 }
};
struct Desc{int n,m,nnz;const int*r,*c;const double*v;};
struct LevelDesc{Desc a,p,r;const double*di,*inv;};
struct Opt{int factor,pcd,cleanup,sweeps,cycles,restart,cap,aux_pcg,aux_cap;double damping,tol,ms,ps,aux_tol;};
struct Result{int it,converged;double rel,mom,cont,initial;int mmax,kmax,msum,ksum,aux_calls;double mrel,krel;};
struct View{int n,m;const int*r,*c;const double*v;};
struct Mat{int n,m;Buf<int>r,c;Buf<double>v;explicit Mat(Desc d):n(d.n),m(d.m),r(d.n?d.n+1:0,d.r),c(d.nnz,d.c),v(d.nnz,d.v){} View view()const{return {n,m,r.p,c.p,v.p};}};
K void fill(int n,double*x,double a){LOOP(n)x[i]=a;}
K void assign(int n,double*x,const double*y,double a){LOOP(n)x[i]=a*y[i];}
K void axpy(int n,double*x,const double*y,double a){LOOP(n)x[i]+=a*y[i];}
K void spmv(int n,View a,const double*x,double*y,double alpha,double beta){LOOP(n){double s=0;for(int j=a.r[i];j<a.r[i+1];++j)s+=a.v[j]*x[a.c[j]];y[i]=alpha*s+(beta==0?0:beta*y[i]);}}
K void jac(int n,const double*d,const double*b,const double*ax,double*x,double omega){LOOP(n)x[i]+=omega*d[i]*(b[i]-ax[i]);}
K void dense(int n,const double*a,const double*b,double*x){LOOP(n){double s=0;for(int j=0;j<n;++j)s+=a[(size_t)i*n+j]*b[j];x[i]=s;}}
K void gather(int n,const int*ids,const double*x,double*y){LOOP(n)y[i]=x[ids[i]];}
K void scatter(int n,const int*ids,const double*x,double*y){LOOP(n)y[ids[i]]=x[i];}
K void lift(int n,const int*ids,const double*di,const double*x,double*y){LOOP(n)y[ids[i]]=x[ids[i]]*di[i];}
K void block_gs(int n,const int*ids,int nf,View A,const double*iv,const double*b,double*x,double damp){LOOP(n){int j=ids[i];double q[3],delta[3];for(int d=0;d<3;++d){int r=j+d*nf;double s=b[r];for(int k=A.r[r];k<A.r[r+1];++k)s-=A.v[k]*x[A.c[k]];q[d]=s;}for(int d=0;d<3;++d){delta[d]=0;for(int e=0;e<3;++e)delta[d]+=iv[9*j+3*d+e]*q[e];}for(int d=0;d<3;++d)x[j+d*nf]+=damp*delta[d];}}
K void block_apply(int n,const double*iv,const double*x,double*y,double a){LOOP(n){double q[3]={x[i],x[i+n],x[i+2*n]};for(int d=0;d<3;++d){double s=0;for(int e=0;e<3;++e)s+=iv[9*i+3*d+e]*q[e];y[i+d*n]+=a*s;}}}
#ifdef __CUDACC__
__global__ void dot_kernel(int n,int nv,const double*a,const double*b,double wm,double wp,double*out){__shared__ double s[256];double v=0;for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x){double w=i<nv?wm:wp;v+=(w*a[i])*(w*b[i]);}s[threadIdx.x]=v;__syncthreads();for(int j=128;j>0;j/=2){if(threadIdx.x<j)s[threadIdx.x]+=s[threadIdx.x+j];__syncthreads();}if(threadIdx.x==0)atomicAdd(out,s[0]);}
#endif
struct Dot{Buf<double>sum{1};double operator()(int n,int nv,const double*a,const double*b,double wm,double wp){
#ifdef __CUDACC__
 ck(cudaMemset(sum.p,0,sizeof(double)));dot_kernel<<<std::max(1,std::min(256,(n+255)/256)),256>>>(n,nv,a,b,wm,wp,sum.p);ck(cudaGetLastError());double r;sum.get(&r);return r;
#else
 double r=0;
 #pragma omp parallel for reduction(+:r) if(n>1024) schedule(static)
 for(int i=0;i<n;++i){double w=i<nv?wm:wp;r+=(w*a[i])*(w*b[i]);}return r;
#endif
 }};
// Structural coloring: even stored numerical zeros are dependencies of the
// native CSR kernel. Use the symmetric graph and audit every edge.
struct ColorPlan {std::vector<int> off,ids;explicit ColorPlan(Desc a){
 std::vector<std::vector<int>> adj(a.n);for(int i=0;i<a.n;++i)for(int k=a.r[i];k<a.r[i+1];++k){int j=a.c[k];if(j!=i){adj[i].push_back(j);adj[j].push_back(i);}}
 std::vector<int> color(a.n,-1),mark(a.n,-1);int nc=0;
 for(int i=0;i<a.n;++i){for(int j:adj[i])if(color[j]>=0)mark[color[j]]=i;int c=0;while(mark[c]==i)++c;color[i]=c;nc=std::max(nc,c+1);}
 off.assign(nc+1,0);for(int c:color)++off[c+1];for(int c=0;c<nc;++c)off[c+1]+=off[c];ids.resize(a.n);auto at=off;for(int i=0;i<a.n;++i)ids[at[color[i]]++]=i;
 for(int i=0;i<a.n;++i)for(int j:adj[i])if(color[i]==color[j])throw std::runtime_error("invalid AMG coloring");
 }};
K void scalar_gs(int n,const int*ids,View A,const double*di,const double*b,double*x){LOOP(n){int j=ids[i];double r=b[j];for(int k=A.r[j];k<A.r[j+1];++k)r-=A.v[k]*x[A.c[k]];x[j]+=di[j]*r;}}
struct Level{Mat A,P,R;Buf<double>di,inv,t,res,rhs,x;std::vector<int> off;std::unique_ptr<Buf<int>> colors;
 Level(LevelDesc d,bool last,bool mcgs):A(d.a),P(d.p),R(d.r),di(d.a.n,d.di),inv(last?d.a.n*d.a.n:0,d.inv),t(d.a.n),res(d.a.n),rhs(d.a.n),x(d.a.n){if(mcgs&&!last){ColorPlan p(d.a);off=std::move(p.off);colors=std::make_unique<Buf<int>>(p.ids.size(),p.ids.data());}}
};
struct CGWork{Buf<double> r,z,d,ad;Dot dot;explicit CGWork(int n):r(n),z(n),d(n),ad(n){}};
struct CGResult{int it;double rel;};
struct MG{std::vector<std::unique_ptr<Level>>l;std::unique_ptr<CGWork> cg;bool mcgs=false;int sweeps=2;
 explicit MG(const LevelDesc*d,int n){const char*sm=std::getenv("NODALS_UNIFIED_AMG_SMOOTHER");mcgs=sm&&std::string(sm)=="mcgs";const char*sw=std::getenv("NODALS_UNIFIED_AMG_SWEEPS");if(sw)sweeps=std::stoi(sw);if(sweeps<1||sweeps>8)throw std::runtime_error("invalid AMG sweep count");for(int i=0;i<n;++i)l.emplace_back(new Level(d[i],i==n-1,mcgs));}
 void smooth(Level&a,const double*b,double*x,bool reverse){int n=a.A.n;for(int j=0;j<sweeps;++j){if(mcgs){int nc=int(a.off.size())-1;for(int c=0;c<nc;++c){int i=reverse?nc-1-c:c;RUN(scalar_gs,a.off[i+1]-a.off[i],a.colors->p+a.off[i],a.A.view(),a.di.p,b,x);}}else{RUN(spmv,n,a.A.view(),x,a.t.p,1.,0.);RUN(jac,n,a.di.p,b,a.t.p,x,.72);}}}
 void cyc(int k,const double*b,double*x){auto&a=*l[k];int n=a.A.n;if(k+1==(int)l.size()){RUN(dense,n,a.inv.p,b,x);return;}auto&co=*l[k+1];smooth(a,b,x,false);RUN(assign,n,a.res.p,b,1.);RUN(spmv,n,a.A.view(),x,a.res.p,-1.,1.);RUN(spmv,co.A.n,a.R.view(),a.res.p,co.rhs.p,1.,0.);RUN(fill,co.A.n,co.x.p,0.);cyc(k+1,co.rhs.p,co.x.p);RUN(spmv,n,a.P.view(),co.x.p,x,1.,1.);smooth(a,b,x,true);}
 void solve(const double*b,double*x,int cycles){if(l.empty())throw std::runtime_error("missing AMG");RUN(fill,l[0]->A.n,x,0.);for(int j=0;j<cycles;++j)cyc(0,b,x);}
 // The V-cycle is a symmetric positive preconditioner with safe Jacobi scaling.
 // Use a separately converged SPD solve for the PCD auxiliary operators.
 CGResult pcg(const double*b,double*x,double tol,int cap,const char*label){
  if(l.empty())throw std::runtime_error("missing auxiliary AMG");int n=l[0]->A.n;
  if(!cg)cg=std::make_unique<CGWork>(n);auto&w=*cg;auto dot=[&](const double*a,const double*c){return w.dot(n,n,a,c,1.,1.);};
  RUN(fill,n,x,0.);double b2=dot(b,b);if(!std::isfinite(b2)||b2<0.)throw std::runtime_error("nonfinite auxiliary RHS");if(b2==0.)return {0,0.};
  RUN(assign,n,w.r.p,b,1.);double prev=0.,rel=1.;bool fresh=true;
  for(int j=0;j<cap;++j){
   solve(w.r.p,w.z.p,1);double rho=dot(w.r.p,w.z.p);if(!(rho>0.)||!std::isfinite(rho))throw std::runtime_error(std::string(label)+" PCG nonpositive preconditioned residual");
   if(fresh){RUN(assign,n,w.d.p,w.z.p,1.);fresh=false;}else{RUN(assign,n,w.d.p,w.d.p,rho/prev);RUN(axpy,n,w.d.p,w.z.p,1.);}
   RUN(spmv,n,l[0]->A.view(),w.d.p,w.ad.p,1.,0.);double den=dot(w.d.p,w.ad.p);if(!(den>0.)||!std::isfinite(den))throw std::runtime_error(std::string(label)+" PCG nonpositive curvature");
   double a=rho/den;RUN(axpy,n,x,w.d.p,a);RUN(axpy,n,w.r.p,w.ad.p,-a);prev=rho;
   double r2=dot(w.r.p,w.r.p);if(!std::isfinite(r2)||r2<0.)throw std::runtime_error("nonfinite auxiliary PCG residual");rel=std::sqrt(r2/b2);
   if(rel<=tol||j+1==cap){ // independent true-residual acceptance, not recursive estimate
    RUN(assign,n,w.r.p,b,1.);RUN(spmv,n,l[0]->A.view(),x,w.r.p,-1.,1.);r2=dot(w.r.p,w.r.p);if(!std::isfinite(r2)||r2<0.)throw std::runtime_error("nonfinite auxiliary true residual");rel=std::sqrt(r2/b2);if(rel<=tol)return {j+1,rel};fresh=true;
   }
  }
  char msg[256];std::snprintf(msg,sizeof(msg),"%s PCG failed: cap=%d true_rel=%.8e target=%.8e",label,cap,rel,tol);throw std::runtime_error(msg);
 }
};
struct Solver{
 Opt o;int nv,np,n,nf,nc,ni,no;Mat A,G,D,C,F;MG S,M,Kp;Buf<double>iv,qi,kdi,q,mp,fp,kr,kx,gt,rr,zz;Buf<int>ids,interior,out;std::vector<int>off;Dot dot;int mmax=0,kmax=0,msum=0,ksum=0,aux_calls=0;double mrel=0.,krel=0.;
 Solver(const Desc*d,const LevelDesc*s,int ns,const LevelDesc*m,int nm,const LevelDesc*k,int nk,const double*iv_,const double*qi_,const int*offs,int nc_,const int*ids_,const int*in_,int ni_,const int*out_,int no_,const double*kd,Opt opts):o(opts),nv(d[0].n),np(d[3].n),n(nv+np),nf(nv/3),nc(nc_),ni(ni_),no(no_),A(d[0]),G(d[1]),D(d[2]),C(d[3]),F(d[4]),S(s,ns),M(m,nm),Kp(k,nk),iv(9*nf,iv_),qi(9*nf,qi_),kdi(no,kd),q(np),mp(np),fp(np),kr(ni),kx(ni),gt(nv),rr(n),zz(n),ids(nf,ids_),interior(ni,in_),out(no,out_),off(offs,offs+nc+1){}
 void H(const double*x,double*y){RUN(spmv,nv,A.view(),x,y,1.,0.);RUN(spmv,nv,G.view(),x+nv,y,1.,1.);RUN(spmv,np,D.view(),x,y+nv,1.,0.);RUN(spmv,np,C.view(),x+nv,y+nv,-1.,1.);}
 void residual(const double*b,const double*x,double*r){H(x,r);RUN(assign,n,r,r,-1.);RUN(axpy,n,r,b,1.);}
 void mom(const double*b,double*x){RUN(fill,nv,x,0.);for(int s=0;s<o.sweeps;++s){for(int c=0;c<nc;++c){int j=(s&1)?nc-1-c:c;RUN(block_gs,off[j+1]-off[j],ids.p+off[j],nf,A.view(),iv.p,b,x,o.damping);}}}
 void pressure(const double*b,double*p,bool use_pcd){if(!use_pcd){S.solve(b,p,o.cycles);return;}if(o.aux_pcg){auto a=M.pcg(b,mp.p,o.aux_tol,o.aux_cap,"PCD mass");mmax=std::max(mmax,a.it);msum+=a.it;mrel=std::max(mrel,a.rel);}else M.solve(b,mp.p,o.cycles);RUN(spmv,np,F.view(),mp.p,fp.p,1.,0.);RUN(gather,ni,interior.p,fp.p,kr.p);if(o.aux_pcg){auto a=Kp.pcg(kr.p,kx.p,o.aux_tol,o.aux_cap,"PCD Laplacian");kmax=std::max(kmax,a.it);ksum+=a.it;krel=std::max(krel,a.rel);++aux_calls;}else Kp.solve(kr.p,kx.p,o.cycles);RUN(fill,np,p,0.);RUN(scatter,ni,interior.p,kx.p,p);RUN(lift,no,out.p,kdi.p,fp.p,p);}
 void block(const double*b,double*x,bool use_pcd,bool full){mom(b,x);RUN(assign,np,q.p,b+nv,-1.);RUN(spmv,np,D.view(),x,q.p,1.,1.);pressure(q.p,x+nv,use_pcd);if(full){RUN(spmv,nv,G.view(),x+nv,gt.p,1.,0.);RUN(block_apply,nf,qi.p,gt.p,x,-1.);}}
 void pre(const double*b,double*x){block(b,x,o.pcd,o.factor);if(o.pcd&&o.cleanup){residual(b,x,rr.p);block(rr.p,zz.p,false,true);RUN(axpy,n,x,zz.p,1.);}}
 double norm(const double*x){return std::sqrt(std::max(0.,dot(n,nv,x,x,1/o.ms,1/o.ps)));}
 Result run(const double*hb,double*hx){Buf<double>b(n,hb),x(n,hx),r(n),w(n);std::vector<std::unique_ptr<Buf<double>>>v,z;int kmax=o.restart;for(int j=0;j<=kmax;++j){v.emplace_back(new Buf<double>(n));if(j<kmax)z.emplace_back(new Buf<double>(n));}residual(b.p,x.p,r.p);double init=norm(r.p),beta=init;int it=0;double target=std::max(1e-14,o.tol*init);
 while(beta>target&&it<o.cap){RUN(assign,n,v[0]->p,r.p,1/beta);std::vector<double>h((kmax+1)*kmax,0),cs(kmax),sn(kmax),g(kmax+1,0);g[0]=beta;auto Hh=[&](int i,int j)->double&{return h[j*(kmax+1)+i];};int k=0;for(int j=0;j<kmax&&it<o.cap;++j){pre(v[j]->p,z[j]->p);H(z[j]->p,w.p);for(int pass=0;pass<2;++pass)for(int i=0;i<=j;++i){double a=dot(n,nv,v[i]->p,w.p,1/o.ms,1/o.ps);Hh(i,j)+=a;RUN(axpy,n,w.p,v[i]->p,-a);}double hn=norm(w.p);Hh(j+1,j)=hn;if(hn>1e-30){RUN(assign,n,v[j+1]->p,w.p,1/hn);}for(int i=0;i<j;++i){double a=Hh(i,j),b_=Hh(i+1,j);Hh(i,j)=cs[i]*a+sn[i]*b_;Hh(i+1,j)=-sn[i]*a+cs[i]*b_;}double a=Hh(j,j),b_=Hh(j+1,j),den=std::hypot(a,b_);if(!std::isfinite(den)||den<1e-30)throw std::runtime_error("FGMRES breakdown");cs[j]=a/den;sn[j]=b_/den;Hh(j,j)=den;Hh(j+1,j)=0;g[j+1]=-sn[j]*g[j];g[j]=cs[j]*g[j];++it;k=j+1;if(std::abs(g[j+1])<=target||hn<1e-30)break;}
  for(int i=k-1;i>=0;--i){for(int j=i+1;j<k;++j)g[i]-=Hh(i,j)*g[j];g[i]/=Hh(i,i);}for(int i=0;i<k;++i){RUN(axpy,n,x.p,z[i]->p,g[i]);}residual(b.p,x.p,r.p);beta=norm(r.p);if(!std::isfinite(beta))throw std::runtime_error("Nonfinite true FGMRES residual");}
 x.get(hx);double rm=std::sqrt(std::max(0.,dot(nv,nv,r.p,r.p,1.,1.)))/o.ms;double rc=std::sqrt(std::max(0.,dot(np,np,r.p+nv,r.p+nv,1.,1.)))/o.ps;return {it,int(beta<=target),beta/std::max(init,1e-30),rm,rc,init,mmax,this->kmax,msum,ksum,aux_calls,mrel,krel};}
};
extern "C" int unified_is_cuda(){
#ifdef __CUDACC__
 return 1;
#else
 return 0;
#endif
}
extern "C" int unified_solve_v2(const Desc*d,const LevelDesc*s,int ns,const LevelDesc*m,int nm,const LevelDesc*k,int nk,const double*iv,const double*qi,const int*off,int nc,const int*ids,const int*in,int ni,const int*out,int no,const double*kd,Opt o,const double*b,double*x,Result*res,char*msg,int cap){try{if(o.restart<1||o.cap<1||o.sweeps<1||o.cycles<1||o.ms<=0||o.ps<=0||o.tol<=0||o.tol>=1||(o.aux_pcg&&(o.aux_cap<1||!(o.aux_tol>0.&&o.aux_tol<1.))))throw std::runtime_error("invalid options");Solver sol(d,s,ns,m,nm,k,nk,iv,qi,off,nc,ids,in,ni,out,no,kd,o);*res=sol.run(b,x);return 0;}catch(const std::exception&e){std::snprintf(msg,cap,"%s",e.what());return 1;}}

// Standalone native auxiliary solver audit. Input levels use the same packed ABI.
extern "C" int unified_aux_audit(const LevelDesc*l,int nl,const double*b,double*x,int mode,int cycles,double tol,int cap,int*it,double*rel,char*msg,int mcap){try{
 if(nl<1||cycles<1||cap<1||!(tol>0.&&tol<1.))throw std::runtime_error("invalid aux audit options");MG mg(l,nl);int n=l[0].a.n;Buf<double>bb(n,b),xx(n),rr(n);Dot dot;
 if(mode){auto a=mg.pcg(bb.p,xx.p,tol,cap,"auxiliary audit");*it=a.it;*rel=a.rel;}else{mg.solve(bb.p,xx.p,cycles);RUN(assign,n,rr.p,bb.p,1.);RUN(spmv,n,mg.l[0]->A.view(),xx.p,rr.p,-1.,1.);*it=cycles;double bn=dot(n,n,bb.p,bb.p,1.,1.);*rel=bn>0.?std::sqrt(dot(n,n,rr.p,rr.p,1.,1.)/bn):0.;}xx.get(x);return 0;
 }catch(const std::exception&e){std::snprintf(msg,mcap,"%s",e.what());return 1;}}
