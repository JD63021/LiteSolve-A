#define INVARIANT_METRIC
// FP64 DCC kernels ported from the archived NodalS_MultiPort OpenMP implementation.
#include "dcc_element.hpp"
#include <cassert>
#include <stdexcept>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define DEV __device__ inline
#else
#define DEV inline
#endif
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cstdlib>
using namespace tet;

using Mat=double[3][3];
using Tet=int[4];
using Pair=int[2];
struct Block{Mat A;V G,D,B;double C;};
static_assert(sizeof(Block)==19*sizeof(double));
struct Mesh{
 int n,ne,nf,dcc;
 const V* X; const Tet* E; const int *slot,*mask;
 const Mat* L; const Pair* links; const Tet* wids;
 const int *rp,*ci,*pos;
 Block *M;V* rhs;WallState* states;double* stat;
 double nu,penalty;
 const int *gauge_nodes; const Mat *gauge; int ngauge;
 const double *distance; const int *offset; double gamma;
};
DEV void plus(V &x,V y,double a){for(int k=0;k<3;k++) x[k]+=a*y[k];}
DEV V mul(const Mat& A,V x){
 V r{};for(int i=0;i<3;i++)for(int j=0;j<3;j++)r[i]+=A[i][j]*x[j];return r;
}
DEV V tmul(const Mat& A,V x){
 V r{};for(int i=0;i<3;i++)for(int j=0;j<3;j++)r[i]+=A[j][i]*x[j];return r;
}
DEV void congruence(Mat& A,const Mat& P,const Mat& Q){
 Mat T{};for(int i=0;i<3;i++)for(int k=0;k<3;k++)for(int j=0;j<3;j++)T[i][j]+=P[k][i]*A[k][j];
 for(int i=0;i<3;i++)for(int j=0;j<3;j++)A[i][j]=T[i][0]*Q[0][j]+T[i][1]*Q[1][j]+T[i][2]*Q[2][j];
}
DEV int find(const Mesh&m,int i,int j){
 int p=m.rp[i],end=m.rp[i+1];while(p<end){int mid=(p+end)/2;if(m.ci[mid]<j)p=mid+1;else end=mid;}assert(p<m.rp[i+1]&&m.ci[p]==j);return p;
}
DEV void add(double& dest,double x){
#ifdef __CUDA_ARCH__
 atomicAdd(&dest,x);
#else
 #pragma omp atomic update
 dest+=x;
#endif
}
struct Cell{
 Geo g;V x[4],v[4];double u[12],nut[4],k[4];Face f[4];int nf=0,opp[4]; const Mat* L=nullptr;
 DEV Cell(const Mesh&m,int e,const V*U,const double*nt,const double*K){
   auto& t=m.E[e];int s=m.slot[e];if(m.dcc&&s>=0)L=m.L+4*s;
   for(int j=0;j<4;j++){int i=t[j];x[j]=m.X[i];v[j]=L?mul(L[j],U[i]):U[i];nut[j]=nt?nt[i]:0;k[j]=K?K[i]:0;
      for(int a=0;a<3;a++)u[4*a+j]=v[j][a];}
   if(!geometry(x,g)){assert(false);return;}
   if(s>=0)for(int j=0;j<4;j++)if(m.mask[e]&(1<<j)){
     opp[nf]=j;if(!face_geometry(x,j,f[nf])){assert(false);return;}f[nf].free_slip=m.mask[e]&(16<<j);nf++;}
 }
};
// P1 moment contractions (same four stabilization points as the VE interior).
DEV void p1(const Cell&c,double nu,Block H[4][4]){
 auto&g=c.g; V gn{},sum{};double vm=nu,tm=0,tc=0,ad[4]={},aa[4][4]={};
 for(int i=0;i<4;i++){plus(gn,g.g[i],c.nut[i]);plus(sum,c.v[i],1);vm+=.25*c.nut[i];}
 for(int q=0;q<4;q++){
   double N[4],w;rule_light(q,N,w);V v{};double visc=nu;
   for(int j=0;j<4;j++){plus(v,c.v[j],N[j]);visc+=N[j]*c.nut[j];}
   double z=36*visc*visc*g.m2;for(int a=0;a<3;a++)for(int b=0;b<3;b++)z+=v[a]*g.metric[a][b]*v[b];
   double h=1/sqrt(z),s=w*g.vol*h;tm+=s;tc+=w*g.vol/(h*g.g2);
   double adv[4];for(int j=0;j<4;j++)adv[j]=dot(v,g.g[j]);
   for(int i=0;i<4;i++){ad[i]+=s*adv[i];for(int j=0;j<4;j++)aa[i][j]+=s*adv[i]*adv[j];}
 }
 vm*=g.vol;
 for(int i=0;i<4;i++)for(int j=0;j<4;j++){
   auto&h=H[i][j];V a=g.g[i],b=g.g[j];double ab=dot(a,b),gb=dot(gn,b);
   h.C=tm*ab;
   double iso=vm*ab+g.vol*.05*(dot(sum,b)+dot(c.v[i],b))+aa[i][j];
   for(int r=0;r<3;r++){
     h.B[r]=-.25*g.vol*b[r]; h.D[r]=h.B[r]-ad[j]*a[r];
     // G(i,r;j) = -vol/4 * gradient_i[r] + SUPG * gradient_j[r].
     h.G[r]=-.25*g.vol*a[r]+ad[i]*b[r];
   }
   for(int r=0;r<3;r++){
     for(int s=0;s<3;s++){
       double visc=-(r==s?gb:0)-gn[s]*b[r]+(2./3)*gn[r]*b[s];
       h.A[r][s]=(r==s?iso:0)+vm*a[s]*b[r]+(tc-2./3*vm)*a[r]*b[s]+ad[i]*visc;
       h.D[s]-=tm*a[r]*visc;
     }
   }
 }
}
DEV void volume(const Mesh&m,int e,const V* U,const double*nt,const double*K,bool init){
 auto&t=m.E[e];Cell c(m,e,U,nt,K);Params p{m.nu,1.,1.,1.,0};
 Block H[4][4]{};V b[4]{};
 p1(c,m.nu,H);
 for(int l=0;l<c.nf;l++){
   auto F=c.f[l];auto s=wallstate(c.g,c.f,c.nf,l,c.u,c.k,p);
   m.states[m.wids[m.slot[e]][c.opp[l]]]=s;
   if(F.free_slip)continue;
   for(int i=0;i<9;i++){
     int a=i/3,j=F.local[i%3];b[j][a]-=F.area*s.beta*s.ut[a]/3;
     for(int r=0;r<9;r++){int h=F.local[r%3],d=r/3;double val=wall_matrix(F,s,i,r);
       H[j][h].A[a][d]+=val;b[j][a]+=val*c.v[h][d];}
   }
 }
 for(int i=0;i<4;i++){
   if(c.nf){auto v=c.L?tmul(c.L[i],b[i]):b[i];for(int a=0;a<3;a++)add(m.rhs[t[i]][a],v[a]);}
   for(int j=0;j<4;j++){
     auto&h=H[i][j];if(c.L){
       congruence(h.A,c.L[i],c.L[j]);h.G=tmul(c.L[i],h.G);h.B=tmul(c.L[j],h.B);h.D=tmul(c.L[j],h.D);}
     auto&v=m.M[m.pos[16*e+4*i+j]];
     for(int a=0;a<3;a++){
       add(v.B[a],h.B[a]);add(v.D[a],h.D[a]);add(v.G[a],h.G[a]);
       for(int r=0;r<3;r++)add(v.A[a][r],h.A[a][r]);}
     add(v.C,h.C);
   }
 }
}
// [u] = u_left - u_right. A shared trace has only three nodes, so no new graph edges.
// Symmetric interior penalty on deviatoric stress, and advective inflow upwinding.
DEV void interface_terms(const Mesh&m,int id,const V*U,const double*nt){
 int a=m.links[id][0],b=m.links[id][1],l=a/4,r=b/4;
 auto& L=m.E[l];auto& R=m.E[r];int il[3],ir[3],nodes[3];
 const Mat I3={{1,0,0},{0,1,0},{0,0,1}};
 const Mat *P[2][4];
 for(int i=0;i<4;i++){P[0][i]=m.slot[l]<0?&I3:m.L+4*m.slot[l]+i;P[1][i]=m.slot[r]<0?&I3:m.L+4*m.slot[r]+i;}
 Mat J[3];int h=0;bool active=false;
 for(int i=0;i<4;i++)if(i!=a%4){
    int j=0;while(R[j]!=L[i])j++;il[h]=i;ir[h]=j;nodes[h]=L[i];
    for(int d=0;d<3;d++)for(int e=0;e<3;e++){
      double v=(*P[0][i])[d][e]-(*P[1][j])[d][e];J[h][d][e]=v;active|=v!=0;
    }h++;
 }
 if(!active)return;
 V x[2][4];for(int j=0;j<4;j++){x[0][j]=m.X[L[j]];x[1][j]=m.X[R[j]];}
 Face F;face_geometry(x[0],a%4,F);V n=F.n;Geo g[2];geometry(x[0],g[0]);geometry(x[1],g[1]);
 double scale=m.penalty*F.area/(3*fmin(g[0].vol,g[1].vol));
 double vn[3],mu[3],s=0;for(int i=0;i<3;i++){
   vn[i]=dot(n,mul(*P[0][il[i]],U[nodes[i]]));mu[i]=m.nu+nt[nodes[i]];s+=mu[i];
 }
 // Integral lambda_i * viscosity is exact. Each traction column = grad(u)n + grad(u)^T n - 2/3 div(u)n.
 for(int t=0;t<2;t++)for(int j=0;j<4;j++){
   int q=t?R[j]:L[j];auto& D=*P[t][j];V gj=g[t].g[j];double gn=dot(gj,n);
   for(int e=0;e<3;e++){
     V col={{D[0][e],D[1][e],D[2][e]}},stress{};
     plus(stress,col,gn);plus(stress,gj,dot(col,n));plus(stress,n,-2./3*dot(col,gj));
     for(int i=0;i<3;i++){
       auto& T=m.M[find(m,nodes[i],q)];auto&S=m.M[find(m,q,nodes[i])];
       auto v=tmul(J[i],stress);
       for(int d=0;d<3;d++){
          double z=-F.area*(s+mu[i])/24*v[d];
          if(z!=0){add(T.A[d][e],z);add(S.A[e][d],z);}
       }
     }
   }
 }
 // Positive degree-four triangle rule. The inflow switch can change sign within a face.
 double penalty[3][3]={},up[2][3][3]={};
 for(int q=0;q<6;q++){
   double v=q<3?.445948490915965:.091576213509771;
   double w=F.area*(q<3?.223381589678011:.109951743655322);
   double N[3]={v,v,v};N[q%3]=1-2*v;
   double Vn=0,M=0;for(int i=0;i<3;i++){Vn+=N[i]*vn[i];M+=N[i]*mu[i];}
   for(int i=0;i<3;i++)for(int j=0;j<3;j++){
      double mass=w*N[i]*N[j];penalty[i][j]+=scale*mass*M;up[Vn>0][i][j]-=mass*Vn;
   }
 }
 for(int i=0;i<3;i++)for(int j=0;j<3;j++){
   auto&M=m.M[find(m,nodes[i],nodes[j])];
   for(int d=0;d<3;d++)for(int e=0;e<3;e++){
     double z=0;for(int c=0;c<3;c++)
       z+=(penalty[i][j]*J[i][c][d]+up[0][i][j]*(*P[0][il[i]])[c][d]+up[1][i][j]*(*P[1][ir[i]])[c][d])*J[j][c][e];
     if(z!=0)add(M.A[d][e],z);
   }
 }
}

DEV void scalar_element(const Mesh&m,int e,const V*U,const double*K,const double*T,int mode,double*val,double*rhs){
   auto&t=m.E[e];Cell c(m,e,U,nullptr,K);auto&g=c.g;
   V gk{},gt{};Mat grad{};double gg[4][4],A[4][4]={},f[4]={},den[4]={};
   for(int j=0;j<4;j++){
     plus(gk,g.g[j],c.k[j]);plus(gt,g.g[j],T[t[j]]);
     if(j>0)for(int a=0;a<3;a++)for(int d=0;d<3;d++)grad[a][d]+=(c.v[j][a]-c.v[0][a])*g.g[j][d];
     for(int i=0;i<4;i++)gg[i][j]=dot(g.g[i],g.g[j]);
   }
   for(int q=0;q<(c.nf?27:4);q++){
     double N[4],wt;if(c.nf)rule(q,N,wt);else rule_light(q,N,wt);wt*=g.vol;
     double k=0,tau=0;V u{},pos{};Mat gu;for(int i=0;i<3;i++)for(int j=0;j<3;j++)gu[i][j]=grad[i][j];
     for(int j=0;j<4;j++){k+=N[j]*c.k[j];tau+=N[j]*T[t[j]];plus(u,c.v[j],N[j]);plus(pos,c.x[j],N[j]);}
     k=fmax(k,1.e-12);tau=fmax(tau,1.e-8);
     double om=1/tau,nu=m.nu,S2=0,div=0;
     for(int i=0;i<3;i++){div+=gu[i][i];for(int j=0;j<3;j++){double v=gu[i][j]+gu[j][i];S2+=.5*v*v;}}
     double d=fmax(1.e-8,m.distance[m.offset[e]+q]),d2=d*d,dk=-om*om*dot(gk,gt),CD=fmax(2*.856*dk/om,1.e-10);
     double a11=sqrt(k)/(.09*om*d),a12=500*nu/(d2*om),a13=4*.856*k/(CD*d2);
     double a1=fmin(fmin(fmax(a11,a12),a13),10.),a2=fmin(fmax(2*a11,a12),10.);
     double F1=tanh(a1*a1*a1*a1),F2=tanh(a2*a2),nt=.31*k/fmax(.31*om,sqrt(S2)*F2);
     if(mode==2){for(int j=0;j<4;j++){f[j]+=wt*N[j]*nt;den[j]+=wt*N[j];}continue;}
     double sk=.85*F1+1-F1,sw=.5*F1+.856*(1-F1),beta=.075*F1+.0828*(1-F1),gamma=5./9*F1+.44*(1-F1);
     double pm=fmax(0.,S2-2./3*div*div),pk=fmin(nt*pm,.9*k*om),op=gamma*(nt>1.e-12*nu?pk/fmax(nt,1.e-20):pm);
     double cross=2*.856*(1-F1)*dk/om,D=nu+sw*nt,react=2*D*dot(gt,gt)*om*om+(op+fmax(cross,0.))*tau,src=beta+fmax(-cross,0.)*tau*tau;
     if(mode==0){D=nu+sk*nt;react=.09*om;src=pk;}
     double metric=0,adv[4];for(int j=0;j<3;j++)for(int l=0;l<3;l++)metric+=u[j]*g.metric[j][l]*u[l];
     double tm=1/sqrt(36*D*D*g.m2+metric+react*react);
     for(int i=0;i<4;i++)adv[i]=dot(u,g.g[i]);
     for(int i=0;i<4;i++){double test=N[i]+tm*adv[i];f[i]+=wt*test*src;
       for(int j=0;j<4;j++)A[i][j]+=wt*(D*gg[i][j]+test*(adv[j]+react*N[j]));}
   }
   for(int i=0;i<4;i++){add(rhs[t[i]],f[i]);if(mode==2)add(val[t[i]],den[i]);
     else for(int j=0;j<4;j++)add(val[m.pos[16*e+4*i+j]],A[i][j]);}
}

DEV void gauge_element(const Mesh&m,int k){
 int i=m.gauge_nodes[k];auto &b=m.M[find(m,i,i)];double norm=0;
 for(int a=0;a<3;a++)for(int d=0;d<3;d++)norm+=b.A[a][d]*b.A[a][d];
 double scale=fmax(1.e-10,sqrt(norm));for(int a=0;a<3;a++)for(int d=0;d<3;d++)b.A[a][d]+=scale*m.gauge[k][a][d];
}
#ifdef __CUDACC__
__global__ void vol_kernel(Mesh m,const V*U,const double*nt,const double*K){int e=blockIdx.x*blockDim.x+threadIdx.x;if(e<m.ne)volume(m,e,U,nt,K,false);}
__global__ void face_kernel(Mesh m,const V*U,const double*nt){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<m.nf)interface_terms(m,i,U,nt);}
__global__ void gauge_kernel(Mesh m){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<m.ngauge)gauge_element(m,i);}
__global__ void scalar_kernel(Mesh m,const V*U,const double*K,const double*T,int mode,double*val,double*rhs){int e=blockIdx.x*blockDim.x+threadIdx.x;if(e<m.ne)scalar_element(m,e,U,K,T,mode,val,rhs);}
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
// Use scalar-sized byte buffers to handle C-array element types safely.
struct Bytes{void*p=nullptr;size_t n=0;Bytes(size_t n_,const void*x=nullptr):n(n_){if(n){ck(cudaMalloc(&p,n));if(x)ck(cudaMemcpy(p,x,n,cudaMemcpyHostToDevice));else ck(cudaMemset(p,0,n));}}~Bytes(){if(p)cudaFree(p);}Bytes(const Bytes&)=delete;void get(void*x){if(n)ck(cudaMemcpy(x,p,n,cudaMemcpyDeviceToHost));}};
struct DeviceMesh {
 Mesh m;
 Bytes X,E,slot,mask,L,links,wids,rp,ci,pos,M,rhs,states,distance,offset,gn,gauge;
 DeviceMesh(const Mesh&h,int nz,int nw,int nd,bool flow):m(h),X(h.n*sizeof(V),h.X),E(h.ne*sizeof(Tet),h.E),slot(h.ne*sizeof(int),h.slot),mask(h.ne*sizeof(int),h.mask),L(nw*4*sizeof(Mat),h.L),links(h.nf*sizeof(Pair),h.links),wids(nw*sizeof(Tet),h.wids),rp((h.n+1)*sizeof(int),h.rp),ci(nz*sizeof(int),h.ci),pos(16*h.ne*sizeof(int),h.pos),M(flow?nz*sizeof(Block):0),rhs(flow?h.n*sizeof(V):0),states(flow?4*nw*sizeof(WallState):0),distance(flow?0:nd*sizeof(double),h.distance),offset(flow?0:(h.ne+1)*sizeof(int),h.offset),gn(h.ngauge*sizeof(int),h.gauge_nodes),gauge(h.ngauge*sizeof(Mat),h.gauge){
 m.X=(V*)X.p;m.E=(Tet*)E.p;m.slot=(int*)slot.p;m.mask=(int*)mask.p;m.L=(Mat*)L.p;m.links=(Pair*)links.p;m.wids=(Tet*)wids.p;m.rp=(int*)rp.p;m.ci=(int*)ci.p;m.pos=(int*)pos.p;m.M=(Block*)M.p;m.rhs=(V*)rhs.p;m.states=(WallState*)states.p;m.distance=(double*)distance.p;m.offset=(int*)offset.p;m.gauge_nodes=(int*)gn.p;m.gauge=(Mat*)gauge.p;}
};
#endif
extern "C" int dcc_is_cuda(){
#ifdef __CUDACC__
 return 1;
#else
 return 0;
#endif
}
extern "C" int dcc_abi(){return 1;}
extern "C" int dcc_flow(Mesh*m,const V*U,const double*nt,const double*k,int nw,int nwall,char*msg,int cap){try{
#ifdef __CUDACC__
 int nz=m->rp[m->n];DeviceMesh d(*m,nz,nw,0,true);Bytes u(m->n*sizeof(V),U),nut(m->n*sizeof(double),nt),kk(m->n*sizeof(double),k);
 vol_kernel<<<(m->ne+63)/64,64>>>(d.m,(V*)u.p,(double*)nut.p,(double*)kk.p);ck(cudaGetLastError());
 if(m->nf){face_kernel<<<(m->nf+63)/64,64>>>(d.m,(V*)u.p,(double*)nut.p);ck(cudaGetLastError());}
 if(m->ngauge){gauge_kernel<<<(m->ngauge+63)/64,64>>>(d.m);ck(cudaGetLastError());}
 ck(cudaDeviceSynchronize());d.M.get(m->M);d.rhs.get(m->rhs);ck(cudaMemcpy(m->states,d.states.p,nwall*sizeof(WallState),cudaMemcpyDeviceToHost));
#else
 std::fill(m->M,m->M+m->rp[m->n],Block{});std::fill(m->rhs,m->rhs+m->n,V{});
 #pragma omp parallel for schedule(static)
 for(int e=0;e<m->ne;e++)volume(*m,e,U,nt,k,false);
 #pragma omp parallel for schedule(static)
 for(int i=0;i<m->nf;i++)interface_terms(*m,i,U,nt);
 #pragma omp parallel for schedule(static)
 for(int i=0;i<m->ngauge;i++)gauge_element(*m,i);
#endif
 return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int dcc_scalar(Mesh*m,const V*U,const double*K,const double*T,int mode,double*val,double*rhs,int nw,char*msg,int cap){try{
 int nz=m->rp[m->n],size=mode==2?m->n:nz;
#ifdef __CUDACC__
 DeviceMesh d(*m,nz,nw,m->offset[m->ne],false);Bytes u(m->n*sizeof(V),U),k(m->n*sizeof(double),K),t(m->n*sizeof(double),T),v(size*sizeof(double)),f(m->n*sizeof(double));
 scalar_kernel<<<(m->ne+63)/64,64>>>(d.m,(V*)u.p,(double*)k.p,(double*)t.p,mode,(double*)v.p,(double*)f.p);ck(cudaGetLastError());ck(cudaDeviceSynchronize());v.get(val);f.get(rhs);
#else
 std::fill(val,val+size,0.);std::fill(rhs,rhs+m->n,0.);
 #pragma omp parallel for schedule(static)
 for(int e=0;e<m->ne;e++)scalar_element(*m,e,U,K,T,mode,val,rhs);
#endif
 return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
