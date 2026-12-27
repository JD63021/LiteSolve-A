// FP64 OpenMP 50D pipe. Component-major local element, node-major global CSR.
#include "tet_element.hpp"
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cstdlib>
using namespace tet;
using std::min;
using std::max;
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
 const double *distance; const int *offset; double gamma;
};
inline void plus(V &x,V y,double a){for(int k=0;k<3;k++) x[k]+=a*y[k];}
inline V mul(const Mat& A,V x){
 V r{};for(int i=0;i<3;i++)for(int j=0;j<3;j++)r[i]+=A[i][j]*x[j];return r;
}
inline V tmul(const Mat& A,V x){
 V r{};for(int i=0;i<3;i++)for(int j=0;j<3;j++)r[i]+=A[j][i]*x[j];return r;
}
inline void congruence(Mat& A,const Mat& P,const Mat& Q){
 Mat T{};for(int i=0;i<3;i++)for(int k=0;k<3;k++)for(int j=0;j<3;j++)T[i][j]+=P[k][i]*A[k][j];
 for(int i=0;i<3;i++)for(int j=0;j<3;j++)A[i][j]=T[i][0]*Q[0][j]+T[i][1]*Q[1][j]+T[i][2]*Q[2][j];
}
inline int find(const Mesh&m,int i,int j){
 int p=std::lower_bound(m.ci+m.rp[i],m.ci+m.rp[i+1],j)-m.ci;
 if(p==m.rp[i+1]||m.ci[p]!=j)std::abort();
 return p;
}
inline void add(double& dest,double x){
 #pragma omp atomic update
 dest+=x;
}
struct Cell{
 Geo g;V x[4],v[4];double u[12],nut[4],k[4];Face f[4];int nf=0,opp[4]; const Mat* L=nullptr;
 Cell(const Mesh&m,int e,const V*U,const double*nt,const double*K){
   auto& t=m.E[e];int s=m.slot[e];if(m.dcc&&s>=0)L=m.L+4*s;
   for(int j=0;j<4;j++){int i=t[j];x[j]=m.X[i];v[j]=L?mul(L[j],U[i]):U[i];nut[j]=nt?nt[i]:0;k[j]=K?K[i]:0;
      for(int a=0;a<3;a++)u[4*a+j]=v[j][a];}
   if(!geometry(x,g))std::abort();
   if(s>=0)for(int j=0;j<4;j++)if(m.mask[e]&(1<<j)){
     opp[nf]=j;if(!face_geometry(x,j,f[nf]))std::abort();f[nf].free_slip=m.mask[e]&(16<<j);nf++;}
 }
};
// P1 moment contractions (same four stabilization points as the VE interior).
inline void p1(const Cell&c,double nu,Block H[4][4]){
 auto&g=c.g; V gn{},sum{};double vm=nu,tm=0,tc=0,ad[4]={},aa[4][4]={};
 for(int i=0;i<4;i++){plus(gn,g.g[i],c.nut[i]);plus(sum,c.v[i],1);vm+=.25*c.nut[i];}
 for(int q=0;q<4;q++){
   double N[4],w;rule_light(q,N,w);V v{};double visc=nu;
   for(int j=0;j<4;j++){plus(v,c.v[j],N[j]);visc+=N[j]*c.nut[j];}
   double z=36*visc*visc*g.m2;for(int a=0;a<3;a++)for(int b=0;b<3;b++)z+=v[a]*g.metric[a][b]*v[b];
   double h=1/std::sqrt(z),s=w*g.vol*h;tm+=s;tc+=w*g.vol/(h*g.g2);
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
// Static 36-point molecular stress and pressure coupling, dynamic 27-point BF3.
inline void enriched(const Cell& c,Params p,double*cache,bool init,Block H[4][4]){
 auto&g=c.g;
 if(init){
   std::fill(cache,cache+192,0.);
   for(int q=0;q<36;q++){
     double N[4],w;rule_static_wall(q,N,w);Basis b[12];basis(g,c.f,c.nf,N,b);
     for(int i=0;i<12;i++)for(int j=0;j<12;j++){
       double a=-2./3*b[i].div*b[j].div;
       for(int r=0;r<3;r++)for(int s=0;s<3;s++)a+=b[i].g[r][s]*(b[j].g[r][s]+b[j].g[s][r]);
       cache[12*i+j]+=w*g.vol*p.nu*a;
     }
     for(int i=0;i<4;i++)for(int j=0;j<12;j++)cache[144+12*i+j]-=w*g.vol*N[i]*b[j].div;
   }
 }
 double a[304]={};std::copy(cache,cache+192,a);
 for(int q=0;q<27;q++){
   Quad z;if(!prepare(g,c.f,c.nf,c.u,c.nut,p,q,z))std::abort();
   for(int j=0;j<144;j++)a[j]+=entry(g,z,p,j,1);
   for(int j=192;j<304;j++)a[j]+=entry(g,z,p,j,1);
 }
 for(int i=0;i<4;i++)for(int j=0;j<4;j++){
   auto&h=H[i][j];h.C=a[288+4*i+j];
   for(int r=0;r<3;r++){
     int I=4*r+i,J=4*r+j;
     h.B[r]=a[144+12*i+J];h.D[r]=h.B[r]+a[192+12*i+J];
     h.G[r]=a[144+12*j+I]+a[240+4*I+j];
     for(int s=0;s<3;s++)h.A[r][s]=a[12*I+4*s+j];
   }
 }
}
inline void volume(const Mesh&m,int e,const V* U,const double*nt,const double*K,bool init){
 auto&t=m.E[e];Cell c(m,e,U,nt,K);Params p{m.nu,1.,1.,1.,!m.dcc};
 Block H[4][4]{};V b[4]{};
 if(!m.dcc&&c.nf)enriched(c,p,m.stat+192*m.slot[e],init,H);
 else p1(c,m.nu,H);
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
const Mat I3={{1,0,0},{0,1,0},{0,0,1}};
inline void interface_terms(const Mesh&m,int id,const V*U,const double*nt){
 int a=m.links[id][0],b=m.links[id][1],l=a/4,r=b/4;
 auto& L=m.E[l];auto& R=m.E[r];int il[3],ir[3],nodes[3];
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
 double scale=m.penalty*F.area/(3*min(g[0].vol,g[1].vol));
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
extern "C" void flow(Mesh*m,const V*U,const double*nt,const double*k,int init){
 std::fill(m->M,m->M+m->rp[m->n],Block{});
 std::fill(m->rhs,m->rhs+m->n,V{});
 #pragma omp parallel for schedule(static)
 for(int e=0;e<m->ne;e++)volume(*m,e,U,nt,k,init);
 if(m->dcc){
  #pragma omp parallel for schedule(static)
  for(int i=0;i<m->nf;i++)interface_terms(*m,i,U,nt);
 }
}
// Compact k-tau SST. Recompute velocity and gradient using the local physical velocity.
extern "C" void scalar(const Mesh*m,const V*U,const double*K,const double*T,int mode,double*val,double*rhs,const double*lagged_nut){
 std::fill(val,val+(mode==2?m->n:m->rp[m->n]),0.);
 std::fill(rhs,rhs+m->n,0.);
 #pragma omp parallel for schedule(static)
 for(int e=0;e<m->ne;e++){
   auto&t=m->E[e];Cell c(*m,e,U,nullptr,K);auto&g=c.g;
   V gk{},gt{};Mat grad{};double gg[4][4],A[4][4]={},f[4]={},den[4]={};
   for(int j=0;j<4;j++){
     plus(gk,g.g[j],c.k[j]);plus(gt,g.g[j],T[t[j]]);
     if(j>0)for(int a=0;a<3;a++)for(int d=0;d<3;d++)grad[a][d]+=(c.v[j][a]-c.v[0][a])*g.g[j][d];
     for(int i=0;i<4;i++)gg[i][j]=dot(g.g[i],g.g[j]);
   }
   for(int q=0;q<(c.nf?27:4);q++){
     double N[4],wt;if(c.nf)rule(q,N,wt);else rule_light(q,N,wt);wt*=g.vol;
     double k=0,tau=0;V u{},pos{};Mat gu;std::memcpy(gu,grad,sizeof(gu));
     for(int j=0;j<4;j++){k+=N[j]*c.k[j];tau+=N[j]*T[t[j]];plus(u,c.v[j],N[j]);plus(pos,c.x[j],N[j]);}
     if(!m->dcc)for(int j=0;j<c.nf;j++){
        auto&F=c.f[j];int a=F.local[0],b=F.local[1],d=F.local[2];V s=c.v[a];plus(s,c.v[b],1);plus(s,c.v[d],1);
        double coeff=-20*dot(F.n,s);plus(u,F.n,coeff*N[a]*N[b]*N[d]);
        V z{};plus(z,g.g[a],N[b]*N[d]);plus(z,g.g[b],N[a]*N[d]);plus(z,g.g[d],N[a]*N[b]);
        for(int r=0;r<3;r++)for(int h=0;h<3;h++)gu[r][h]+=coeff*F.n[r]*z[h];
     }
     k=max(k,1.e-12);tau=max(tau,1.e-8);
     double om=1/tau,nu=m->nu,S2=0,div=0;
     for(int i=0;i<3;i++){div+=gu[i][i];for(int j=0;j<3;j++){double v=gu[i][j]+gu[j][i];S2+=.5*v*v;}}
     double d=max(1.e-8,m->distance[m->offset[e]+q]),d2=d*d,dk=-om*om*dot(gk,gt),CD=max(2*.856*dk/om,1.e-10);
     double a11=sqrt(k)/(.09*om*d),a12=500*nu/(d2*om),a13=4*.856*k/(CD*d2);
     double a1=min(min(max(a11,a12),a13),10.),a2=min(max(2*a11,a12),10.);
     double F1=tanh(a1*a1*a1*a1),F2=tanh(a2*a2),nt=.31*k/max(.31*om,sqrt(S2)*F2);
     if(mode==2){for(int j=0;j<4;j++){f[j]+=wt*N[j]*nt;den[j]+=wt*N[j];}continue;}
     double sk=.85*F1+1-F1,sw=.5*F1+.856*(1-F1),beta=.075*F1+.0828*(1-F1),gamma=5./9*F1+.44*(1-F1);
     double pm=max(0.,S2-2./3*div*div),pk=min(nt*pm,.9*k*om),op=gamma*(nt>1.e-12*nu?pk/max(nt,1.e-20):pm);
     double cross=2*.856*(1-F1)*dk/om,D=nu+sw*nt,react=2*D*dot(gt,gt)*om*om+(op+max(cross,0.))*tau,src=beta+max(-cross,0.)*tau*tau;
     if(mode==0){D=nu+sk*nt;react=.09*om;src=pk;}
     double metric=0,adv[4];for(int j=0;j<3;j++)for(int l=0;l<3;l++)metric+=u[j]*g.metric[j][l]*u[l];
     double tm=1/sqrt(36*D*D*g.m2+metric+react*react);
     for(int i=0;i<4;i++)adv[i]=dot(u,g.g[i]);
     for(int i=0;i<4;i++){double test=N[i]+tm*adv[i];f[i]+=wt*test*src;
       for(int j=0;j<4;j++)A[i][j]+=wt*(D*gg[i][j]+test*(adv[j]+react*N[j]));}
   }
   // Same lagged tau penalty as centroid_tau.hpp on the GPU.
   if(mode==1 && c.nf && m->gamma>0){
     double nt=0;
     for(int j=0;j<4;j++)nt+=.25*lagged_nut[t[j]];
     for(int l=0;l<c.nf;l++){
       auto F=c.f[l];if(F.free_slip)continue;
       auto s=m->states[m->wids[m->slot[e]][c.opp[l]]];
       const double weight=m->gamma*F.area/F.y*(m->nu+.5*nt);
       for(int i=0;i<4;i++){
         f[i]+=.25*weight/max(1.e-8,s.omega);
         for(int j=0;j<4;j++)A[i][j]+=weight/16;
       }
     }
   }
   for(int i=0;i<4;i++){add(rhs[t[i]],f[i]);if(mode==2)add(val[t[i]],den[i]);
     else for(int j=0;j<4;j++)add(val[m->pos[16*e+4*i+j]],A[i][j]);}
 }
}
extern "C" void positions(Mesh*m,int*pos){
 #pragma omp parallel for
 for(int e=0;e<m->ne;e++)for(int i=0;i<4;i++)for(int j=0;j<4;j++)pos[16*e+4*i+j]=find(*m,m->E[e][i],m->E[e][j]);
}
extern "C" void predictor(Mesh*m,V*U,const double*p,const Mat*inv,int sweeps,double damping,double*norms,double*res,const int*order){
 double rm=0,rc=0;
 for(int it=0;it<=sweeps;it++)for(int row=0;row<m->n;row++){
   int i=it?order[row]:row;
   V b=m->rhs[i];double z=0;
   for(int k=m->rp[i];k<m->rp[i+1];k++){
     auto&h=m->M[k];int j=m->ci[k];plus(b,mul(h.A,U[j]),-1);plus(b,h.G,-p[j]);
     if(it==0)z+=dot(h.D,U[j])-h.C*p[j];
   }
   if(it==0){
      if(inv[i][0][0]!=0||inv[i][1][1]!=0||inv[i][2][2]!=0)rm+=dot(b,b);
      rc+=z*z;
   }else plus(U[i],mul(inv[i],b),damping);
 }
 for(int i=0;i<m->n;i++){
   double z=0;for(int k=m->rp[i];k<m->rp[i+1];k++){
     auto&h=m->M[k];int j=m->ci[k];z+=dot(h.D,U[j])-h.C*p[j];
   }res[i]=z;
 }
 norms[0]=sqrt(rm);norms[1]=sqrt(rc);
}
extern "C" void fgs(Mesh*m,const double*val,const double*rhs,double*y,const int*fixed,int sweeps,const int*order){
 for(int it=0;it<sweeps;it++)for(int row=0;row<m->n;row++){
   int i=order[row]; if(fixed[i])continue;
   double di=0,b=rhs[i];
   for(int k=m->rp[i];k<m->rp[i+1];k++){
     int j=m->ci[k];if(j==i)di=val[k];else b-=val[k]*y[j];
   }
   y[i]=b/di;
 }
}
// Compare the fast algebra to a direct quadrature and contraction of all 304 terms.
extern "C" double check_p1(Mesh*m,V*U,double*nt,double*K){
 double err=0; Params p{m->nu,1,1,1,0};
 for(int e=0;e<m->ne;e+=1+m->ne/320){
    Cell c(*m,e,U,nt,K);Block h[4][4]{};p1(c,m->nu,h);
    double v[304]={};
    for(int q=0;q<4;q++){
      Quad z;prepare(c.g,c.f,c.nf,c.u,c.nut,p,q,z,1);
      for(int i=0;i<304;i++)v[i]+=entry(c.g,z,p,i);
    }
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
      auto &a=h[i][j];err=max(err,fabs(a.C-v[288+4*i+j]));
      for(int r=0;r<3;r++){
        int I=4*r+i,J=4*r+j;
        err=max(err,fabs(a.B[r]-v[144+12*i+J]));
        err=max(err,fabs(a.D[r]-v[192+12*i+J]));
        err=max(err,fabs(a.G[r]-v[240+4*I+j]));
        for(int s=0;s<3;s++)err=max(err,fabs(a.A[r][s]-v[12*I+4*s+j]));
      }
    }
 }return err;
}
