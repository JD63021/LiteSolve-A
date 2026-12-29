#pragma once
#include <cmath>
#include "lite_finite.hpp"
#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif
namespace tet {
struct V { float x[3]; HD float& operator[](int i){return x[i];} HD float operator[](int i)const{return x[i];} };
HD float dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
HD V sub(V a,V b){return {{a[0]-b[0],a[1]-b[1],a[2]-b[2]}};}
HD V cross(V a,V b){return {{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}};}
// formulation bits: 1 legacy metric; 2 additive algebraic rates; 4 legacy quadrature
constexpr int LEGACY_METRIC=1, ALGEBRAIC_TAU=2, LEGACY_QUADRATURE=4;
struct Geo {V g[4]; float metric[3][3], m2,g2,vol;};
HD bool geometry(const V* x,Geo& q,int mode=0){V a=sub(x[1],x[0]),b=sub(x[2],x[0]),c=sub(x[3],x[0]); V r[3]={cross(b,c),cross(c,a),cross(a,b)};float d=dot(a,r[0]);if(!(d>0)||!::lite_math::finite_value(d))return false;q={};q.vol=d/6;for(int i=0;i<3;i++)for(int j=0;j<3;j++){q.g[i+1][j]=r[i][j]/d;q.g[0][j]-=q.g[i+1][j];}if(mode&LEGACY_METRIC){q.g2=dot(q.g[0],q.g[0]);for(int i=0;i<3;i++)for(int j=0;j<3;j++){for(int k=1;k<4;k++)q.metric[i][j]+=q.g[k][i]*q.g[k][j];q.m2+=q.metric[i][j]*q.metric[i][j];}}else{for(int k=0;k<4;k++)q.g2+=.25f*dot(q.g[k],q.g[k]);for(int i=0;i<3;i++)for(int j=0;j<3;j++){for(int k=0;k<4;k++)q.metric[i][j]+=.75f*q.g[k][i]*q.g[k][j];q.m2+=q.metric[i][j]*q.metric[i][j];}}return q.g2>0&&::lite_math::finite_value(q.m2);}
struct Face {int local[3]; V n; float area,y;};
HD bool face_geometry(const V* x,int opposite,Face& f){int k=0;for(int i=0;i<4;i++)if(i!=opposite)f.local[k++]=i; V a=x[f.local[0]],b=x[f.local[1]],c=x[f.local[2]];V cr=cross(sub(b,a),sub(c,a));float l=sqrtf(dot(cr,cr));if(!(l>0))return false;f.area=l/2;float s=dot(cr,sub(x[opposite],a))>0?-1:1;for(int j=0;j<3;j++)f.n[j]=s*cr[j]/l;f.y=-dot(f.n,sub(x[opposite],a))/4;return f.y>0;}
struct Basis {V v;float g[3][3];float div; V viscstrong;};
HD void basis(const Geo& q,const Face* faces,int nf,const float* N,Basis* b){for(int i=0;i<12;i++){b[i]={};int a=i/4,j=i%4;b[i].v[a]=N[j];for(int d=0;d<3;d++)b[i].g[a][d]=q.g[j][d];}
 for(int f=0;f<nf;f++){auto F=faces[f];int i=F.local[0],j=F.local[1],k=F.local[2];int ids[3]={i,j,k};float val=27*N[i]*N[j]*N[k];V grad{};float H[3][3]{};for(int a=0;a<3;a++){int p=ids[a],r=ids[(a+1)%3],s=ids[(a+2)%3];for(int d=0;d<3;d++){grad[d]+=27*N[r]*N[s]*q.g[p][d];for(int e=0;e<3;e++)H[d][e]+=27*N[p]*(q.g[r][d]*q.g[s][e]+q.g[s][d]*q.g[r][e]);}}float lap=H[0][0]+H[1][1]+H[2][2];for(int a=0;a<3;a++)for(int t=0;t<3;t++){auto& B=b[4*a+ids[t]];float coeff=-20.f/27*F.n[a];for(int d=0;d<3;d++){float v=coeff*F.n[d];B.v[d]+=v*val;B.viscstrong[d]+=v*lap;for(int e=0;e<3;e++){B.g[d][e]+=v*grad[e];B.viscstrong[e]+=v*H[e][d]/3;}}}}
 for(int i=0;i<12;i++)for(int a=0;a<3;a++)b[i].div+=b[i].g[a][a];}
struct Params {float nu,gd,supg,pspg;int bf;int formulation=0;};
static_assert(sizeof(Params)==24,"ElementParams ABI");
struct Quad {Basis b[12];V adv[12],strong[12];float N[4],w,nu,tm,tc;};
HD void rule_legacy(int k,float* N,float& w){const float x[3]={.11270166537925831148f,.5f,.88729833462074168852f},v[3]={5.f/18,4.f/9,5.f/18};int i=k/9,j=k/3%3,l=k%3;float a=x[i],b=x[j],c=x[l];N[0]=(1-a)*(1-b)*(1-c);N[1]=a;N[2]=(1-a)*b;N[3]=(1-a)*(1-b)*c;w=6*v[i]*v[j]*v[l]*(1-a)*(1-a)*(1-b);}
// Normalized weights on affine tetrahedron. Four-point rule exact through degree 2.
HD void rule_light(int k,float* N,float& w){for(int j=0;j<4;j++)N[j]=.13819660112501051518f;N[k]=.58541019662496845446f;w=.25f;}
// 4x3x3 Duffy rule exact for total polynomial degree <=4 (including Jacobian).
HD void rule_static_legacy(int k,float* N,float& w){const float x[4]={.0694318442029737124f,.330009478207571868f,.669990521792428132f,.930568155797026288f},v[4]={.173927422568726929f,.326072577431273071f,.326072577431273071f,.173927422568726929f};const float y[3]={.11270166537925831148f,.5f,.88729833462074168852f},z[3]={5.f/18,4.f/9,5.f/18};int i=k/9,j=k/3%3,l=k%3;float a=x[i],b=y[j],c=y[l];N[0]=(1-a)*(1-b)*(1-c);N[1]=a;N[2]=(1-a)*b;N[3]=(1-a)*(1-b)*c;w=6*v[i]*z[j]*z[l]*(1-a)*(1-a)*(1-b);}
HD void rule(int k,float* N,float& w,int mode=0){
 if(mode&LEGACY_QUADRATURE){rule_legacy(k,N,w);return;}
 if(k<12){int group=k/4,special=k%4;const float a[3]={.3561913862225449f,.877978124396166f,.0329863295731731f};const float b[3]={.2146028712591517f,.0406739585346113f,.3223378901422757f};const float weights[3]={.0399227502581679f,.0100772110553207f,.0553571815436544f};for(int j=0;j<4;j++)N[j]=j==special?a[group]:b[group];w=weights[group];}
 else if(k<24){int i=(k-12)/3,j=(k-12)%3;if(j>=i)++j;for(int l=0;l<4;l++)N[l]=l==i?.2696723314583159f:(l==j?.6030056647916491f:.0636610018750175f);w=.0482142857142857f;}
 else{for(int j=0;j<4;j++)N[j]=.25f;w=0.f;}
}
HD void rule_static_wall(int k,float* N,float& w,int mode=0){if(mode&LEGACY_QUADRATURE)rule_static_legacy(k,N,w);else rule(k,N,w,mode);}
// Preserve the validated quadratic rate summation, including operation order.
// Additive algebraic alternative uses the same directional metric and diffusion scale.
HD float tau_sqrt(float x){return sqrtf(x);}

template<class T,class Vec,class Geometry> HD T momentum_tau(Vec wind,const Geometry& g,T nu,int mode){
 if(mode&ALGEBRAIC_TAU){T adv=0;for(int a=0;a<3;a++)for(int b=0;b<3;b++)adv+=wind[a]*g.metric[a][b]*wind[b];return T(1)/(tau_sqrt(T(fmaxf(T(0),adv)))+T(6)*nu*tau_sqrt(g.m2));}
 T m=T(36)*nu*nu*g.m2;for(int a=0;a<3;a++)for(int b=0;b<3;b++)m+=wind[a]*g.metric[a][b]*wind[b];return T(1)/tau_sqrt(m);
}
HD float scalar_tau(V wind,const Geo& g,float D,float react,int mode){float adv=0;for(int a=0;a<3;a++)for(int b=0;b<3;b++)adv+=wind[a]*g.metric[a][b]*wind[b];if(mode&ALGEBRAIC_TAU)return 1/(sqrtf(fmaxf(0.f,adv))+6*D*sqrtf(g.m2)+fabsf(react));return 1/sqrtf(36*D*D*g.m2+adv+react*react);}
HD bool prepare(const Geo& g,const Face* f,int nf,const float* u,const float* nut,Params p,int k,Quad& z,int light=0){z={};if(light)rule_light(k,z.N,z.w);else rule(k,z.N,z.w,p.formulation);z.w*=g.vol;basis(g,f,p.bf?nf:0,z.N,z.b);V wind{},gn{};z.nu=p.nu;for(int i=0;i<4;i++){z.nu+=nut[i]*z.N[i];for(int d=0;d<3;d++)gn[d]+=nut[i]*g.g[i][d];}for(int i=0;i<12;i++)for(int d=0;d<3;d++)wind[d]+=z.b[i].v[d]*u[i];z.tm=momentum_tau(wind,g,z.nu,p.formulation);z.tc=1/(z.tm*g.g2);if(!(z.nu>0)||!::lite_math::finite_value(z.tc)||!::lite_math::finite_value(z.tm))return false;for(int i=0;i<12;i++)for(int a=0;a<3;a++){auto& b=z.b[i];for(int d=0;d<3;d++){z.adv[i][a]+=b.g[a][d]*wind[d];z.strong[i][a]-=gn[d]*(b.g[a][d]+b.g[d][a]);}z.strong[i][a]+=z.adv[i][a]-z.nu*b.viscstrong[a]+2.f/3*gn[a]*b.div;}return true;}
// Entry ordering A(144), B(48), D(48), G(48), C(16); B,D are 4x12, G 12x4.
constexpr int entries=304;
HD float entry(const Geo& g,const Quad& q,Params p,int k,int split=0,int stab_only=0){float v=0;if(k<144){int i=k/12,j=k%12;auto a=q.b[i],b=q.b[j];float vm=-2.f/3*a.div*b.div;for(int d=0;d<3;d++)for(int e=0;e<3;e++)vm+=a.g[d][e]*(b.g[d][e]+b.g[e][d]);v=(stab_only?0.f:((q.nu-(split?p.nu:0))*vm+dot(a.v,q.adv[j])))+p.gd*q.tc*a.div*b.div+p.supg*q.tm*dot(q.adv[i],q.strong[j]);}else if(k<192){int i=(k-144)/12,j=(k-144)%12;v=split?0.f:-q.N[i]*q.b[j].div;}else if(k<240){int i=(k-192)/12,j=(k-192)%12;v=(split?0.f:-q.N[i]*q.b[j].div)-p.pspg*q.tm*dot(g.g[i],q.strong[j]);}else if(k<288){int i=(k-240)/4,j=(k-240)%4;v=(split?0.f:-q.N[j]*q.b[i].div)+p.supg*q.tm*dot(q.adv[i],g.g[j]);}else{int i=(k-288)/4,j=(k-288)%4;v=p.pspg*q.tm*dot(g.g[i],g.g[j]);}return q.w*v;}
struct WallState {V ut;float speed,fr,beta,yp,omega;};
HD WallState wallstate(const Geo& g,const Face* f,int nf,int idx,const float* u,const float* k,Params p){float N[4]={.25f,.25f,.25f,.25f};Basis b[12];basis(g,f,p.bf?nf:0,N,b);WallState w{};auto F=f[idx];float kc=0;for(int i=0;i<4;i++)kc+=k[i]/4;for(int i=0;i<12;i++)for(int d=0;d<3;d++)w.ut[d]+=b[i].v[d]*u[i];float un=dot(w.ut,F.n);for(int d=0;d<3;d++)w.ut[d]-=un*F.n[d];w.speed=sqrtf(dot(w.ut,w.ut));float lo=0,hi=fmaxf(w.speed+sqrtf(p.nu*w.speed/F.y),1e-9f);for(int i=0;i<45;i++){float mid=(lo+hi)/2,up=w.speed/fmaxf(mid,1e-20f),t=.4f*up;float sp=up+expf(-2.2f)*(expf(fminf(t,80.f))-1-t-t*t/2-t*t*t/6);if(sp>F.y*mid/p.nu)lo=mid;else hi=mid;}w.fr=(lo+hi)/2;w.beta=w.speed>1e-10f?w.fr*w.fr/w.speed:p.nu/F.y;w.yp=w.fr*F.y/p.nu;float lam=expf(-F.y*sqrtf(fmaxf(kc,1e-12f))/p.nu/10);w.omega=lam*6*p.nu/(.075f*F.y*F.y)+(1-lam)*w.fr/(.3f*.4f*F.y);return w;}
HD float wall_matrix(Face f,WallState w,int i,int j){int a=i/3,b=j/3,r=i%3,s=j%3;return f.area*w.beta*(1+(r==s))/12*((a==b?1.f:0.f)-f.n[a]*f.n[b]);}
}
#undef HD
