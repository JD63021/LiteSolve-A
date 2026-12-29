#pragma once
// One BF3 face. The mathematical rule and moments are from the installed source.
namespace tet {
#define AD __host__ __device__ inline
#ifndef __CUDACC__
#undef AD
#define AD inline
#endif
namespace one {
struct V { float x[3]; AD float& operator[](int i){return x[i];} AD float operator[](int i)const{return x[i];} };
AD float dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
struct Geo {V g[4]; float metric[3][3], m2,g2,vol;};
struct Face {int local[3]; V n; float area,y;};
struct Params {float nu,gd,supg,pspg;int bf;};
AD void rule(int k,float* N,float& w){float Nd[4],wd;tet::rule(k,Nd,wd);for(int j=0;j<4;j++)N[j]=float(Nd[j]);w=float(wd);}
struct Work {Geo g; Face f[1]; int nf; float u[12],nut[4];};
struct Request {Params p;};
struct MomentData {V gn;float nu_int,tm_int,tc_int,adv_tm[4],conv[16],advadv[16],gg[16];};
AD float moment_viscstrong(const MomentData&m,V gj,int a,int b){return -(a==b?dot(m.gn,gj):0.f)-m.gn[b]*gj[a]+2.f/3*m.gn[a]*gj[b];}
AD float moment_entry(Request r,const Work&w,const MomentData&m,int k){
 if(k<144){int i=k/12,j=k%12,a=i/4,b=j/4,ii=i%4,jj=j%4,ij=4*ii+jj;auto gi=w.g.g[ii],gj=w.g.g[jj];
 float vm=(a==b?m.gg[ij]:0.f)+gi[b]*gj[a]-2.f/3*gi[a]*gj[b];
 return m.nu_int*vm+(a==b?m.conv[ij]+r.p.supg*m.advadv[ij]:0.f)+r.p.gd*m.tc_int*gi[a]*gj[b]+r.p.supg*m.adv_tm[ii]*moment_viscstrong(m,gj,a,b);}
 if(k<192)return 0.f;
 if(k<240){int i=(k-192)/12,j=(k-192)%12,b=j/4,jj=j%4;auto gi=w.g.g[i],gj=w.g.g[jj];float v=0.f;for(int a=0;a<3;a++)v+=gi[a]*moment_viscstrong(m,gj,a,b);return -r.p.pspg*(gi[b]*m.adv_tm[jj]+m.tm_int*v);}
 if(k<288){int i=(k-240)/4,j=(k-240)%4;return r.p.supg*m.adv_tm[i%4]*w.g.g[j][i/4];}
 return r.p.pspg*m.tm_int*m.gg[k-288];
}
struct LRBubble {float val; V grad,strong; float adv;};
struct LRQuad {float N[4],w,nu,tm,tc,adv[4]; LRBubble b[1];};
struct LRData {LRQuad q[27];MomentData m;float coeff[1][12];};
AD void lr_coeff(const Work&w,LRData&d,int f){for(int i=0;i<12;i++){bool on=false;for(int j=0;j<3;j++)on=on||i%4==w.f[f].local[j];d.coeff[f][i]=on?(-20.f/27*w.f[f].n[i/4]):0.f;}}
AD bool lr_quad(Request r,const Work&w,const LRData&d,int q,LRQuad&z){
 rule(q,z.N,z.w);z.w*=w.g.vol;z.nu=r.p.nu;V wind{},gn{};
 for(int i=0;i<4;i++){z.nu+=w.nut[i]*z.N[i];for(int a=0;a<3;a++){wind[a]+=z.N[i]*w.u[4*a+i];gn[a]+=w.nut[i]*w.g.g[i][a];}}
 // Each scalar bubble and gradient computed exactly once, not once per corrected basis.
 for(int f=0;f<1;f++){
  auto F=w.f[f];auto &b=z.b[f];int i=F.local[0],j=F.local[1],k=F.local[2];b.val=27*z.N[i]*z.N[j]*z.N[k];b.grad={};V hn{};float lap=0.f;
  for(int a=0;a<3;a++){int p=F.local[a],s=F.local[(a+1)%3],t=F.local[(a+2)%3];auto gs=w.g.g[s],gt=w.g.g[t];float h=27*z.N[p];lap+=2*h*dot(gs,gt);float ds=dot(gs,F.n),dt=dot(gt,F.n);
   for(int l=0;l<3;l++){b.grad[l]+=27*z.N[s]*z.N[t]*w.g.g[p][l];hn[l]+=h*(gs[l]*dt+gt[l]*ds);}}
  float alpha=0.f;for(int l=0;l<12;l++)alpha+=d.coeff[f][l]*w.u[l];for(int a=0;a<3;a++){wind[a]+=alpha*b.val*F.n[a];b.strong[a]=F.n[a]*lap+hn[a]/3;}
 }
 float metric=36*z.nu*z.nu*w.g.m2;for(int a=0;a<3;a++)for(int b=0;b<3;b++)metric+=wind[a]*w.g.metric[a][b]*wind[b];float tm=1/sqrtf(metric),tc=1/(tm*w.g.g2);if(!(z.nu>0)||!::lite_math::finite_value(tm)||!::lite_math::finite_value(tc))return false;z.tm=z.w*tm;z.tc=z.w*tc;
 for(int i=0;i<4;i++)z.adv[i]=dot(wind,w.g.g[i]);
 for(int f=0;f<1;f++){auto &b=z.b[f];V n=w.f[f].n;float gn_g=dot(gn,b.grad),gn_n=dot(gn,n),div=dot(n,b.grad);b.adv=dot(wind,b.grad);for(int a=0;a<3;a++)b.strong[a]=n[a]*(b.adv-gn_g)-gn_n*b.grad[a]-z.nu*b.strong[a]+2.f/3*gn[a]*div;}
 return true;
}
AD void lr_moment(Request r,const Work&w,LRData&d,int k){auto &m=d.m;int i=k/4,j=k%4;float conv=0.f,advadv=0.f;for(int q=0;q<27;q++){const auto&z=d.q[q];conv+=z.w*z.N[i]*z.adv[j];advadv+=z.tm*z.adv[i]*z.adv[j];}m.conv[k]=conv;m.advadv[k]=advadv;m.gg[k]=dot(w.g.g[i],w.g.g[j]);
 if(k<4){float a=0.f;for(int q=0;q<27;q++)a+=d.q[q].tm*d.q[q].adv[k];m.adv_tm[k]=a;}
 if(k==0){m.gn={};m.nu_int=m.tm_int=m.tc_int=0.f;for(int l=0;l<4;l++)for(int a=0;a<3;a++)m.gn[a]+=w.nut[l]*w.g.g[l][a];for(int q=0;q<27;q++){const auto&z=d.q[q];m.nu_int+=z.w*(z.nu-r.p.nu);m.tm_int+=z.tm;m.tc_int+=z.tc;}}
}
struct LRStabData {float advb[1][4],divb[1],badv[1];V advstrong[1][4],strong[1];};
AD void lr_stab_moment(const Work&w,const LRData&d,LRStabData&s,int k){int f=k/4,i=k%4;float ab=0.f,db=0.f,ba=0.f;V as{},bs{};V n=w.f[f].n;
 for(int q=0;q<27;q++){const auto&z=d.q[q];const auto&b=z.b[f];ab+=z.tm*z.adv[i]*b.adv;for(int a=0;a<3;a++)as[a]+=z.tm*z.adv[i]*b.strong[a];if(i==0){db+=z.tc*dot(n,b.grad);ba+=z.tm*b.adv;for(int a=0;a<3;a++)bs[a]+=z.tm*b.strong[a];}}
 s.advb[f][i]=ab;s.advstrong[f][i]=as;if(i==0){s.divb[f]=db;s.badv[f]=ba;s.strong[f]=bs;}
}
AD float lr_stab_cross(Request r,const Work&w,const LRData&d,const LRStabData&s,int i,int j){
 if(i<12){int a=i/4,k=i%4,f=j-12;return r.p.gd*w.g.g[k][a]*s.divb[f]+r.p.supg*s.advstrong[f][k][a];}
 int f=i-12,b=j/4,k=j%4;V n=w.f[f].n;float strong=0.f;for(int a=0;a<3;a++)strong+=n[a]*moment_viscstrong(d.m,w.g.g[k],a,b);return r.p.gd*s.divb[f]*w.g.g[k][b]+r.p.supg*(n[b]*s.advb[f][k]+strong*s.badv[f]);
}
AD void convert(const tet::Work&w,Work&f){f.nf=1;f.g.vol=float(w.g.vol);f.g.m2=float(w.g.m2);f.g.g2=float(w.g.g2);for(int i=0;i<4;i++){f.nut[i]=float(w.nut[i]);for(int a=0;a<3;a++)f.g.g[i][a]=float(w.g.g[i][a]);}for(int a=0;a<3;a++)for(int b=0;b<3;b++)f.g.metric[a][b]=float(w.g.metric[a][b]);for(int j=0;j<12;j++)f.u[j]=float(w.u[j]);for(int j=0;j<1;j++){for(int a=0;a<3;a++){f.f[j].local[a]=w.f[j].local[a];f.f[j].n[a]=float(w.f[j].n[a]);}f.f[j].area=float(w.f[j].area);f.f[j].y=float(w.f[j].y);}}
AD Request params(tet::Request r){return {{float(r.p.nu),float(r.p.gd),float(r.p.supg),float(r.p.pspg),r.p.bf}};}
} // namespace one

namespace one {
struct FaceTerms {float left[12],right[12],bb,D[4],G[4];};

// Integrate both cross entries for a given P1 basis in the same thread.
// The viscous factors are symmetric. Keep separate advection contributions.
AD void cross_pair(Request r, const Work& f, const LRData& d,
                   const LRStabData& stab, FaceTerms& a, int k) {
    const V n=f.f[0].n;
    if(k<12){
        const int axis=k/4, j=k%4;
        const V g=f.g.g[j];
        const float ng=dot(n,g);
        float l=lr_stab_cross(r,f,d,stab,k,12);
        float h=lr_stab_cross(r,f,d,stab,12,k);
#pragma unroll 1
        for(int q=0;q<27;q++){
            const auto& z=d.q[q]; const auto& b=z.b[0];
            const float divb=dot(n,b.grad);
            const float vm=n[axis]*dot(g,b.grad)+b.grad[axis]*ng-2.f/3*g[axis]*divb;
            const float visc=(z.nu-r.p.nu)*vm;
            l+=z.w*(visc+n[axis]*z.N[j]*b.adv);
            h+=z.w*(visc+n[axis]*b.val*z.adv[j]);
        }
        a.left[k]=l; a.right[k]=h;
    } else if(k==12) {
        float v=0.f;
        const float nn=dot(n,n);
#pragma unroll 1
        for(int q=0;q<27;q++){
            const auto& z=d.q[q];const auto& b=z.b[0];
            const float divb=dot(n,b.grad);
            const float vm=nn*dot(b.grad,b.grad)+divb*divb-2.f/3*divb*divb;
            v+=z.w*((z.nu-r.p.nu)*vm+nn*b.val*b.adv);
            v+=r.p.gd*z.tc*divb*divb+r.p.supg*z.tm*b.adv*dot(n,b.strong);
        }
        a.bb=v;
    }
    if(k<4){
        a.D[k]=-r.p.pspg*dot(f.g.g[k],stab.strong[0]);
        a.G[k]=r.p.supg*stab.badv[0]*dot(n,f.g.g[k]);
    }
}
AD float entry_one(Request p,const Work& f,const LRData& d,const FaceTerms& a,int k){
    float v=moment_entry(p,f,d.m,k);
    const float* c=d.coeff[0];
    if(k<144){
        int i=k/12,j=k%12;
        v+=c[i]*a.right[j]+c[j]*a.left[i];
        v+=c[i]*a.bb*c[j];
    }else if(k>=192 && k<240){
        v+=a.D[(k-192)/12]*c[(k-192)%12];
    }else if(k>=240 && k<288){
        v+=c[(k-240)/4]*a.G[k%4];
    }
    return v;
}
inline bool local_one(tet::Request r,const tet::Work& w,float* sum){
    Work f; convert(w,f); auto p=params(r); LRData d; LRStabData s; FaceTerms a;
    lr_coeff(f,d,0);
    for(int q=0;q<27;q++)if(!lr_quad(p,f,d,q,d.q[q]))return false;
    for(int i=0;i<16;i++)lr_moment(p,f,d,i);
    for(int i=0;i<4;i++)lr_stab_moment(f,d,s,i);
    for(int k=0;k<13;k++)cross_pair(p,f,d,s,a,k);
    for(int k=0;k<entries;k++)sum[k]=entry_one(p,f,d,a,k);
    return true;
}
#ifdef __CUDACC__
template<int T> __global__ void volume_one(tet::Request r,const int*ids){
    const int e=ids[blockIdx.x],t=threadIdx.x;
    __shared__ tet::Work w; __shared__ Work f; __shared__ LRData d;
    __shared__ LRStabData s; __shared__ FaceTerms a; __shared__ int bad;
    if(!t){
        bad=!tet::load(r,e,w)||w.nf!=1;
        if(!bad)convert(w,f);
    }
    __syncthreads();
    if(bad){if(!t)tet::fail(r.err);return;}
    auto p=params(r);
    if(t<16)tet::make_slot(r,w,t);
    if(t<12)d.coeff[0][t]=t%4==w.opp[0]?0.f:(-20.f/27)*f.f[0].n[t/4];
    __syncthreads();
    if(t<27&&!lr_quad(p,f,d,t,d.q[t]))atomicExch(&bad,1);
    __syncthreads();
    if(bad){if(!t)tet::fail(r.err);return;}
    if(t<16)lr_moment(p,f,d,t);
    if(t>=16&&t<20)lr_stab_moment(f,d,s,t-16);
    __syncthreads();
    if(t<13)cross_pair(p,f,d,s,a,t);
    __syncthreads();
    // Dynamic B entries are zero in this operator.
#pragma unroll 1
    for(int i=t;i<256;i+=T){
        int k=i<144?i:i+48;
        float v=entry_one(p,f,d,a,k);
        if(v!=0.f)tet::store(r,w,k,v);
    }
}
#endif
}
#undef AD
}

