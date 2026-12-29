#ifndef LITE_EXPORT
#ifdef _WIN32
#define LITE_EXPORT __declspec(dllexport)
#else
#define LITE_EXPORT
#endif
#endif
#pragma once
// Included inside rn after FlowSpace. One entry per PHYSICAL wall face.
// A face is evaluated at the owner centroid, N_j=1/4 for all four vertices.
// Energy-like form w (N.tau - target) (N.test) added before inlet reduction.
// Targets and penalty diffusivity use the same lagged fields as momentum.
struct TauFacePlan {
 int n,ne,nfaces;
 Buf<int> owner,index;
 Buf<float> factor;
 TauFacePlan(int np,int nt,int nf,const int*o,const int*i,const float*a):
 n(np),ne(nt),nfaces(nf),owner(nf,o),index(nf,i),factor(nf,a){}
};
static std::unique_ptr<TauFacePlan> tau_faces;
extern "C" LITE_EXPORT int rans_tau_centroid_setup(int np,int ne,int nf,const int*o,const int*i,
                                      const float*a,char*err,int cap) {
 try {
  if(tau_faces||np<1||ne<1||nf<1||!o||!i||!a)throw std::runtime_error("Invalid centroid tau plan");
  for(int f=0;f<nf;++f)if(o[f]<0||o[f]>=ne||i[f]<0||!std::isfinite(a[f])||a[f]<=0)
   throw std::runtime_error("Bad centroid tau indices or scale");
  tau_faces=std::make_unique<TauFacePlan>(np,ne,nf,o,i,a);return 0;
 }catch(const std::exception&e){snprintf(err,cap,"%s",e.what());return 1;}
}
RK void tau_centroid_kernel(int nf,ScalarRequest s,const int*owner,const int*index,
 const float*factor,int nw,const WallState*states,const float*nut,const int*wo) {
 RLOOP(nf) {
  int e=owner[i],f=index[i];
  if(f>=nw||f<wo[e]||f>=wo[e+1]){fail(s.r.err);continue;}
  Cell c=s.r.cells[e];
  const float om=states[f].omega;
  if(!::lite_math::finite_value(om)||om<0){fail(s.r.err);continue;}
  float nt=0;
  for(int a=0;a<4;a++)nt+=.25f*nut[c.node[a]];
  const float weight=factor[i]*(s.r.p.nu+.5f*nt);
  const float source=.25f*weight/fmaxf(om,1.e-8f);
  if(!(weight>0)||!::lite_math::finite_value(weight)||!::lite_math::finite_value(source)){fail(s.r.err);continue;}
  for(int a=0;a<4;a++){
   const int row=c.node[a];add(s.rhs+row,source);
   for(int b=0;b<4;b++){
    const int p=lookup(s.M,row,c.node[b]);
    if(p<0){fail(s.r.err);continue;}
    add(s.M.val+p,weight*.0625f);
   }
  }
 }
}
inline void add_tau_centroid(ScalarRequest s){
 if(!tau_faces||s.mode!=1)return;
 auto &a=*tau_faces;
 if(!flow_session||flow_session->ne!=a.ne||flow_session->n!=a.n||
    !flow_session->W.p||!flow_session->N.p||!flow_session->wo.p)
    throw std::runtime_error("Missing lagged flow fields for centroid tau");
 auto&v=*flow_session;
 RR(tau_centroid_kernel,a.nfaces,s,a.owner.p,a.index.p,a.factor.p,v.W.n,v.W.p,v.N.p,v.wo.p);
}
