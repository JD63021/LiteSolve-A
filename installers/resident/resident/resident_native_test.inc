// SPDX-License-Identifier: GPL-3.0-or-later
extern "C" void simple_resident_fg_stats(double* dst){std::copy_n(smp::resident_fg_stats,6,dst);}
extern "C" int simple_resident_fg_selftest(char*msg,int cap){
#ifdef SMP_PMIS
 try{
  using namespace smp;
  // Two pressure DOFs and two free velocity nodes (component-major).
  // D differs from B and G; C is nonzero. A has a nonsymmetric off-diagonal.
  int ar[]={0,2,4,5,6,7,8},ac[]={0,1,0,1,2,3,4,5};double av[]={4.,-.4,.2,5.,3.,6.,7.,8.};
  int br[]={0,1,2},bc[]={0,1};double bv[]={-1.,-1.2},dv[]={-.85,-1.35};
  int gr[]={0,1,2,2,2,2,2},gc[]={0,1};double gv[]={-1.1,-1.15};
  int cr[]={0,1,2},cc[]={0,1};double cv[]={.25,.3},sv[]={.25+1./4.,.3+1.44/5.};
  Desc m[]={{6,6,8,ar,ac,av},{2,6,2,br,bc,bv},{2,6,2,br,bc,dv},{6,2,2,gr,gc,gv},{2,2,2,cr,cc,cv},{6,2,2,gr,gc,bv},{2,2,2,cr,cc,sv}};
  double exact[]={.8,-.3,.2,.7,-.6,.1,.35,-.25},f[6],h[2],u[6]={},p[2]={},di[]={4.,5.,3.,6.,7.,8.},iv[36]={};int ids[]={0,1},off[]={0,1,2};
  for(int i=0;i<6;++i){f[i]=0;for(int j=ar[i];j<ar[i+1];++j)f[i]+=av[j]*exact[ac[j]];for(int j=gr[i];j<gr[i+1];++j)f[i]+=gv[j]*exact[6+gc[j]];}
  for(int i=0;i<2;++i)h[i]=dv[i]*exact[bc[i]]-cv[i]*exact[6+i];
  for(int i=0;i<2;++i)for(int a=0;a<3;++a)iv[9*i+4*a]=iv[18+9*i+4*a]=1./di[2*a+i];
  Perf4SimpleSpace s(m,ids,di,iv,f,h,u,p);pmis_session=std::make_unique<PMISSession>();pmis_session->build(m[6],2,.25,8,64,.7,1);
  Params par{0,2,20,1,.8,1.,.1,1.,1.,1e-10};Result out{};int done=0;
  resident_solve_fg(s,off,2,par,&out,&done);s.U.get(u);s.P.get(p);
  double err=0;for(int i=0;i<6;++i)err=std::max(err,std::abs(u[i]-exact[i]));for(int i=0;i<2;++i)err=std::max(err,std::abs(p[i]-exact[6+i]));
  pmis_session.reset();resident_krylov_space.reset();
  if(done!=1||err>1e-8||out.rm>1e-8||out.rc>1e-8)throw std::runtime_error("Native resident self-test mismatch: "+std::to_string(err));
  return 0;
 }catch(const std::exception&e){smp::pmis_session.reset();smp::resident_krylov_space.reset();snprintf(msg,cap,"%s",e.what());return 1;}
#else
 snprintf(msg,cap,"CUDA PMIS library required");return 1;
#endif
}
