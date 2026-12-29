// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside namespace smp, after the original Perf4SimpleSpace declaration.
// No host field copies, no reassembly, no AMG refresh inside pre().
K void resident_scaled_copy(int n,double* dst,const double* src,double a){LOOP(n)dst[i]=a*src[i];}
struct ResidentKrylovSpace {
 int N; Buf<double> x,b,rbuf,wbuf,rhs;std::vector<std::unique_ptr<Buf<double>>> V,Z;
 explicit ResidentKrylovSpace(int n):N(n),x(n),b(n),rbuf(n),wbuf(n),rhs(n){}
 void reserve(int m){while((int)V.size()<m+1)V.emplace_back(new Buf<double>(N));while((int)Z.size()<m)Z.emplace_back(new Buf<double>(N));}
};
static std::unique_ptr<ResidentKrylovSpace> resident_krylov_space;
static double resident_fg_stats[6]={}; // it, true relative, initial, pressure iterations, pressure misses, allocated bytes
#ifdef SMP_PMIS
struct ResidentOps {
 Perf4SimpleSpace& s;ResidentKrylovSpace& k;const int* off;int colors;Params par;double ms,ps;int pressure_its=0,pressure_misses=0;double max_pressure_rel=0;
 int N()const{return k.N;}
 void reserve(int m){k.reserve(m);}double* r(){return k.rbuf.p;}double* w(){return k.wbuf.p;}double* v(int i){return k.V[i]->p;}double* z(int i){return k.Z[i]->p;}
 void copy(double*a,const double*b){RUN(assign<double>,N(),a,b);}void scaled(double*a,const double*b,double t){RUN(resident_scaled_copy,N(),a,b,t);}void axpy(double*a,const double*b,double t){RUN(smp::axpy<double>,N(),a,b,t);}
 double dot(const double*a,const double*b){return inner(N(),a,b,s.sum);}double norm(const double*a){return smp::norm(N(),a,s.sum);}
 void apply(const double*x,double*y){ // left-scaled physical NSE operator
  RUN(mv<double>,s.nv,s.A.view(),x,y,1./ms,0.);RUN(mv<double>,s.nv,s.G.view(),x+s.nv,y,1./ms,1.);
  RUN(mv<double>,s.np,s.D.view(),x,y+s.nv,1./ps,0.);RUN(mv<double>,s.np,s.C.view(),x+s.nv,y+s.nv,-1./ps,1.);
 }
 void pre(const double* rr,double* zz){
  // Undo row scaling for the physical SIMPLE correction equation.
  RUN(resident_scaled_copy,s.nv,k.rhs.p,rr,ms);RUN(resident_scaled_copy,s.np,k.rhs.p+s.nv,rr+s.nv,ps);
  RUN(zero<double>,N(),zz);
  for(int l=0;l<par.sweeps;++l)for(int c=0;c<colors;++c)RUN(gs,off[c+1]-off[c],s.A.view(),s.id.p+off[c],s.n,s.iv.p,s.di.p,k.rhs.p,zz,par.damp,-1);
  // Positive Schur: S dp = D du* - rp. The original Bt correction has the same sign.
  RUN(mv<double>,s.np,s.D.view(),zz,s.r.p,1.,0.);RUN(smp::axpy<double>,s.np,s.r.p,k.rhs.p+s.nv,-1.);
  const double bn=smp::norm(s.np,s.r.p,s.sum);if(!std::isfinite(bn))throw std::runtime_error("Nonfinite SIMPLE preconditioner RHS");
  double rel=bn?1.:0.,rho0=0.;int it=0;RUN(zero<double>,s.np,s.q.p);
  while(it<par.cap&&rel>par.ptol){
   pmis_session->apply(s.r.p,s.z.p,bn);
   double rho=inner(s.np,s.r.p,s.z.p,s.sum);if(!(rho>0&&std::isfinite(rho)))throw std::runtime_error("Resident FG pressure PCG nonpositive rho");
   RUN(update_p,s.np,s.q.p,s.z.p,s.r.p,it?rho/rho0:0.);RUN(mv<double>,s.np,s.S.view(),s.q.p,s.ap.p,1.,0.);
   double den=inner(s.np,s.q.p,s.ap.p,s.sum);if(!(den>0&&std::isfinite(den)))throw std::runtime_error("Resident FG pressure PCG nonpositive curvature");
   RUN(smp::axpy<double>,s.np,zz+s.nv,s.q.p,rho/den);RUN(smp::axpy<double>,s.np,s.r.p,s.ap.p,-rho/den);rho0=rho;++it;rel=smp::norm(s.np,s.r.p,s.sum)/bn;
  }
  // Actual Schur residual, before updating velocity.
  RUN(mv<double>,s.np,s.D.view(),zz,s.r.p,1.,0.);RUN(smp::axpy<double>,s.np,s.r.p,k.rhs.p+s.nv,-1.);RUN(mv<double>,s.np,s.S.view(),zz+s.nv,s.r.p,-1.,1.);
  rel=bn?smp::norm(s.np,s.r.p,s.sum)/bn:0.;if(!std::isfinite(rel))throw std::runtime_error("Nonfinite inner PCG residual");
  pressure_its+=it;pressure_misses+=int(rel>par.ptol);max_pressure_rel=std::max(max_pressure_rel,rel);
  RUN(mv<double>,s.nv,s.Bt.view(),zz+s.nv,s.t.p,1.,0.);RUN(corr,s.n,zz,s.t.p,s.iv.p+9*s.n,1.);
 }
};
inline void resident_solve_fg(Perf4SimpleSpace& s,const int*off,int colors,Params par,Result*out,int*done){
 if(!pmis_session)throw std::runtime_error("Missing resident pressure AMG");
 const char* er=std::getenv("NODALS_RESIDENT_FG_RESTART"),*ec=std::getenv("NODALS_RESIDENT_FG_CAP"),*et=std::getenv("NODALS_RESIDENT_FG_TOL");
 int restart=er?std::stoi(er):24,cap=ec?std::stoi(ec):240;double tol=et?std::stod(et):1e-3;
 if(restart<2||restart>64||cap<1||cap>10000||!(tol>0&&tol<1))throw std::runtime_error("Invalid resident FG controls");
 if(!resident_krylov_space||resident_krylov_space->N!=s.nv+s.np)resident_krylov_space=std::make_unique<ResidentKrylovSpace>(s.nv+s.np);
 auto &k=*resident_krylov_space;
 RUN(assign<double>,s.nv,s.rr.p,s.F.p);RUN(mv<double>,s.nv,s.A.view(),s.U.p,s.rr.p,-1.,1.);RUN(mv<double>,s.nv,s.G.view(),s.P.p,s.rr.p,-1.,1.);
 RUN(assign<double>,s.np,s.r.p,s.H.p);RUN(mv<double>,s.np,s.D.view(),s.U.p,s.r.p,-1.,1.);RUN(mv<double>,s.np,s.C.view(),s.P.p,s.r.p,1.,1.);
 double m0=smp::norm(s.nv,s.rr.p,s.sum),p0=smp::norm(s.np,s.r.p,s.sum);
 double ms=std::max({m0,par.mscale*1e-4,1e-30}),ps=std::max({p0,par.cscale*1e-4,1e-30});
 ResidentOps o{s,k,off,colors,par,ms,ps};
 RUN(assign<double>,s.nv,k.x.p,s.U.p);RUN(assign<double>,s.np,k.x.p+s.nv,s.P.p);
 RUN(resident_scaled_copy,s.nv,k.b.p,s.F.p,1./ms);RUN(resident_scaled_copy,s.np,k.b.p+s.nv,s.H.p,1./ps);
 auto z=resident_krylov::solve(o,k.x.p,k.b.p,restart,cap,tol);
 resident_fg_stats[0]=z.iterations;resident_fg_stats[1]=z.relative;resident_fg_stats[2]=z.initial;resident_fg_stats[3]=o.pressure_its;resident_fg_stats[4]=o.pressure_misses;resident_fg_stats[5]=8.*k.N*(5+k.V.size()+k.Z.size());
 if(!z.converged)throw std::runtime_error("Resident FGMRES cap reached: "+std::to_string(z.iterations)+" true scaled relative="+std::to_string(z.relative));
 RUN(assign<double>,s.nv,s.U.p,k.x.p);RUN(assign<double>,s.np,s.P.p,k.x.p+s.nv);
 RUN(assign<double>,s.nv,s.rr.p,s.F.p);RUN(mv<double>,s.nv,s.A.view(),s.U.p,s.rr.p,-1.,1.);RUN(mv<double>,s.nv,s.G.view(),s.P.p,s.rr.p,-1.,1.);
 RUN(mv<double>,s.np,s.D.view(),s.U.p,s.r.p,1.,0.);RUN(mv<double>,s.np,s.C.view(),s.P.p,s.r.p,-1.,1.);RUN(smp::axpy<double>,s.np,s.r.p,s.H.p,-1.);
 double rm=smp::norm(s.nv,s.rr.p,s.sum),rc=smp::norm(s.np,s.r.p,s.sum);
 if(!std::isfinite(rm+rc))throw std::runtime_error("Resident FG true NSE residual nonfinite");
 out[0]={rm/par.mscale,rc/par.cscale,rm/std::max(m0,1e-30),o.max_pressure_rel,o.pressure_its,int(o.pressure_misses>0)};*done=1;
}
#endif
