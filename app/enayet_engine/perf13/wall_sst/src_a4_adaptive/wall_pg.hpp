// SPDX-License-Identifier: GPL-3.0-or-later
// Inside namespace tet. Pressure is kinematic, in the current solver units.
AD float pg_moment(float up){
 const double z=.4*double(up);
 if(z<=1.e-4) return .5f;
 const double C=0.11080315836233387; // exp(-2.2)
 double rem=expm1(z)-z-.5*z*z-z*z*z/6.;
 return float((.5*up*up+C/.4*(rem-z*z*z*z/24.))/(up*(up+C*rem)));
}
AD WallState pg_correct(Request r,const Work& w,int f,WallState s){
 const Face& F=w.f[f];
 if(!r.pg_mode || F.free_slip)return s;
 if(!r.pg_pressure){fail(r.err);return s;}
 // Tangential gradient of the triangle trace. The omitted opposite basis has
 // zero tangential derivative. Subtract a face pressure for gauge invariance.
 const float p0=r.pg_pressure[w.pn[F.local[0]]];
 V g{};
 for(int i=1;i<3;++i){
   int j=F.local[i];float dp=r.pg_pressure[w.pn[j]]-p0;
   for(int d=0;d<3;++d)g[d]+=dp*w.g.g[j][d];
 }
 float gn=dot(g,F.n);
 for(int d=0;d<3;++d)g[d]-=gn*F.n[d];
 if(r.pg_mode==1){
   float a=dot(g,s.ut)/fmaxf(1.e-28f,s.speed*s.speed);
   for(int d=0;d<3;++d)g[d]=a*s.ut[d];
 }
 if(dot(g,g)==0)return s;
 float L=F.y*pg_moment(s.speed/fmaxf(s.fr,1.e-20f));
 // Preserve 8-float layout. The first 3 slots carry shear/beta in PG
 // modes. speed is still the actual BF3 centroid tangential speed.
 V shear{};
 for(int d=0;d<3;++d){
   s.ut[d]-=(L/s.beta)*g[d];
   shear[d]=s.beta*s.ut[d];
 }
 s.fr=sqrtf(sqrtf(dot(shear,shear)));
 s.yp=F.y*s.fr/r.p.nu;
 float kc=0;
 for(int i=0;i<4;i++)kc+=w.k[i]*.25f;
 float lam=expf(-F.y*sqrtf(fmaxf(kc,1.e-12f))/r.p.nu/10);
 s.omega=lam*6*r.p.nu/(.075f*F.y*F.y)+(1-lam)*s.fr/(.3f*.4f*F.y);
 return s;
}
