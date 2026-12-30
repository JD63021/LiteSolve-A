// Test the exact native state dispatch without full sparse/AMG libraries.
#include <cmath>
#include <iostream>
#include "src_a4_adaptive/tet_assembly.hpp"
using namespace tet;
int main(){
  V x[4]={{{0.f,0.f,0.f}},{{1.f,0.f,0.f}},{{0.f,1.f,0.f}},{{0.f,0.f,1.f}}};
  Work w{}; if(!geometry(x,w.g)||!face_geometry(x,3,w.f[0]))return 1;
  w.nf=1;w.opp[0]=3;for(int i=0;i<4;i++){w.u[i]=10.f;w.k[i]=.1f;}
  Request r{};r.p={1e-5f,1.f,1.f,1.f,1};int err=0;r.err=&err;
  auto a=wallstate(w.g,w.f,w.nf,0,w.u,w.k,r.p),b=a4_wall_state(r,w,0,0);
  if(a.fr!=b.fr||a.beta!=b.beta||a.omega!=b.omega||a.yp!=b.yp||a.beta<=0||err)return 2;
  w.f[0].free_slip=true;
  auto slip=a4_wall_state(r,w,0,0);
  if(slip.fr!=0||slip.yp!=0||slip.beta!=0||slip.omega!=0||err)return 5;
  w.f[0].free_slip=false;
  int idx[4]={-1,-1,-1,0};auto injected=a;injected.omega*=2;injected.fr*=1.25f;
  if(rans_a4_adaptive_set(4,idx,1,&injected))return 3;
  b=a4_wall_state(r,w,0,0);if(b.omega!=injected.omega||b.fr!=injected.fr||err)return 4;
  std::cout<<"WALL MODE PASS: centroid, free slip and state dispatch\n";
}
