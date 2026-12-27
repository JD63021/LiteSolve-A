// Compile this as a separate host executable to exercise the production kernel body.
#include "src_a4_adaptive/rans_native.cpp"
#include <cassert>
int main(){
 using namespace tet;
 int rows[]={0,4,8,12,16},cols[16],failflag=0;
 for(int i=0;i<16;i++)cols[i]=i%4;
 Cell tet0={{2,1,0,3},7};int offsets[]={0,3};
 float H[16]={},F[4]={},nut[]={1,2,3,4};
 // Physical faces 0 and 2 share an owner. A third face is free slip.
 int owner[]={0,0},idx[]={0,2};float scale[]={2,3};
 WallState states[3]={};states[0].omega=4;states[1].omega=0;states[2].omega=2;
 rn::ScalarRequest s{};
 s.r.cells=&tet0;s.r.err=&failflag;s.r.p.nu=.75f;
 s.r.np=4;s.r.ne=1;s.M=CSR{4,4,rows,cols,H};s.rhs=F;s.mode=1;
 rn::tau_centroid_kernel(2,s,owner,idx,scale,3,states,nut,offsets);
 assert(!failflag);
 // 0.75 + 0.5*mean(nut) = 2. Penalty weights 4 and 6.
 for(int a=0;a<4;++a){
  assert(F[a]==1.f);
  float res=-F[a];
  for(int b=0;b<4;++b){
   assert(H[a*4+b]==10.f/16.f);
   res+=H[a*4+b]*.4f;
  }
  assert(fabsf(res)<1.e-6f);
 }
 puts("PASS centroid tau kernel | two targets, one skipped slip face, all 16 entries and 4 loads");
}
