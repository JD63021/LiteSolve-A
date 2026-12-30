#pragma once
// Included inside tet. Index all tables by the original tetrahedron number.
struct DccPlan {const int* slot;const float* L;const int* pairs;const int* nodes;const float* gauge;float eta;};
#ifdef __CUDACC__
static __constant__ DccPlan dcc;
#endif
AD float map_at(int e,int j,int a,int b){
#ifdef __CUDA_ARCH__
 const int s=dcc.slot[e];
 if(s>=0)return dcc.L[36*s+9*j+3*a+b];
#endif
 return float(a==b);
}
AD void dcc_velocity(int e,float* u){
 for(int i=0;i<4;i++){
   float v[3]={};
   for(int a=0;a<3;a++)for(int b=0;b<3;b++)v[a]+=map_at(e,i,a,b)*u[4*b+i];
   for(int a=0;a<3;a++)u[4*a+i]=v[a];
 }
}
AD void dcc_basis(int e,const Geo&g,const float*N,Basis*b){
 for(int j=0;j<12;j++){int i=j%4;auto&v=b[j];v={};
   for(int a=0;a<3;a++){float l=map_at(e,i,a,j/4);v.v[a]=l*N[i];
     for(int d=0;d<3;d++)v.g[a][d]=l*g.g[i][d];
     v.div+=v.g[a][a];}
 }
}
