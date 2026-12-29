#ifndef LITE_EXPORT
#ifdef _WIN32
#define LITE_EXPORT __declspec(dllexport)
#else
#define LITE_EXPORT
#endif
#endif
#pragma once
#ifdef __CUDACC__
namespace tet {
// Upload once per fresh solver process. The DCC switch is Params::bf == 2.
// The static pass contains molecular stress and B, with the transformed P1 basis.
// Dynamic moments supply eddy stress, convection, SUPG, PSPG and grad-div.
static int dcc_npairs=0,dcc_nnodes=0,dcc_ne=0;
template<class T> inline const T* dcc_copy(const T* src,size_t count){
 if(!count)return nullptr;
 T* ptr=nullptr;::ck(cudaMalloc((void**)&ptr,count*sizeof(T)));
 ::ck(cudaMemcpy(ptr,src,count*sizeof(T),cudaMemcpyHostToDevice));return ptr;
}
extern "C" LITE_EXPORT int rans_dcc_install(int ne,int nw,int npair,int nn,const int*slot,const float*L,const int*pairs,const int*nodes,const float*P,float eta,char*msg,int cap){
 try{
   if(dcc_ne||ne<1||nw<1||npair<1||nn<0||!(eta>0))throw std::runtime_error("Invalid or duplicate DCC plan");
   DccPlan plan{dcc_copy(slot,ne),dcc_copy(L,36ull*nw),dcc_copy(pairs,2ull*npair),dcc_copy(nodes,nn),dcc_copy(P,9ull*nn),eta};
   ::ck(cudaMemcpyToSymbol(dcc,&plan,sizeof(plan)));dcc_npairs=npair;dcc_nnodes=nn;dcc_ne=ne;
   printf("PERF13_DCC active | wall cells %d | interior pairs %d | gauge nodes %d | penalty %g\n",nw,npair,nn,eta);fflush(stdout);
   return 0;
 }catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}
}
__global__ void dcc_volume(Request r,const int*ids){
 const int t=threadIdx.x,e=ids[blockIdx.x];
 __shared__ Work w;__shared__ MomentQuad q[4];__shared__ MomentData m;
 __shared__ float z[304],L[36],rhs[12];__shared__ int bad;
 if(t==0)bad=!load(r,e,w);__syncthreads();if(bad){if(!t)fail(r.err);return;}
 if(t<36)L[t]=dcc.L[36*dcc.slot[e]+t];
 if(t<16)make_slot(r,w,t);
 if(t<4&&!moment_q(r,w,t,q[t]))atomicExch(&bad,1);
 __syncthreads();if(bad){if(!t)fail(r.err);return;}
 if(t<16)moment_pair(w,q,m,t);__syncthreads();
 for(int k=t;k<304;k+=blockDim.x)z[k]=moment_entry(r,w,m,k);
 if(t<12)rhs[t]=0;
 __syncthreads();
 // Treat the face traction using mapped traces and the mapped centroid sample.
 for(int f=0;f<w.nf;f++){
   auto F=w.f[f];auto s=r.states[r.wall_offsets[e]+f];
   if(!F.free_slip&&t<9){
     int i=4*(t/3)+F.local[t%3];float b=-F.area*s.beta*s.ut[t/3]/3;
     for(int j=0;j<9;j++){int h=4*(j/3)+F.local[j%3];float v=wall_matrix(F,s,t,j);z[12*i+h]+=v;b+=v*w.u[h];}
     rhs[i]+=b;
   }
   __syncthreads();
 }
 if(t<12){int i=t%4;float v=0;for(int a=0;a<3;a++)v+=L[9*i+3*a+t/4]*rhs[4*a+i];if(v!=0)add(r.rhs+w.id[t],v);}
 for(int k=t;k<304;k+=blockDim.x){
    float v=0;
    if(k<144){
      int i=k/12,j=k%12;
      for(int a=0;a<3;a++)for(int b=0;b<3;b++)v+=L[9*(i%4)+3*a+i/4]*z[12*(4*a+i%4)+4*b+j%4]*L[9*(j%4)+3*b+j/4];
    }else if(k<192)continue;
    else if(k<240){
      int j=(k-192)%12;for(int b=0;b<3;b++)v+=z[k-j+4*b+j%4]*L[9*(j%4)+3*b+j/4];
    }else if(k<288){
      int i=(k-240)/4;for(int a=0;a<3;a++)v+=L[9*(i%4)+3*a+i/4]*z[240+4*(4*a+i%4)+k%4];
    }else v=z[k];
    if(v!=0)store(r,w,k,v);
 }
}
__device__ inline void dcc_scatter(Request r,int i,int j,int a,int b,float v){
 if(v==0)return;
 scatter(r.A,i+r.np*a,j+r.np*b,v,r.err);
}
// The jump lives on three shared vertices, so each coupling uses an existing CSR edge.
__global__ void dcc_interface(Request r,int npairs){
 int id=blockIdx.x,t=threadIdx.x;if(id>=npairs)return;
 const int lf=dcc.pairs[2*id],rf=dcc.pairs[2*id+1],el=lf/4,er=rf/4;
 const Cell c0=r.cells[el],c1=r.cells[er];
 __shared__ float P[2][4][3][3],J[3][3][3],M[3][3],up[2][3][3],nu[3],vn[3],scale,total;
 __shared__ int h[2][3],nodes[3];__shared__ Face F;__shared__ Geo local_geo[2];
 if(t<3){
   int i=t+(t>=lf%4),j=0;while(j<4&&c1.node[j]!=c0.node[i])++j;
   h[0][t]=i;h[1][t]=j;nodes[t]=c0.node[i];nu[t]=r.p.nu+r.nut[c0.node[i]];
 }
 if(t<2){
   if(r.geo_cache)local_geo[t]=r.geo_cache[t?er:el];
   else{
      V vertices[4];for(int j=0;j<4;j++)vertices[j]=r.points[t?c1.node[j]:c0.node[j]];
      if(!geometry(vertices,local_geo[t]))fail(r.err);
   }
 }
 __syncthreads();
 if(t==0){
   V x[4];for(int i=0;i<4;i++)x[i]=r.points[c0.node[i]];
   face_geometry(x,lf%4,F);scale=dcc.eta*F.area/(3*fminf(local_geo[0].vol,local_geo[1].vol));
 }
 if(t<72)P[t/36][t/9%4][t/3%3][t%3]=map_at(t<36?el:er,t/9%4,t/3%3,t%3);
 __syncthreads();
 if(t<27){int j=t/9,a=t/3%3,b=t%3;J[j][a][b]=P[0][h[0][j]][a][b]-P[1][h[1][j]][a][b];}
 if(t<3){float v=0;for(int a=0;a<3;a++)for(int b=0;b<3;b++)v+=F.n[a]*P[0][h[0][t]][a][b]*r.u[b*r.np+nodes[t]];vn[t]=v;}
 if(!t)total=nu[0]+nu[1]+nu[2];
 __syncthreads();
 if(t<9){
   int i=t/3,j=t%3;float pen=0,left=0,right=0;
   for(int q=0;q<6;q++){
     float v=q<3?.445948490915965f:.091576213509771f;
     float w=F.area*(q<3?.223381589678011f:.109951743655322f);
     float N[3]={v,v,v};N[q%3]=1-2*v;float an=0,mu=0;
     for(int k=0;k<3;k++){an+=N[k]*vn[k];mu+=N[k]*nu[k];}
     float mass=w*N[i]*N[j];pen+=mass*scale*mu;
     if(an>0)right-=mass*an;else left-=mass*an;
   }
   M[i][j]=pen;up[0][i][j]=left;up[1][i][j]=right;
 }
 __syncthreads();
 // -[v].{sigma(u)n} and the adjoint term. Integrate linear viscosity exactly.
 for(int k=t;k<216;k+=blockDim.x){
   int side=k/108,j=k/27%4,i=k/9%3,a=k/3%3,b=k%3;
   V g=local_geo[side].g[j],v{};for(int d=0;d<3;d++)v[d]=P[side][j][d][b];
   float gn=dot(g,F.n),un=dot(v,F.n),div=dot(g,v),val=0;
   for(int d=0;d<3;d++)val+=J[i][d][a]*(gn*v[d]+un*g[d]-(2.f/3)*div*F.n[d]);
   val*=-F.area*(total+nu[i])/24.f;
   int p=nodes[i],q=side?c1.node[j]:c0.node[j];
   dcc_scatter(r,p,q,a,b,val);dcc_scatter(r,q,p,b,a,val);
 }
 if(t<81){
   int i=t/27,j=t/9%3,a=t/3%3,b=t%3;float val=0;
   for(int d=0;d<3;d++)val+=(M[i][j]*J[i][d][a]+up[0][i][j]*P[0][h[0][i]][d][a]+up[1][i][j]*P[1][h[1][i]][d][a])*J[j][d][b];
   dcc_scatter(r,nodes[i],nodes[j],a,b,val);
 }
}
__global__ void dcc_gauge(Request r,int nn){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=nn)return;
 int i=dcc.nodes[k];float scale=0;
 for(int a=0;a<3;a++)for(int b=0;b<3;b++){int p=lookup(r.A,i+a*r.np,i+b*r.np);if(p<0){fail(r.err);return;}float z=r.A.val[p];scale+=z*z;}
 scale=fmaxf(1.e-10f,sqrtf(scale));
 for(int a=0;a<3;a++)for(int b=0;b<3;b++)dcc_scatter(r,i,i,a,b,scale*dcc.gauge[9*k+3*a+b]);
}
inline void dcc_launch(Request r,const int*ids,int count){
 if(!r.wall_offsets||!r.states||r.ma8||r.cross_mode||dcc_ne!=r.ne||count<1)throw std::runtime_error("DCC requires the coupled PERF13 cached graph");
 wall_state_kernel<<<(count+127)/128,128>>>(r,ids,count);::ck(cudaGetLastError());
 dcc_volume<<<count,128>>>(r,ids);::ck(cudaGetLastError());
 dcc_interface<<<dcc_npairs,128>>>(r,dcc_npairs);::ck(cudaGetLastError());
 if(dcc_nnodes){dcc_gauge<<<(dcc_nnodes+127)/128,128>>>(r,dcc_nnodes);::ck(cudaGetLastError());}
}
}
#endif
