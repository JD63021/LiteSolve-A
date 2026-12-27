// SPDX-License-Identifier: GPL-3.0-or-later
// Adapter to the original NodalS deterministic PMIS, ext+i and PtAP routines.
#include "g8_cf_hierarchy_host.hpp"
#include <climits>
#include <memory>
using namespace nodals_gpu;
struct Input {int n,m,nnz;const int *r,*c;const double*v;};
struct Output {int n,m,nnz;const int64_t*r;const int32_t*c;const double*v;};
struct Owned {int n,m;std::vector<int64_t> r;std::vector<int32_t> c;std::vector<double> v;};
static CSRHost convert(Input x){
 if(x.n<=0||x.n!=x.m||x.nnz<=0||!x.r||!x.c||!x.v||x.r[0]||x.r[x.n]!=x.nnz)throw std::runtime_error("invalid CSR");
 CSRHost a;a.n=x.n;a.row.assign(x.r,x.r+x.n+1);a.col.assign(x.c,x.c+x.nnz);a.val.assign(x.v,x.v+x.nnz);a.diag.resize(x.n);
 for(int i=0;i<x.n;++i){bool found=false;int old=-1;for(int k=x.r[i];k<x.r[i+1];++k){int j=x.c[k];if(j<=old||j>=x.n||!std::isfinite(x.v[k]))throw std::runtime_error("invalid sorted CSR row");old=j;if(j==i){a.diag[i]=x.v[k];found=true;}}if(!found||!(a.diag[i]>0))throw std::runtime_error("missing or nonpositive diagonal");}
 return a;
}
extern "C" void* nodals_pmis_transfer(Input x,double theta,int pmax,int exti,int absolute,int level,char*msg,int cap){try{
 auto a=convert(x);
 if(!(theta>0&&theta<=1)||pmax<1)throw std::runtime_error("invalid PMIS controls");
 // Positive mass off-diagonals need absolute strength. Only the strength/
 // interpolation graph is changed; Galerkin uses the original SPD operator.
 if(absolute)for(int i=0;i<a.n;++i)for(auto j=a.row[i];j<a.row[i+1];++j)if(a.col[j]!=i)a.val[j]=-std::abs(a.val[j]);
 auto s=g8_build_pmis_split_dispatch(a,theta,level);
 if(s.nC<=0||s.nC>=a.n)throw std::runtime_error("PMIS did not reduce grid; use absolute strength or inspect matrix connectivity");
 auto p=g8_build_transfer_dispatch(a,s,pmax,level,exti?"exti":"direct");
 return new Owned{p.nFine,p.nCoarse,std::move(p.row),std::move(p.col),std::move(p.val)};
 }catch(const std::exception&e){std::snprintf(msg,cap,"%s",e.what());return nullptr;}}
extern "C" void* nodals_pmis_ptap(Input x,Input t,int level,char*msg,int cap){try{
 auto a=convert(x);if(t.n!=x.n||t.m<=0||t.nnz<=0||!t.r||!t.c||!t.v)throw std::runtime_error("invalid transfer");
 SATransferHost p;p.nFine=t.n;p.nCoarse=t.m;p.row.assign(t.r,t.r+t.n+1);p.col.assign(t.c,t.c+t.nnz);p.val.assign(t.v,t.v+t.nnz);
 auto c=g8_pm1_ptap_dispatch(a,p,level);return new Owned{c.n,c.n,std::move(c.row),std::move(c.col),std::move(c.val)};
 }catch(const std::exception&e){std::snprintf(msg,cap,"%s",e.what());return nullptr;}}
extern "C" int nodals_pmis_view(void*h,Output*out){if(!h||!out)return 1;auto&a=*static_cast<Owned*>(h);if(a.v.size()>INT_MAX)return 2;*out={a.n,a.m,int(a.v.size()),a.r.data(),a.c.data(),a.v.data()};return 0;}
extern "C" void nodals_pmis_free(void*h){delete static_cast<Owned*>(h);}
