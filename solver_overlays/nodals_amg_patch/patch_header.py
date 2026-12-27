#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Extend the audited legacy SIMPLE AMG without changing its predictor/PCG ABI."""
from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text()
if 'UNIFIED_AMG_MCGS_V1' in s:raise SystemExit('header already modified')
start=s.index('struct AMG{std::vector<Level*>lv;')
end=s.index('\n#include "pmis_session.inc"',start)
if s[start:end].count('void cycle(int j)')!=1 or 'void apply(const double*b,double*x,double scale)' not in s[start:end]:raise RuntimeError('unexpected inherited AMG source')
new=r'''// UNIFIED_AMG_MCGS_V1. Only the AMG smoother changes; SIMPLE, PCG and ABI stay intact.
K void unified_scalar_gs(int n,View<float>A,const int*ids,const float*di,const float*b,float*x){LOOP(n){int j=ids[i];float r=b[j];for(int k=A.r[j];k<A.r[j+1];++k)r-=A.v[k]*x[A.c[k]];x[j]+=di[j]*r;}}
struct UnifiedColorPlan{std::vector<int>off;std::unique_ptr<Buf<int>>ids;explicit UnifiedColorPlan(FDesc a){
 std::vector<std::vector<int>>adj(a.n);for(int i=0;i<a.n;++i)for(int k=a.r[i];k<a.r[i+1];++k){int j=a.c[k];if(i!=j){adj[i].push_back(j);adj[j].push_back(i);}}
 std::vector<int>color(a.n,-1),mark(a.n,-1);int nc=0;
 for(int i=0;i<a.n;++i){for(int j:adj[i])if(color[j]>=0)mark[color[j]]=i;int c=0;while(mark[c]==i)++c;color[i]=c;nc=std::max(nc,c+1);}
 off.assign(nc+1,0);for(int c:color)++off[c+1];for(int c=0;c<nc;++c)off[c+1]+=off[c];std::vector<int>v(a.n);auto at=off;for(int i=0;i<a.n;++i)v[at[color[i]]++]=i;
 for(int i=0;i<a.n;++i)for(int j:adj[i])if(color[i]==color[j])throw std::runtime_error("invalid AMG coloring");
 ids=std::make_unique<Buf<int>>(a.n,v.data());}};
struct AMG{
 std::vector<Level*>lv;std::vector<std::unique_ptr<UnifiedColorPlan>>colors;bool mcgs=false;int sweeps=2;
 AMG(const LevelDesc*d,int n){const char*sm=std::getenv("NODALS_UNIFIED_AMG_SMOOTHER");mcgs=sm&&std::string(sm)=="mcgs";const char*sw=std::getenv("NODALS_UNIFIED_AMG_SWEEPS");if(sw)sweeps=std::stoi(sw);if(sweeps<1||sweeps>8)throw std::runtime_error("invalid AMG sweep count");try{for(int i=0;i<n;i++){lv.push_back(new Level(d[i]));colors.emplace_back(mcgs&&i+1<n?new UnifiedColorPlan(d[i].A):nullptr);}}catch(...){for(auto p:lv)delete p;throw;}}
 ~AMG(){for(auto p:lv)delete p;}
 void relax(int j,bool reverse){auto&l=*lv[j];int n=l.A.n;for(int k=0;k<sweeps;++k){if(mcgs){auto&c=*colors[j];int nc=int(c.off.size())-1;for(int i=0;i<nc;++i){int z=reverse?nc-1-i:i;RUN(unified_scalar_gs,c.off[z+1]-c.off[z],l.A.view(),c.ids->p+c.off[z],l.d.p,l.b.p,l.x.p);}}else{RUN(assign<float>,n,l.r.p,l.b.p);RUN(mv<float>,n,l.A.view(),l.x.p,l.r.p,-1.f,1.f);RUN(smooth,n,l.x.p,l.r.p,l.d.p);}}}
 void cycle(int j){auto &l=*lv[j];int n=l.A.n;if(j+1==(int)lv.size()){RUN(coarse,n,l.L.p,l.b.p,l.x.p);return;}RUN(zero<float>,n,l.x.p);relax(j,false);RUN(assign<float>,n,l.r.p,l.b.p);RUN(mv<float>,n,l.A.view(),l.x.p,l.r.p,-1.f,1.f);auto&c=*lv[j+1];RUN(mv<float>,c.A.n,l.R.view(),l.r.p,c.b.p,1.f,0.f);cycle(j+1);RUN(mv<float>,n,l.P.view(),c.x.p,l.x.p,1.f,1.f);relax(j,true);}
 void apply(const double*b,double*x,double scale){auto&l=*lv[0];RUN(convert_down,l.A.n,l.b.p,b,1./scale);cycle(0);RUN(convert_up,l.A.n,x,l.x.p,scale);}
};'''
s=s[:start]+new+s[end:];s=s.replace('#include <cstdint>','#include <cstdint>\n#include <cstdlib>\n#include <string>',1)
p.write_text(s)
