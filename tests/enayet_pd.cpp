// SPDX-License-Identifier: GPL-3.0-or-later
// Host execution of the same direct element code compiled for the GPU.
#include <array>
#include <cassert>
#include <cstdio>
#include <numeric>
#include "../app/enayet_engine/perf10/wall_sst/src_a4_adaptive/rans_native.cpp"
using namespace tet;
struct System {
    std::array<double,16> a{};
    std::array<double,4> b{};
};
int main() {
    {
        int mask[]={1,1,0},rp[]={0,1,1,1},map[]={-1,-1,0},bad=0;
        double ti[]={.025,.047,.02},ki[]={.004,.008,.03},T[]={0.,0.,.123},bc[3];
        rn::p5_wall_tau(3,nullptr,rp,nullptr,nullptr,nullptr,mask,ti,T,&bad);
        assert(!bad && T[0]==ti[0] && T[1]==ti[1] && T[2]==.123);
        rn::p5_scalar_bc(3,map,T,bc,0,ki);
        assert(bc[0]==ki[0] && bc[1]==ki[1] && bc[2]==0.);
        rn::p5_scalar_bc(3,map,T,bc,1,ki);
        assert(bc[0]==ti[0] && bc[1]==ti[1] && bc[2]==0.);
        puts("PASS nodal inlet k and tau including wall overlap");
    }
    V x[4]={{{0,0,0}},{{.12,0,0}},{{.02,.1,0}},{{.03,.02,.052}}};
    Cell cell={{0,1,2,3},8};
    double u[12]={.86,.88,.91,1.03,.06,.10,.07,.03,.003,-.001,.002,.002};
    double nut[4]={.0001,.0001,.0001,.0001},k[4]={.003,.003,.004,.006};
    double tau[4]={.03,.032,.028,.07},dist[27];
    for(int q=0;q<27;q++){double n[4],wt;rule(q,n,wt);dist[q]=.052*n[3];}
    int row[]={0,4,8,12,16},col[16],slots[16],err=0,offsets[]={0,1};
    for(int i=0;i<16;i++)col[i]=slots[i]=i%4;
    Request r{};r.np=4;r.ne=1;r.points=x;r.cells=&cell;r.u=u;r.nut=nut;r.k=k;
    r.p={2.3256e-5,1,1,1,1};r.err=&err;
    Work w;assert(load(r,0,w));
    auto assemble=[&](int mode,bool enabled,bool cache=false){
        assert(rn::set_integrated(enabled)==0);
        System out;
        rn::ScalarRequest s{};
        s.r=r;s.mode=mode;s.tau=tau;s.dist=dist;s.rhs=out.b.data();s.light=1;
        s.M={4,4,row,col,out.a.data()};
        if(cache){s.r.geo_cache=&w.g;s.r.face_cache=w.f;s.r.face_cache_offsets=offsets;s.r.slot_cache=slots;}
        if(cell.mask)rn::element_direct<1>(s,0);
        else rn::element_direct<0>(s,0);
        assert(!err);
        for(double v:out.a)assert(std::isfinite(v));
        for(double v:out.b)assert(std::isfinite(v));
        return out;
    };
    auto equal=[](const System&a,const System&b){return a.a==b.a && a.b==b.b;};
    const auto orig=assemble(0,false),pd=assemble(0,true);
    assert(orig.a!=pd.a && orig.b!=pd.b);
    assert(equal(pd,assemble(0,true,true)));
    assert(equal(orig,assemble(0,false)));
    assert(equal(assemble(1,false),assemble(1,true)));
    // Partition of unity. The sum of RHS entries gives volume times P.
    // Sum of all entries in the local dynamic matrix gives volume times sink.
    // Independently integrate slab weights numerically, using logarithmic y.
    const double H=.052,kc=.004,uk=std::sqrt(.3*kc),nu=r.p.nu;
    const double yv=11.635056668061782*nu/uk;
    const double ut=wallstate(w.g,w.f,1,0,u,k,r.p).fr;
    double prod=0,eps=0;
    const int M=100000;
    for(int j=0;j<M;j++){
        const double t=(j+.5)/M,y=yv*std::pow(H/yv,t);
        const double wt=3*std::pow(1-y/H,2)*std::log(H/yv)/(H*M);
        prod+=std::pow(ut,4)*wt/(.4*uk);
        eps+=std::pow(uk,3)*wt/.4;
        eps+=2*nu*kc/(yv*yv)*3*std::pow(1-yv*t/H,2)*yv/(H*M);
    }
    prod=std::min(prod,10*eps);
    double pa=std::accumulate(pd.b.begin(),pd.b.end(),0.)/w.g.vol;
    double da=std::accumulate(pd.a.begin(),pd.a.end(),0.)/w.g.vol;
    std::printf("P %.12g vs %.12g, sink %.12g vs %.12g\n",pa,prod,da,eps/kc);
    assert(std::abs(pa-prod)<1e-8*prod && std::abs(da-eps/kc)<1e-8*eps/kc);
    cell.mask=0;
    assert(equal(assemble(0,false),assemble(0,true)));
    std::puts("PASS integrated k assembly, cached parity, model reset, unchanged tau and bulk");
}
