// SPDX-License-Identifier: GPL-3.0-or-later
// Check the same geometry routine used by the PERF10 GPU cache.
#include <algorithm>
#include <cstdio>
#include "../app/enayet_engine/perf10/wall_sst/src_a4_adaptive/tet_element.hpp"
int main() {
    const tet::V x[4]={{{.1,.2,.3}},{{1.5,.2,.3}},{{.6,.9,.3}},{{-.4,.8,.312}}};
    int order[4]={0,1,2,3}, count=0;
    tet::Geo ref;
    if(!tet::geometry(x,ref)) return 1;
    double worst=0;
    auto check=[&](double a,double b){
        worst=std::max(worst,std::abs(a-b)/std::max(1.,std::abs(b)));
    };
    do {
        tet::V y[4];
        for(int i=0;i<4;i++) y[i]=x[order[i]];
        tet::Geo g;
        if(!tet::geometry(y,g)) continue; // The solver orients tetrahedra before assembly.
        count++;
        check(g.m2,ref.m2); check(g.g2,ref.g2);
        for(int i=0;i<3;i++)for(int j=0;j<3;j++)check(g.metric[i][j],ref.metric[i][j]);
    } while(std::next_permutation(order,order+4));
    std::printf("PERF10 positive orderings %d, max scaled difference %.4g\n",count,worst);
    return count==12 && worst<1.e-11 ? 0 : 1;
}
