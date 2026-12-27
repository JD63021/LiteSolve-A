// SPDX-License-Identifier: GPL-3.0-or-later
#include <cassert>
#include <iostream>
#include <numeric>
#include <vector>
#include "resident_fgmres_core.hpp"
struct Ops {
 int n=4, calls=0;std::vector<double> R=std::vector<double>(n),W=R;std::vector<std::vector<double>> V,Z;
 double a[4][4]={{4,-.3,0,-1.2},{.1,3,.2,-.4},{0,.1,2,-.8},{-1.1,-.5,-.7,-.3}};
 void reserve(int m){V.resize(m+1,std::vector<double>(n));Z.resize(m,std::vector<double>(n));}
 double*r(){return R.data();}double*w(){return W.data();}double*v(int i){return V[i].data();}double*z(int i){return Z[i].data();}
 void copy(double*a,const double*b){std::copy_n(b,n,a);}void scaled(double*a,const double*b,double c){for(int i=0;i<n;i++)a[i]=c*b[i];}void axpy(double*a,const double*b,double c){for(int i=0;i<n;i++)a[i]+=c*b[i];}
 double dot(const double*a,const double*b){return std::inner_product(a,a+n,b,0.);}double norm(const double*a){return std::sqrt(dot(a,a));}
 void apply(const double*x,double*y){for(int i=0;i<n;i++)y[i]=dot(a[i],x);}
 void pre(const double*b,double*x){++calls;for(int i=0;i<3;i++)x[i]=b[i]/a[i][i];double s=.3+1.2*1.1/4.+.4*.5/3.+.8*.7/2.;x[3]=(a[3][0]*x[0]+a[3][1]*x[1]+a[3][2]*x[2]-b[3])/s; x[3]*=(calls%2?.8:1.);for(int i=0;i<3;i++)x[i]-=a[i][3]/a[i][i]*x[3];}
};
int main(){Ops o;double exact[]={.4,-.6,.8,.2},b[4],x[4]={};o.apply(exact,b);auto a=resident_krylov::solve(o,x,b,2,120,1e-11);assert(a.converged&&a.iterations>2);for(int i=0;i<4;++i)assert(std::abs(x[i]-exact[i])<1e-9);assert(o.calls==a.iterations);std::cout<<"PASS restarted flexible SIMPLE saddle-point: "<<a.iterations<<" FG, true residual "<<a.relative<<"\n";
 double zero[4]={};auto z=resident_krylov::solve(o,zero,zero,3,10,1e-8);assert(z.converged&&z.iterations==0);std::cout<<"PASS zero residual\n";
 auto e=resident_krylov::solve(o,exact,b,3,10,1e-8);assert(e.converged&&e.iterations==0);std::cout<<"PASS exact initial state\n";
 std::fill_n(x,4,0.);auto f=resident_krylov::solve(o,x,b,3,1,1e-14);assert(!f.converged&&f.iterations==1);std::cout<<"PASS iteration cap not reported as converged\n";
 try{resident_krylov::solve(o,x,b,1,10,1e-3);assert(false);}catch(const std::invalid_argument&){std::cout<<"PASS invalid controls\n";}
}
