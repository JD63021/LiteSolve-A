// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
namespace resident_krylov {
struct Report { int iterations=0; double relative=0,initial=0; bool converged=false; };
// Ops owns reusable vector buffers; all length-N operations are backend operations.
// Host stores only the small Hessenberg matrix and Givens rotations.
template<class Ops> Report solve(Ops& o, double* x, const double* b, int restart, int cap, double tol) {
    if(restart<2 || cap<1 || !(tol>0 && tol<1)) throw std::invalid_argument("Invalid resident FGMRES controls");
    const int m=std::min(restart,cap);
    o.reserve(m); auto* r=o.r(); auto* w=o.w();
    auto residual=[&](){o.copy(r,b);o.apply(x,w);o.axpy(r,w,-1.);return o.norm(r);};
    Report ans; double beta=residual(); ans.initial=beta;
    if(!std::isfinite(beta)) throw std::runtime_error("Nonfinite initial FGMRES residual");
    if(beta==0){ans.converged=true;return ans;}
    ans.relative=1.;
    std::vector<double> H(size_t(m+1)*m),cs(m),sn(m),g(m+1),y(m);
    auto h=[&](int i,int j)->double&{return H[size_t(j)*(m+1)+i];};
    while(ans.iterations<cap && ans.relative>tol){
        std::fill(H.begin(),H.end(),0.);std::fill(g.begin(),g.end(),0.);g[0]=beta;
        o.scaled(o.v(0),r,1./beta);int used=0;
        for(int j=0;j<m && ans.iterations<cap;++j){
            o.pre(o.v(j),o.z(j));o.apply(o.z(j),w);
            const double before=o.norm(w);
            if(!std::isfinite(before)) throw std::runtime_error("Nonfinite preconditioned matvec");
            for(int i=0;i<=j;++i){h(i,j)=o.dot(w,o.v(i));o.axpy(w,o.v(i),-h(i,j));}
            double next=o.norm(w);
            // DGKS reorthogonalization when first orthogonalization loses norm.
            if(next<.717*before){for(int i=0;i<=j;++i){double v=o.dot(w,o.v(i));h(i,j)+=v;o.axpy(w,o.v(i),-v);}next=o.norm(w);}
            if(!std::isfinite(next))throw std::runtime_error("Nonfinite Arnoldi norm");
            h(j+1,j)=next;
            bool breakdown=next<=64*std::numeric_limits<double>::epsilon()*std::max(before,1e-300);
            if(!breakdown)o.scaled(o.v(j+1),w,1./next);
            for(int i=0;i<j;++i){double a=h(i,j),b0=h(i+1,j);h(i,j)=cs[i]*a+sn[i]*b0;h(i+1,j)=-sn[i]*a+cs[i]*b0;}
            double den=std::hypot(h(j,j),h(j+1,j));
            if(!(den>0 && std::isfinite(den))) throw std::runtime_error("Singular resident FGMRES Hessenberg");
            cs[j]=h(j,j)/den;sn[j]=h(j+1,j)/den;h(j,j)=den;h(j+1,j)=0.;
            g[j+1]=-sn[j]*g[j];g[j]*=cs[j];++ans.iterations;used=j+1;
            if(breakdown || std::abs(g[j+1])<=tol*ans.initial)break;
        }
        for(int i=used-1;i>=0;--i){double q=g[i];for(int j=i+1;j<used;++j)q-=h(i,j)*y[j];y[i]=q/h(i,i);if(!std::isfinite(y[i]))throw std::runtime_error("Nonfinite FGMRES update");}
        for(int j=0;j<used;++j)o.axpy(x,o.z(j),y[j]);
        beta=residual();ans.relative=beta/ans.initial;
        if(!std::isfinite(ans.relative))throw std::runtime_error("Nonfinite true FGMRES residual");
    }
    ans.converged=ans.relative<=tol;return ans;
}
}
