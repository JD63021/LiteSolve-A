# SPDX-License-Identifier: GPL-3.0-or-later
"""Scaled check of a vanishing SST k-production load; no solver changes."""
import numpy as np

# SST production limiter is P_k <= 0.9*k/tau. The norm of the lumped
# weak-form load of this cap provides a positive scale in the units of b_k.
FLOOR_FRACTION = 1e-6

def k_load_scale(X, E, k, tau, tau_floor=1e-8):
    X=np.asarray(X,dtype=np.float64); E=np.asarray(E); k=np.asarray(k,dtype=np.float64); tau=np.asarray(tau,dtype=np.float64)
    n=len(X)
    if E.ndim!=2 or E.shape[1]!=4 or k.shape!=(n,) or tau.shape!=(n,):raise ValueError('Bad frozen audit field shape')
    if not all(np.isfinite(v).all() for v in (X,k,tau)) or np.any(k<=0) or np.any(tau<=0):raise ValueError('Invalid SST frozen audit fields')
    lump=np.zeros(n,dtype=np.float64)
    for lo in range(0,len(E),32768):
        el=E[lo:lo+32768];xx=X[el];vol=abs(np.linalg.det(xx[:,1:]-xx[:,:1]))/6.
        if np.any(vol<=0) or not np.isfinite(vol).all():raise ValueError('Invalid frozen audit cell volumes')
        np.add.at(lump,el.ravel(),np.repeat(vol/4.,4))
    scale=float(np.linalg.norm(lump*(.9*np.maximum(k,1e-12)/np.maximum(tau,tau_floor))))
    if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid physical k-production load scale')
    return scale

def k_rhs_error(reference, actual, scale, tol):
    a=np.asarray(reference);b=np.asarray(actual)
    if a.shape!=b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):raise ValueError('Invalid k RHS audit vectors')
    if not np.isfinite(scale) or scale<=0 or not np.isfinite(tol) or tol<=0:raise ValueError('Invalid k audit tolerance or scale')
    na=float(np.linalg.norm(a));nb=float(np.linalg.norm(b));delta=float(np.linalg.norm(a-b))
    floor=FLOOR_FRACTION*scale
    denom=max(na,floor,1e-300)
    err=delta/denom
    info=dict(reference_norm=na,actual_norm=nb,absolute_difference=delta,physical_load_scale=scale,reference_floor=floor,absolute_limit=tol*denom,relative_error=err,tolerance=tol,near_zero=na<floor,passed=bool(np.isfinite(err) and err<=tol))
    return err,info

def shear_probe(X,u,k,tau):
    """Separate synthetic frozen velocity, never used as the actual solution."""
    X=np.asarray(X,dtype=np.float64);n=len(X)
    z=np.array(u,dtype=np.float64,copy=True).reshape(3,n)
    span=np.ptp(X,axis=0)
    valid=np.flatnonzero(span>1e-8*span.max())
    if len(valid)!=3:raise ValueError('Expected three-dimensional mesh for SST shear audit')
    d=int(valid[np.argmin(span[valid])]);a=(d+1)%3
    amp=max(.1*float(np.linalg.norm(z,axis=0).max()),.1*float(np.sqrt(k).max()),.2*span[d]/float(np.median(tau)),1e-8)
    z[a]+=amp*((X[:,d]-X[:,d].min())/span[d]-.5)
    if not np.isfinite(z).all():raise ValueError('Nonfinite synthetic shear audit field')
    return np.ascontiguousarray(z.ravel())

def pipe_rhs_check(ref, actual, scale, rtol):
    """Test cancellation of explicit and lagged implicit face traction in FP32."""
    a,b=np.asarray(ref,float),np.asarray(actual,float)
    if (a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all()
        or not np.isfinite(scale) or scale<=0 or not np.isfinite(rtol) or rtol<=0):
        raise RuntimeError('Bad flow audit input')
    na,nb,delta=map(float,(np.linalg.norm(a),np.linalg.norm(b),np.linalg.norm(a-b)))
    atol=float(np.finfo(np.float32).eps)*scale
    limit=max(rtol*na,atol)
    info=dict(reference_norm=na,computed_norm=nb,delta=delta,scale=scale,atol=atol,
              raw_relative=delta/max(na,1.e-30),limit=limit,used_absolute=bool(limit==atol))
    if delta>limit:raise RuntimeError('Pipe momentum RHS disagreement '+str(info))
    return rtol*delta/limit,info

def wall_load(native,states):
    # Physical scale of the two cancelling wall RHS terms, computed from
    # face areas and the uncancelled centroid beta*|u_t|, per local P1 test.
    w=np.asarray(states,dtype=float)[native.pipe_order]
    return float(np.linalg.norm(native.pipe_area*w[:,3]*w[:,5])/np.sqrt(3.))
