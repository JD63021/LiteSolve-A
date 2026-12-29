# SPDX-License-Identifier: GPL-3.0-or-later
"""Common named inlet trace construction. Physical outlet loads remain unchanged."""
import numpy as np

SUDO_PROFILE = True
CHOI_PROFILE = True


def normal_values(X, faces, area, normals, nodes, bc, wall_nodes=()):
    speed=float(bc['speed_m_s'])
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError('speed_m_s must be positive')
    # Accumulate by patch, not across other named inlet surfaces.
    ix=np.searchsorted(nodes,faces)
    acc=np.zeros((len(nodes),3))
    np.add.at(acc,ix.ravel(),np.repeat(area[:,None]*normals,3,axis=0))
    mag=np.linalg.norm(acc,axis=1)
    if np.any(mag<=1e-14*np.max(mag)):
        raise ValueError('Ambiguous inward nodal normal; split the named patch')
    u=-speed*acc/mag[:,None]
    if bc.get('profile')=='sudo_radial_one_seventh':
        R=float(bc['radius_m'])
        if not R>0 or not np.isfinite(R) or not np.allclose(normals,[-1.,0.,0.],atol=1.e-7):
            raise ValueError('Sudo requires a circular inlet normal to the x axis')
        r=np.linalg.norm(X[nodes,1:],axis=1)
        shape=np.maximum(0.,1.-r/R)**(1./7.)
        shape[r>=R-2.e-10*R]=0.
        u*=shape[:,None]
    u[np.isin(nodes,wall_nodes)]=0.
    flux=-np.sum(area*np.einsum('ij,ij->i',u[ix].mean(axis=1),normals))
    if not np.isfinite(flux) or flux<=0:raise ValueError('No inward inlet flux after rim treatment')
    target=bc.get('flow_m3_s',speed*area.sum() if bc.get('normalize_flux',False) else None)
    if target is not None:
        target=float(target)
        if not np.isfinite(target) or target<=0:raise ValueError('flow_m3_s must be positive')
        u*=target/flux
    return u


def inlet_values(self,velocity,k,scalar,direct_omega=False):
    v=np.array(velocity,dtype=float,copy=True); kb=np.full(len(v),k,dtype=float); sb=np.full(len(v),scalar,dtype=float)
    if not self.general:return v,kb,sb
    seen=np.zeros(len(v),dtype=bool)
    for name in self.inlets:
        bc=self.cfg['boundaries'][name];f,a,n=self.groups[name];nodes=np.unique(f)
        if ('speed_m_s' in bc)==('velocity' in bc):raise ValueError('Specify exactly one of speed_m_s and velocity: '+name)
        if bc.get('profile')=='choi_developed_square':
            u=self.choi_trace[nodes]
            flux=-np.sum(a*np.einsum('ij,ij->i',self.choi_trace[f].mean(1),n))
            if not np.isfinite(u).all() or not np.isclose(flux,a.sum()*bc['speed_m_s'],rtol=1e-6,atol=1e-12):
                raise ValueError('Choi mesh inlet profile does not match the requested bulk speed')
        elif 'speed_m_s' in bc:
            u=normal_values(self.X,f,a,n,nodes,bc,getattr(self,'no_slip_nodes',()))
        else:
            vec=np.asarray(bc['velocity'],dtype=float)
            if vec.shape!=(3,) or not np.isfinite(vec).all():raise ValueError('Invalid Cartesian velocity: '+name)
            if 'flow_m3_s' in bc or bc.get('normalize_flux',False):raise ValueError('Flux normalization only supported with speed_m_s')
            u=np.broadcast_to(vec,(len(nodes),3)).copy()
            u[np.isin(nodes,getattr(self,'no_slip_nodes',()))]=0.
        ki,om=(1.,1.) if getattr(self,'laminar',False) else (float(bc['k']),float(bc['omega']))
        if not np.isfinite([ki,om]).all() or min(ki,om)<=0:raise ValueError('Invalid k/omega: '+name)
        si=om if direct_omega else 1./om
        both=seen[nodes];ids=nodes[both]
        if not (np.allclose(v[ids],u[both],rtol=0,atol=1e-12) and np.allclose(kb[ids],ki,rtol=0,atol=1e-12) and np.allclose(sb[ids],si,rtol=0,atol=1e-12)):
            raise ValueError('Conflicting inlet data on shared nodes: '+name)
        v[nodes]=u;kb[nodes]=ki;sb[nodes]=si;seen[nodes]=True
    return v,kb,sb


def install(Ports):
    old=Ports.__init__
    if getattr(Ports,'_unified_normal',False):return
    def init(self,cfg,mesh,X,E,faces,owner,tags):
        old(self,cfg,mesh,X,E,faces,owner,tags)
        if any(b.get('profile')=='choi_developed_square' for b in cfg.get('boundaries',{}).values()):
            self.choi_trace=np.asarray(mesh['inlet_velocity'],float)
            if self.choi_trace.shape!=X.shape:raise ValueError('Invalid Choi mesh inlet')
        no_slip=[faces[ids].ravel() for name,ids in self.walls.items() if cfg.get('boundaries',{}).get(name,{}).get('type')=='no_slip']
        self.no_slip_nodes=np.unique(np.concatenate(no_slip)) if no_slip else np.empty(0,dtype=int)
    Ports.__init__=init;Ports.inlet_values=inlet_values;Ports._unified_normal=True
