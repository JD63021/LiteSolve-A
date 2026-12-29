# SPDX-License-Identifier: GPL-3.0-or-later
"""Step calculations use the archived H,U scales. All exposed fields are SI."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Units:
    length: float
    speed: float

    def __post_init__(self):
        if not (0 < self.length < np.inf and 0 < self.speed < np.inf):
            raise ValueError("Invalid PERF13 reference scales")

    @property
    def time(self):
        return self.length/self.speed

    @property
    def viscosity(self):
        return self.length*self.speed

    def output(self, u, p, k, tau, nut):
        return tuple(a*np.float32(s) for a,s in zip((u,p,k,tau,nut),
            (self.speed,self.speed**2,self.speed**2,self.time,self.viscosity)))

    def wall(self, state, samples):
        w=state.copy()
        w[:,:6]*=self.speed  # tangential velocity, speed, friction velocity, beta
        w[:,7]/=self.time
        sd=samples.copy()
        sd[:,2:5]*=self.length
        return w,sd

    def restore_diagnostics(self,d):
        for name in ('inlet_flux','outlet_flux'):
            d[name]*=self.speed*self.length**2
        for name in ('inlet_pressure','outlet_pressure','dp','wall_model_shear_kinematic'):
            d[name]*=self.speed**2
        for name in ('max_face_mean','wall_peak_3point','a3_face_mean_max','a3_physical_beta_min'):
            d[name]*=self.speed
        for patch in d['a3_patches'].values():
            patch['area']*=self.length**2
            patch['max_beta']*=self.speed
            force=np.array(patch['native_shear_kinematic_integral'])*self.viscosity**2
            patch['native_shear_kinematic_integral']=force.tolist()
