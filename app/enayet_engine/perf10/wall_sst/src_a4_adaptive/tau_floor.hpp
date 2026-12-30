// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside rn. Each resident solve owns a worker process and GPU context.
// A single upload at startup keeps the matrix and field ABI unchanged.
#pragma once
static double host_tau_floor=1.e-8;
#ifdef __CUDACC__
__device__ __constant__ double device_tau_floor;
#endif
RD double min_tau64(){
#ifdef __CUDA_ARCH__
    return device_tau_floor;
#else
    return host_tau_floor;
#endif
}
RD float min_tau32(){return static_cast<float>(min_tau64());}
extern "C" int rans_set_tau_floor(double floor_value){
    if(!(floor_value>0. && floor_value<1.e4 && static_cast<float>(floor_value)>0.f)) return -1;
#ifdef __CUDACC__
    const auto rc=cudaMemcpyToSymbol(device_tau_floor,&floor_value,sizeof(floor_value));
    if(rc!=cudaSuccess)return static_cast<int>(rc);
#endif
    host_tau_floor=floor_value;
    return 0;
}
