# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared by the Qt GUI, named-mesh bridge and solver Python."""
import os
from .mpi_controls import validated_options
from pathlib import Path


def physical_cores():
    """Count distinct physical cores in this process's Linux CPU affinity."""
    if os.name == 'nt':
        import psutil
        try:
            logical=len(psutil.Process().cpu_affinity())
        except (AttributeError, OSError, psutil.Error):
            logical=os.cpu_count() or 1
        return max(1, min(256,logical,psutil.cpu_count(logical=False) or logical))
    try:
        allowed = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        allowed = range(os.cpu_count() or 1)
    try:
        topology = Path('/sys/devices/system/cpu')
        siblings = {(topology / f'cpu{cpu}/topology/thread_siblings_list').read_text().strip()
                    for cpu in allowed}
        return max(1, min(256, len(siblings)))
    except OSError:
        return max(1, min(256, len(allowed)))


def configure_mpi(c, options=None):
    # Keep the GUI physics, relaxation, run limits and output intervals. Do
    # not inherit GPU-only numerical switches from an installed case template.
    keep = ('mesh output boundaries density nu inlet_k inlet_tau initialization '
            'flow_model time_scheme flow_solver schur factorization pcd_cleanup '
            'wall_sampling wall_normal bf3 outer_maxiter outer_rtol global_rtol '
            'flow_relaxation relaxation fixed_iterations allow_linear_miss '
            'report_every checkpoint_every vtu_every pipe50_diagnostics cpu_threads')
    cfg = {k: c[k] for k in keep.split()}
    cfg.update(turbulence_model='ktau_sst', backend='mpi', resident_engine='mpi', resident_linear='simple',
               ranks=c['cpu_threads'], wall_threads=c['cpu_threads'],
               bf3_precision='full32', momentum_mode='coupled', fast_interior=2,
               optimized_quadrature=True, simple_maxiter=1, compact_segregated=False,
               schur_approximation='block_A', scalar_reconstruction='direct', wall_profile='split',
               stabilization_metric='invariant', stabilization_model='bazilevs',
               wall_quadrature='symmetric_degree6', graddiv=1., supg=1., pspg=1.,
               sweep_order='local', scalar_solver='fgs-fixed', momentum_damping=.9,
               pressure_relaxation=.7, amg_backend='distributed_sa', amg_refresh='cached',
               amg_smoother='l1jacobi', packed_indices='auto', pcg_reductions='standard',
               partition='weighted', measure_memory=True, archive_checkpoints=False)
    cfg.update(validated_options(options))
    return cfg
