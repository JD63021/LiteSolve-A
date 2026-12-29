"""Unified editable-case entry for the Vogel-Eaton centroid SST trial."""
import argparse,json,os,sys,subprocess,time,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def resolve(cfg):
    c=dict(cfg)
    if c.setdefault('tau_condition','strong') not in ('strong','centroid'):
        raise ValueError('tau_condition must be strong or centroid')
    if c['tau_condition']=='centroid':
        if not (0<float(c.setdefault('tau_gamma',4))<float('inf')):
            raise ValueError('tau_gamma must be positive and finite')
        if c.get('perf4_mode')!=4 or c.get('perf5_mode')!=2:
            raise ValueError('Centroid penalty requires the supplied resident scalar path')
    if c.setdefault('wall_normal','bf3') not in ('bf3','dcc'):raise ValueError('wall_normal must be bf3 or dcc')
    if c['wall_normal']=='dcc':
        if not 0<float(c.setdefault('dcc_penalty',4.0))<float('inf'):raise ValueError('dcc_penalty must be positive')
        # Keep wall grouping and scalar quadrature active. Native mode 2 selects the lift.
        c['bf3']=True
    c.setdefault('wall_sampling','centroid');c.setdefault('turbulence_model','ktau_sst')
    if c['turbulence_model']=='sst':c['turbulence_model']='ktau_sst'
    if c['wall_sampling'] not in ('centroid','adaptive'):raise ValueError('wall_sampling must be centroid or adaptive')
    if c['turbulence_model']!='ktau_sst':raise ValueError('This package runs k-tau SST only')
    # Use the archived A8 geometry and Duffy rules for this isolated build.
    for key,value in [('stabilization_metric','legacy'),('stabilization_model','bazilevs'),('wall_quadrature','duffy_27_36')]:
        if c.setdefault(key,value)!=value:raise ValueError('Imported wall-SST native variant requires '+key+'='+value+'; legacy choices remain available in the published centroid solver')
    if c.get('backend','gpu')!='gpu':raise ValueError('Integrated wall-SST production path has only been exercised on GPU')
    c.setdefault('backend','gpu');c.setdefault('bf3',True);c.setdefault('bf3_precision','full32');c.setdefault('scalar_reconstruction','direct')
    c.setdefault('scalar_preconditioner','jacobi')
    if not c['bf3'] or c['bf3_precision']!='full32' or c['scalar_reconstruction'] not in ('direct','baseline'):raise ValueError('Imported validated path requires BF3 and full32; scalar_reconstruction=direct or baseline')
    wp=c.setdefault('wall_profile','fused');se=c.setdefault('scalar_execution','mixed')
    if wp not in ('fused','split') or se not in ('mixed','split'):raise ValueError('Invalid execution mode')
    perf=wp=='split' or se=='split' or c.get('pressure_cache_p1') or c.get('pressure_cache_p2')
    if perf:
        if c['turbulence_model']!='ktau_sst' or c['wall_sampling']!='centroid':raise ValueError('Vogel-Eaton PERF13 requires centroid k-tau SST')
        if c['scalar_reconstruction']!='direct' or c.get('optimized_quadrature') is not True or int(c.get('fast_interior',0))<2 or c.get('compact_segregated',False) or c.get('momentum_mode')!='coupled' or c.get('g4b_backend','host')!='host' or c.get('g4c2') or c.get('g4c_schur') or c.get('g4d1') or not c.get('host_parallel',True):raise ValueError('PERF1 requires existing optimized full coupled host path; no silent fallback')
        if wp=='split' and c.get('persistent_flow',False) and not c.get('perf4_mode',0):raise ValueError('PERF1 split wall tested only with nonpersistent flow')
    cm=c.setdefault('perf3_cache_mode',0)
    if cm not in (0,1,2):raise ValueError('PERF3 cache mode must be 0/1/2')
    if cm:
        if not (wp=='split' and se=='split' and c.get('pressure_cache_p1') and c.get('pressure_cache_p2') and c.get('nut_projection')=='dedicated' and (not c.get('persistent_flow',False) or c.get('perf4_mode',0))):raise ValueError('PERF3 requires validated PERF1 D_all with dedicated nut')
    p4=c.setdefault('perf4_mode',0)
    if p4 not in (0,1,2,3,4):raise ValueError('PERF4 mode must be 0..4')
    if p4 and not (cm==2 and c.get('persistent_flow') and c.get('amg_backend')=='pmis' and c.get('host_lean',True) and c.get('direct_schur') and c.get('nodal_block_backend')=='native' and c.get('schur_approximation')=='block_A' and c.get('scalar_preconditioner','jacobi')==('none' if c.get('scalar_solver')=='fgs-fixed' else 'jacobi')):raise ValueError('PERF4 requires validated full coupled PERF3 with PMIS and Jacobi BiCGStab')
    if c.get('scalar_solver')=='fgs-fixed':
        if not (c.get('perf5_mode')==2 and c.get('perf6_schedule') and c.get('k_sweeps')==c.get('tau_sweeps')==2 and c.get('momentum_sweeps')==2 and c.get('pressure_rtol')==0.1):
            raise ValueError('Expected PERF7 resident 2/2/2 and pressure 0.1')
    p5=c.setdefault('perf5_mode',0)
    if p5 not in (0,1,2):raise ValueError('PERF5 mode must be 0,1,2')
    if p5 and not (p4==4 and c.get('backend')=='gpu' and c.get('wall_sampling')=='centroid' and c.get('turbulence_model')=='ktau_sst' and c.get('momentum_mode')=='coupled' and (c.get('resident_engine')=='perf13' or c.get('fixed_iterations')) and c.get('fixed_run_outputs') and not c.get('pipe50_diagnostics') and c.get('final_diagnostics') and c.get('simple_maxiter')==1 and c.get('outer_maxiter',0)>=4 and c.get('report_every',0)>0):raise ValueError('PERF13 requires centroid sampling, one SIMPLE cycle and at least 4 iterations')
    if c.get('restart_checkpoint'):raise ValueError('Fresh start only for this integration; old centroid solver restart remains unchanged')
    c.setdefault('wall_audit_every',100)
    if c['wall_sampling']!='centroid' or not c.get('persistent_flow') or not c.get('compact_walls'):
        raise ValueError('Centroid comparison needs persistent flow and compact walls')
    if not (c.get("perf11_fp32") and c.get("perf5_mode")==2 and c.get("perf10_pair_s") and c.get("perf6_schedule") and c.get('perf6_verify') and c.get('wall_profile')=='split' and c.get('scalar_execution')=='split' and c.get("scalar_solver") in ("fgs-fixed","bicgstab")):
        raise ValueError("Use the Vogel-Eaton PERF11 resident configuration")
    if not all(c.get(k,0)>0 for k in ("force_every","nonlinear_residual_every","diagnostics_every","wall_audit_every")):raise ValueError("Expected positive reporting and geometry intervals")
    return c

