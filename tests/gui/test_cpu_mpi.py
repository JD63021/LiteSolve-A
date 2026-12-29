# SPDX-License-Identifier: GPL-3.0-or-later
"""GUI, mesh and file-contract tests. No MPI launch, CFD solve or compilation."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

APP = Path(__file__).resolve().parents[2]/"app"
sys.path.insert(0,str(APP))
from cpu_mpi import runner
from nodals_gui import unified_benchmark as bm, unified_choi as choi, unified_sudo as sudo
from nodals_gui import unified_step as ve, step_mesh, symmetric_mesh, unified_ahmed as ah
from nodals_gui.ahmed_mesh import KINDS
from nodals_gui.unified_core import save_raw, write, read
from nodals_gui import unified_bridge
from nodals_gui.live_benchmark import snapshot

sys.path.insert(0,str(APP/"cpu_mpi"/"mpi"))
import prepare
import run as launch


def mesh_case(root, kind, side='slip', controls=None, perf13=False, perf10_mode=None):
    """Use the same attached benchmark data as the GUI after named group import."""
    if kind in bm.STEP_IDS:
        X,E,faces,_=step_mesh.build(dict(step_mesh.PREVIEW,near=36,cap=200000))
        if kind==bm.SLIP_ID:
            X[:,2]*=step_mesh.SLIP_WIDTH/step_mesh.WIDTH
        types=step_mesh.KINDS.copy()
        if side=='slip':types.update(left='slip',right='slip')
        speed,nu=ve.SPEED,ve.NU
        spec=ve.spec(True,side,'fitted',kind)
    elif kind==bm.AHMED_ID:
        with np.load(ah.ARCHIVE,allow_pickle=False) as archive:
            X,E=archive['X'],archive['E']
            types=KINDS
            faces={k:archive[{'inlet':'inlet_patch_','outlet':'outlet_patch_'}.get(v,'patch_')+k]
                   for k,v in types.items()}
        speed,nu,spec=ah.SPEED,ah.NU,ah.spec(True)
    else:
        model={bm.CHOI_ID:choi,bm.SUDO_ID:sudo}.get(kind)
        source={bm.CHOI_ID:'choi180',bm.SUDO_ID:'sudo90'}.get(kind,'cylinder')
        d=model.D if model else .0889
        spec=model.spec() if model else bm.spec(d)
        speed,nu=(model.UB,model.NU) if model else (12.,1.46e-5)
        X,E,faces,_=symmetric_mesh.build(dict(source=source,diameter=d,length=spec['length_m'],
                    structured=True,growth=1.2,first=.06*d,sectors=16,axial=2,cap=500000))
        types={k:k if k in ('inlet','outlet') else 'wall' for k in faces}
    conditions={k:dict(type=t,speed=speed,k=.04,omega=20.,pressure=0.) for k,t in types.items()}
    settings=dict(physics='rans',scheme='steady',wall='bf3',mode='mpi_simple',backend='mpi',
                  threads=1,nu=nu,density=1.225)
    if perf13:
        settings.update(mode='perf13_simple',backend='gpu',bundled_rans=True)
    if perf10_mode is not None:
        settings.update(mode=perf10_mode,backend='gpu',bundled_rans=True)
    if controls is not None:settings['mpi_controls']=controls
    write(root/'prepare.json',dict(settings=settings,assignments={k:k for k in faces},
                                  conditions=conditions,benchmark_spec=spec))
    write(root/'geometry.json',dict(source='import'))
    save_raw(root/'raw.npz',X,E,faces)
    unified_bridge.prepare(root/'no-gpu-install',root)
    cfg=read(root/'model.case')
    with np.load(cfg['mesh'],allow_pickle=False) as prepared:
        mesh={k:prepared[k] for k in prepared.files}
    return cfg,mesh


class Controls(unittest.TestCase):
    def test_numerical_controls(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication,QMessageBox
        app=QApplication.instance() or QApplication([])
        from nodals_gui.mpi_settings_gui import NumericalDialog,NumericalPanel
        from cpu_mpi.mpi_controls import defaults,resolved_sweeps
        panel=NumericalPanel()
        dlg=NumericalDialog(panel.options())
        self.assertEqual(dlg.values(),defaults())
        for key,n in dict(momentum_sweeps=3,k_sweeps=4,tau_sweeps=5,amg_sweeps=2,
                          pressure_maxiter=90,amg_rebuild_every=35,amg_interp_max=3).items():
            dlg.fields[key].setValue(n)
        dlg.fields['pressure_rtol'].setText('0')
        with patch.object(QMessageBox,'warning') as warn:
            dlg.accept()
            warn.assert_called_once()
        dlg.fields['pressure_atol'].setText('1.5e-9')
        dlg.fields['amg_l1_omega'].setText('0.8')
        dlg.fields['pressure_mode'].setCurrentIndex(1)
        dlg.fields['pressure_profile'].setChecked(True)
        dlg.fields['amg_refresh_fine'].setChecked(False)
        dlg.levels[0].setValue(4)
        dlg.levels[2].setValue(1)
        dlg.add_level()
        dlg.levels[8].setValue(3)
        c=dlg.values()
        self.assertEqual((c['pressure_rtol'],c['pressure_atol'],c['pressure_mode']),(0.,1.5e-9,'schur'))
        self.assertEqual(resolved_sweeps(c,1),[0])
        self.assertEqual(resolved_sweeps(c,5),[4,2,1,2,0])
        self.assertEqual(resolved_sweeps(c,10)[-2:],[3,0])
        panel.set_options(c)
        self.assertIn('L8=3',panel.summary.text())
        dlg.load(defaults())
        self.assertEqual(dlg.values(),defaults())
        dlg.load(panel.options())
        self.assertEqual(dlg.values(),c)
        dlg.clear_levels()
        self.assertEqual(dlg.values()['amg_level_sweeps'],[])
        self.assertEqual(panel.options(),c)
        dlg.close()
        panel.close()

    def test_reject_invalid_controls(self):
        from cpu_mpi.mpi_controls import validated_options
        for changes in (dict(pressure_atol=-1.),dict(pressure_rtol=0.,pressure_atol=0.),
                        dict(pressure_rtol=1.1),dict(pressure_atol=float('nan')),
                        dict(pressure_atol=float('inf')),dict(amg_sweeps=0),dict(tau_sweeps=True),
                        dict(amg_l1_omega=0),dict(amg_interp_max=5),dict(pressure_mode='unsupported'),
                        dict(pressure_maxiter=1.5),dict(amg_level_sweeps='2,1'),
                        dict(amg_level_sweeps=[None,0]),dict(amg_level_sweeps=[False]),
                        dict(amg_level_sweeps=[1.5]),dict(amg_level_sweeps=[-1])):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                validated_options(changes)

    def test_all_six(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication
        app=QApplication.instance() or QApplication([])
        from nodals_gui.unified_benchmark_gui import BenchmarkWorkspace
        from nodals_gui.ahmed_gui import AhmedWorkspace
        from nodals_gui.step_gui import StepWorkspace
        from nodals_gui.poiseuille_gui import PipeWorkspace
        for kind in bm.BENCHMARKS:
            with self.subTest(kind=kind):
                w=(AhmedWorkspace() if kind==bm.AHMED_ID else StepWorkspace(benchmark_id=kind)
                   if kind in bm.STEP_IDS else BenchmarkWorkspace(benchmark_id=kind))
                original=w.get_settings()['mode']
                w.backend.setCurrentIndex(w.backend.findData('mpi'))
                self.assertEqual(w.get_settings()['mode'],'mpi_simple')
                self.assertFalse(w.solver_root.isEnabled())
                w.solver_root.setText('/missing-gpu-install')
                self.assertTrue(w.source_req()['source'])
                self.assertFalse(w.mpi_cores.isHidden())
                self.assertTrue(w.fields['gpu'].isHidden())
                count=min(4,w.mpi_cores.maximum())
                w.mpi_cores.setValue(count)
                self.assertEqual(int(w.get_settings()['threads']),count)
                self.assertEqual(w.get_settings()['wall'],'bf3')
                w.project=Path('/tmp/GUI Test')
                with patch.object(w,'save_edits',return_value=dict(resident_engine='mpi',
                        flow_model='rans',time_scheme='steady',ranks=count)),patch.object(w,'launch') as spy:
                    w.run()
                    args=spy.call_args.args[1]
                    self.assertEqual(args[2:],['-m','cpu_mpi.runner',str(w.project/'model.case'),
                                                '--cores',str(count)])
                w.backend.setCurrentIndex(w.backend.findData('gpu'))
                self.assertEqual(w.get_settings()['mode'],original)
                w.mode.setCurrentIndex(w.mode.findData('mpi_simple'))
                self.assertEqual(w.get_settings()['backend'],'mpi')
                w.mode.setCurrentIndex(w.mode.findData('perf13_simple'))
                self.assertEqual(w.get_settings()['backend'],'gpu')
                w.close()
        lam=PipeWorkspace()
        self.assertEqual(lam.mode.findData('mpi_simple'),-1)
        self.assertEqual(lam.get_settings()['physics'],'laminar')
        lam.close()


    def test_rans_menu(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication,QMessageBox
        app=QApplication.instance() or QApplication([])
        from nodals_gui.unified_launcher import ModeWorkspace
        w=ModeWorkspace()
        with patch.object(QMessageBox,'critical',side_effect=AssertionError):
            w.open_mode('family/rans')
            self.assertFalse(w.rans_cores.isEnabled())
            w.rans_solver.setCurrentIndex(w.rans_solver.findData('mpi_simple'))
            count=min(2,w.rans_cores.maximum())
            self.assertTrue(w.rans_cores.isEnabled())
            w.rans_cores.setValue(count)
            self.assertFalse(w.rans_numerics.isHidden())
            w.rans_numerics.set_options(dict(k_sweeps=5,pressure_atol=1e-7,amg_level_sweeps=[2,None,3]))
            for bid in bm.BENCHMARKS:
                w.open_mode('benchmark/'+bid)
                s=w.stack.currentWidget().get_settings()
                self.assertEqual((s['backend'],s['threads']),('mpi',str(count)))
                self.assertEqual(s['mpi_controls'],w.rans_numerics.options())
                self.assertFalse(w.stack.currentWidget().mpi_panel.isHidden())
            w.open_mode('benchmark/'+bm.LAMINAR_ID)
            self.assertEqual(w.stack.currentWidget().get_settings()['physics'],'laminar')
            w.rans_solver.setCurrentIndex(w.rans_solver.findData('perf13_simple'))
            w.open_mode('benchmark/'+bm.SLIP_ID)
            self.assertEqual(w.stack.currentWidget().get_settings()['backend'],'gpu')
        w.close()


class MeshContract(unittest.TestCase):
    def test_named_traces(self):
        for kind in bm.BENCHMARKS:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                cfg,mesh=mesh_case(root,kind)
                cfg=runner.load_case(root/'model.case',1)
                prepare.validate(cfg)
                self.assertEqual((cfg['momentum_refresh_every'],cfg['k_sweeps'],cfg['tau_sweeps'],
                                  cfg['packed_indices'],cfg['pressure_mode'],cfg['pcg_reductions'],
                                  cfg['partition']),(2,2,2,'auto','mixed','standard','weighted'))
                c=prepare.Case(cfg)
                np.testing.assert_array_equal(c.fields[c.inlet,:3],mesh['inlet_velocity'][c.inlet])
                self.assertEqual(len(c.we),len(mesh['wall_faces']))
                self.assertEqual(len(c.wf),len(mesh['traction_faces']))
                np.testing.assert_array_equal(np.flatnonzero(c.wall),np.unique(mesh['traction_faces']))
                if kind==bm.SLIP_ID:
                    self.assertEqual(cfg['pressure_relaxation'],.3)
                    self.assertEqual(cfg['momentum_damping'],.6)
                if kind in (bm.AHMED_ID,*bm.STEP_IDS):
                    self.assertTrue(c.slip_mask.any())
                    self.assertTrue((c.mask & c.slip_mask == c.slip_mask).all())
                    mesh['traction_faces']=mesh['wall_faces']
                    with self.assertRaises(ValueError):
                        prepare.benchmark_boundaries(
                            mesh,cfg['boundaries'],*self.tagged(c,mesh),len(c.x))
                if kind==bm.PIPE_ID:
                    self.assertGreater(cfg['benchmark_continuity_scale'],0.)

    @staticmethod
    def tagged(c,mesh):
        f,_,_=prepare.exterior(c.e)
        return f,prepare.classify(mesh,f,c.x)

    def test_zero_velocity_is_separate_from_scalar_inlet(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,m=mesh_case(Path(tmp),bm.STEP_ID,'zero_velocity')
            c=prepare.Case(cfg)
            side=np.unique(np.vstack([m['patch_left'],m['patch_right']]))
            self.assertTrue(c.fixed_u[side].all())
            self.assertFalse(c.inlet[side].all())
            self.assertFalse(c.fields[side,:3].any())
            self.assertFalse(c.slip_mask.any())
            with self.assertRaises(ValueError):runner.load_case(Path(tmp)/'model.case',2)

    def test_slip_partition_files(self):
        def fake_distance(X,E,wall,mask,**kwargs):
            offsets=np.r_[0,np.cumsum(np.where(mask,27,4))]
            return np.ones(offsets[-1]),offsets,{}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            controls=dict(momentum_sweeps=4,k_sweeps=3,tau_sweeps=5,momentum_refresh_every=6,
                          pressure_rtol=0.,pressure_atol=1.e-8,pressure_maxiter=75,amg_sweeps=2,
                          amg_rebuild_every=33,amg_level_sweeps=[3,None,2],amg_l1_omega=.75,
                          pressure_mode='schur',amg_interp_max=3,amg_refresh_fine=False)
            cfg,m=mesh_case(root,bm.SLIP_ID,controls=controls)
            self.assertEqual({key:cfg[key] for key in controls},controls)
            cfg['ranks']=2
            prepare.validate(cfg)
            c=prepare.Case(cfg)
            with patch.object(prepare,'evaluate',fake_distance):
                c.prepare(root)
            wire=(root/'config').read_text().split()
            self.assertEqual(wire[0],'MPI5')
            self.assertEqual(wire[2:6],['3','5','0','6'])
            self.assertEqual(wire[8:10],['4','75'])
            self.assertEqual(wire[11:13],['33','2'])
            self.assertEqual((float(wire[21]),float(wire[25])),(0.,.75))
            self.assertEqual(wire[-5:],['1e-08','3','3','0','2'])
            self.assertEqual(sum(p['owned'] for p in c.parts),len(c.x))
            for rank in range(2):
                with (root/f'rank{rank}').open('rb') as stream:
                    def take(count,dtype=np.int32):
                        data=np.fromfile(stream,dtype,count)
                        self.assertEqual(len(data),count)
                        return data
                    magic,nr,n,total,ne,nd,nc=take(7)
                    self.assertEqual((magic,nr,nc),(19053,2,1))
                    orig=c.perm[take(total)]
                    np.testing.assert_array_equal(take(n),orig[:n])
                    take(total)
                    for field in (c.inlet,c.fixed_u,c.wall):
                        np.testing.assert_array_equal(take(total),field[orig])
                    np.testing.assert_array_equal(take(total*3,float).reshape(-1,3),c.x[orig])
                    masks=take(ne*5).reshape(-1,5)[:,4]
                    slip=take(ne)
                    self.assertTrue(slip.any())
                    self.assertTrue(((slip&masks)==slip).all())
                    self.assertEqual(take(ne+1)[-1],nd)
                    take(nd+8*n,float)
                    np.testing.assert_array_equal(take(total*7,float).reshape(7,-1).T,c.fields[orig])
                    self.assertEqual(stream.read(),b'')

    def test_output_and_live_view_with_synthetic_checkpoint(self):
        # No numerical kernels are called. A manufactured pressure gradient
        # and uniform velocity exercise the same atomic files as a real run.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cfg,m=mesh_case(root,bm.PIPE_ID)
            cfg['measure_memory']=False
            cfg['pressure_atol']=1.e-6
            (root/('nodals_mpi.exe' if os.name=='nt' else 'nodals_mpi')).touch()
            def fake_prepare(c,folder):
                c.perm=np.arange(len(c.x))[::-1]
                c.parts=[{'tets':len(c.e)}]
                c.fields[:,3]=-c.x[:,2]
                c.fields[c.perm].tofile(folder/'state1')
            step=dict(it=1,amg_interp_max=4,auto_indices=1,batch_dots=0,base_mom=1.,base_cont=1.,
                      checkpoint=1,vtu=1,dp=1.,yp=34.,nonlinear_mom_abs=.4,nonlinear_cont_abs=.1,
                      nonlinear_mom=.4,nonlinear_cont=.1,pcg=3,pressure_true_rtol=.5,
                      pressure_true_abs=7.5e-7,pressure_rhs_norm=1.5e-6,pressure_target_abs=1.e-6,
                      pressure_converged=1,
                      outlet_flux_error_pct=0.,production_seconds=.01,converged=0,amg_refresh=1,
                      pcg_s=.002,correction_s=.001,k_iterations=2,tau_iterations=2,
                      k_true_rtol=.5,tau_true_rtol=.5)
            log=io.StringIO()
            with patch.object(prepare.Case,'prepare',fake_prepare),patch.object(launch,'LIB',root), \
                 patch.object(launch.subprocess,'Popen') as proc,contextlib.redirect_stdout(log):
                stub=proc.return_value.__enter__.return_value
                stub.stdout=['SETUP 0.01\n','SWEEPS 1 0\n','LEVELS 100 10\n','STEP '+json.dumps(step)+'\n']
                stub.wait.return_value=0
                folder,result=launch.run(cfg)
                args=proc.call_args.args[0]
                self.assertIn('--auto-indices',args)
                self.assertIn('mixed',args)
                self.assertNotIn('--batch-dots',args)
            self.assertIn('OUTPUT '+str(folder),log.getvalue())
            self.assertEqual(read(folder/'case.json')['benchmark_spec'],cfg['benchmark_spec'])
            self.assertFalse(result['converged'])
            self.assertEqual(result['amg_effective_sweeps'],[1,0])
            self.assertEqual(result['pressure_misses'],0)
            self.assertEqual(result['pressure_worst_abs'],7.5e-7)
            self.assertEqual(read(folder/'history.json')[-1]['pressure_target_abs'],1.e-6)
            self.assertTrue((folder/'vtu/flow_000001.vtu').is_file())
            self.assertEqual(read(folder/'history.json')[-1]['it'],1)
            with np.load(folder/'checkpoint.npz') as cp:
                np.testing.assert_array_equal(cp['p'],-m['X'][:,2])
            self.assertTrue(snapshot(folder,bm.PIPE_ID)['final'])


if __name__=='__main__':
    unittest.main()
