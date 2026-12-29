# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the native menu and both prepared-case contracts without solving."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from test_cpu_mpi import mesh_case,bm
from perf13 import runner as gpu
from perf10 import runner as perf10
from cpu_mpi import runner as cpu


class WindowsContracts(unittest.TestCase):
    def test_workflows(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication,QMessageBox,QTabWidget
        from nodals_gui.windows_workspace import WindowsWorkspace
        from nodals_gui.unified_bridge import prepare
        from test_windows_general import example
        app=QApplication.instance() or QApplication([])
        with patch.object(QMessageBox,'critical',side_effect=AssertionError), \
             patch.object(QMessageBox,'warning',side_effect=AssertionError), \
             tempfile.TemporaryDirectory() as tmp:
            window=WindowsWorkspace()
            self.addCleanup(window.close)
            window.open_mode('family/rans')
            window.rans_solver.setCurrentIndex(window.rans_solver.findData('resident_coupled'))
            window.home_btn.click()
            for workflow in ('guided','expert'):
                with self.subTest(workflow=workflow):
                    self.assertEqual(window.stack.currentIndex(),0)
                    window.open_mode(workflow)
                    w=window.stack.currentWidget()
                    self.assertEqual(isinstance(w.pages,QTabWidget),workflow=='expert')
                    self.assertEqual(w.pages.count(),6)
                    self.assertEqual(w.source_req()['source'],'cylinder')
                    self.assertEqual(w.source.findData('benchmark'),-1)
                    self.assertEqual(w.get_settings()['mode'],'mpi_simple')
                    self.assertEqual(w.get_settings()['case_kind'],'general_rans')
                    for mode in ('perf13_simple','resident_simple','resident_coupled','mpi_simple'):
                        w.mode.setCurrentIndex(w.mode.findData(mode))
                        settings=w.get_settings()
                        self.assertEqual(settings['mode'],mode)
                        self.assertEqual(settings['pressure_relaxation'],.7 if mode=='mpi_simple' else .3)
                        self.assertEqual(settings['wall'],'bf3')
                    # Use a small prepared import in place of a Gmsh process.
                    folder=Path(tmp)/workflow
                    folder.mkdir()
                    req=example(folder)
                    w.project=folder
                    w.source.setCurrentIndex(w.source.findData('import'))
                    w.geom_path.setText(str(folder/'mesh with spaces.npz'))
                    w.scale.setText('0.001')
                    w.scan_req=w.source_req()
                    w.scan_complete()
                    for row in range(w.bc_table.rowCount()):
                        name=w.bc_table.item(row,0).text()
                        kind=req['conditions'][req['assignments'][name]]['type']
                        cb=w.bc_table.cellWidget(row,1)
                        cb.setCurrentIndex(cb.findData(kind))
                    def go(index):
                        if w.expert:
                            w.pages.setCurrentIndex(index)
                        else:
                            w.next.click()
                        self.assertEqual(w.pages.currentIndex(),index)
                    for index in range(1,5):
                        go(index)
                    with patch.object(w,'launch') as launch:
                        w.prepare()
                        prepare(folder,folder)
                        w.prepare_complete()
                        go(5)
                        w.start_button.click()
                        self.assertEqual(launch.call_args.args[0],'solve')
                        self.assertIn('cpu_mpi.runner',launch.call_args.args[1])
                    w.fields['pressure_relaxation'].setText('.42')
                    with self.assertRaisesRegex(ValueError,'Prepare again'):
                        w.require_prepared()
                    window.home_btn.click()
                    window.open_mode(workflow)
                    self.assertIs(window.stack.currentWidget(),w)
                    self.assertEqual(w.get_settings()['pressure_relaxation'],.42)
                    window.home_btn.click()
                    app.processEvents()
            window.open_mode('family/rans')
            self.assertEqual(window.rans_solver.currentData(),'resident_coupled')

    def test_compact_windows_layout(self):
        """Test in Qt logical pixels, including a very short desktop and large fonts."""
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtCore import QPoint, QSettings, QSize
        from PySide6.QtWidgets import QApplication,QMessageBox,QScrollArea
        from nodals_gui.windows_workspace import WindowsWorkspace
        app=QApplication.instance() or QApplication([])
        def settle():
            for _ in range(4):
                app.processEvents()
        def visible(widget):
            self.assertTrue(widget.isVisible())
            p=widget.mapTo(window,QPoint(0,0))
            self.assertTrue(window.rect().contains(widget.rect().translated(p)))
        with tempfile.TemporaryDirectory() as tmp, patch.object(QMessageBox,'critical',side_effect=AssertionError):
            settings=QSettings(str(Path(tmp)/'local.ini'),QSettings.Format.IniFormat)
            settings.setValue('ui_font_pt',13)
            with patch('nodals_gui.unified_launcher.QSettings',return_value=settings):
                window=WindowsWorkspace()
                try:
                    self.assertEqual(window.size.currentText(),'10')
                    window.resize(800,440)
                    window.show()
                    for bid in bm.BENCHMARKS:
                        window.open_mode('benchmark/'+bid)
                        case=window.stack.currentWidget()
                        with self.subTest(benchmark=bid):
                            self.assertIsInstance(case.pages.widget(2),QScrollArea)
                            self.assertIsInstance(case.pages.widget(4),QScrollArea)
                            case.show_step(5)
                            case.run_status.setText('C:/'+('very_long_directory/'*25))
                            case.status.setText('Progress '+('1234567890'*30))
                            for pt in (8,13,25):
                                window.size.setCurrentText(str(pt))
                                settle()
                                self.assertEqual(app.font().pointSize(),pt)
                                self.assertEqual(case.log.font().pointSize(),pt)
                                self.assertEqual(window.geometry().size(),QSize(800,440))
                                for b in (case.start_button,case.stop_button,case.back,window.size,window.home_btn):
                                    visible(b)
                            scroll=case.pages.widget(5).findChild(QScrollArea)
                            pos=case.start_button.mapTo(window,QPoint(0,0))
                            for bar in (scroll.verticalScrollBar(),scroll.horizontalScrollBar()):
                                bar.setValue(bar.maximum())
                            settle()
                            self.assertEqual(pos,case.start_button.mapTo(window,QPoint(0,0)))
                            with patch.object(case,'run') as fake_run:
                                case.start_button.click()
                                fake_run.assert_called_once_with()
                            case.results.setPlainText('Example report')
                            self.assertEqual(case.run_tabs.currentWidget(),case.results)
                            case.results.clear()
                            self.assertEqual(case.run_tabs.currentWidget(),case.log)
                            case.back.click()
                            self.assertEqual(case.pages.currentIndex(),4)
                            window.adjust_text(0)
                            self.assertEqual(window.size.currentText(),'10')
                            window.home()
                    window.size.setCurrentText('9')
                    self.assertEqual(int(settings.value('windows_ui_font_pt')),9)
                    self.assertEqual(int(settings.value('ui_font_pt')),13)
                finally:
                    window.close()
                restored=WindowsWorkspace()
                self.assertEqual(restored.size.currentText(),'9')
                restored.close()

    def test_unique_job_names(self):
        # Emulate the strict pywin32 string conversion even on non-Windows hosts.
        from nodals_gui.windows_job import supervise_native
        seen=set()
        def create(attributes,name):
            if not isinstance(name,str):
                raise TypeError('None is not a valid string in this context')
            self.assertTrue(name)
            self.assertNotIn(name,seen)
            seen.add(name)
            return MagicMock()
        jobs=MagicMock()
        jobs.CreateJobObject.side_effect=create
        jobs.QueryInformationJobObject.side_effect=lambda *_: {'BasicLimitInformation':{'LimitFlags':0}}
        jobs.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE=8192
        with patch.dict(sys.modules,dict(win32api=MagicMock(),win32con=MagicMock(),win32job=jobs)), \
                patch('nodals_gui.windows_job.subprocess.Popen') as spawn:
            worker=spawn.return_value.__enter__.return_value
            worker.poll.return_value=worker.returncode=0
            for _ in range(2):
                self.assertEqual(supervise_native([sys.executable,'-V'],{},Path('stop'),lambda:False,False),0)
        self.assertEqual(len(seen),2)
        self.assertEqual(jobs.AssignProcessToJobObject.call_count,2)

    def test_pipe_scan(self):
        # Same supervisor and worker as the Scan button. No solver or MPI launch.
        app=Path(__file__).resolve().parents[2]/'app'
        with tempfile.TemporaryDirectory(prefix='LiteSolve pipe scan ') as tmp:
            out=Path(tmp)
            req=out/'geometry_request.json'
            req.write_text(json.dumps(dict(source='cylinder',diameter=.0889,length=4.445,
                                           structured=True,solver_root=str(app),cap=500000)))
            result=subprocess.run([sys.executable,'-u','-m','nodals_gui.managed_run',str(out/'stop'),
                                   sys.executable,'-u','-m','nodals_gui.unified_mesh','scan',str(req)],
                                  cwd=app,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,encoding='utf-8',errors='replace',timeout=60)
            self.assertEqual(result.returncode,0,result.stdout)
            meta=json.loads((out/'geometry.json').read_text())
            self.assertEqual({f['id'] for f in meta['faces']},{'inlet','outlet','wall'})
            self.assertTrue((out/'preview.npz').is_file())

    def test_menu(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication,QMessageBox
        from nodals_gui.windows_workspace import WindowsWorkspace
        app=QApplication.instance() or QApplication([])
        with patch.object(QMessageBox,'critical',side_effect=AssertionError):
            window=WindowsWorkspace()
            self.assertEqual(window.stack.currentIndex(),0)
            window.open_mode('family/rans')
            self.assertEqual(window.rans_solver.currentData(),'mpi_simple')
            self.assertTrue(window.rans_cores.isEnabled())
            window.rans_numerics.set_options(dict(k_sweeps=4,amg_level_sweeps=[3,None,2],pressure_atol=1.e-9))
            for bid in bm.BENCHMARKS:
                for mode in ('mpi_simple','perf13_simple','resident_simple','resident_coupled'):
                    with self.subTest(case=bid,mode=mode):
                        window.rans_solver.setCurrentIndex(window.rans_solver.findData(mode))
                        window.open_mode('benchmark/'+bid)
                        case=window.stack.currentWidget()
                        self.assertTrue(case.source_req()['source'])
                        s=case.get_settings()
                        self.assertTrue(s['bundled_rans'])
                        self.assertEqual(s['mode'],mode)
                        self.assertEqual(case.mode.count(),4)
                        self.assertFalse(case.solver_root.isEnabled())
                        self.assertEqual(s['backend'],'mpi' if mode=='mpi_simple' else 'gpu')
                        if mode in ('resident_simple','resident_coupled'):
                            case.scan_req=case.source_req()
                            self.assertEqual(case.solver_command(dict(resident_engine='perf10'))[:2],
                                             ['-m','perf10.runner'])
                            for field in ('fg_tol','fg_cap','restart'):
                                self.assertEqual(case.fields[field].isHidden(),mode!='resident_coupled')
                        self.assertEqual(case.mpi_panel.isHidden(),mode!='mpi_simple')
                        if mode=='mpi_simple':self.assertEqual(s['mpi_controls']['k_sweeps'],4)
                        window.home()
            window.close()

    @unittest.skipUnless(os.name=='nt','Requires Windows Job Objects')
    def test_native_job(self):
        import sys
        from nodals_gui.windows_job import supervise_native
        with tempfile.TemporaryDirectory(prefix='job with spaces ') as tmp:
            marker=Path(tmp)/'worker ready'
            token=Path(tmp)/'stop'
            child=[sys.executable,'-c','import sys;from pathlib import Path;Path(sys.argv[1]).touch()',str(marker)]
            self.assertEqual(supervise_native(child,dict(os.environ),token,lambda:False,False),0)
            self.assertTrue(marker.is_file())
            child=[sys.executable,'-c','import time; time.sleep(8)']
            self.assertEqual(supervise_native(child,dict(os.environ),token,lambda:True,False),130)

    def test_preparation(self):
        for bid in bm.BENCHMARKS:
            with self.subTest(case=bid),tempfile.TemporaryDirectory(prefix='LiteSolve test ') as tmp:
                root=Path(tmp)
                mesh_case(root,bid,perf13=True)
                cfg=gpu.configure(gpu.load_case(root/'model.case'),threads=2)
                self.assertEqual(cfg['resident_engine'],'perf13')
                self.assertEqual(cfg['wall_profile'],'split')
                self.assertEqual(cfg['scalar_preconditioner'],'none')
                self.assertEqual(cfg['benchmark_spec']['id'],bid)
                for mode,linear in [('resident_simple','simple'),('resident_coupled','fgmres')]:
                    mesh_case(root,bid,perf10_mode=mode)
                    prepared=perf10.load_case(root/'model.case')
                    cfg=perf10.configure(prepared,threads=2)
                    self.assertEqual(cfg['resident_engine'],'perf10')
                    self.assertEqual(cfg['resident_linear'],linear)
                    self.assertEqual(cfg['field_precision'],'float64')
                    self.assertEqual(cfg['stabilization_metric'],'invariant')
                    self.assertEqual(cfg['wall_quadrature'],'symmetric_degree6')
                    self.assertEqual(cfg['benchmark_spec']['id'],bid)
                    self.assertEqual(cfg['boundaries'],prepared['boundaries'])
                    for field in ('fgmres_rtol','fgmres_maxiter','fgmres_restart'):
                        self.assertEqual(cfg[field],prepared[field])
                mesh_case(root,bid,controls=dict(tau_sweeps=4,pressure_atol=1e-8))
                cfg=cpu.load_case(root/'model.case',1)
                self.assertEqual(cfg['tau_sweeps'],4)
                self.assertEqual(cfg['pressure_atol'],1e-8)
                self.assertEqual(cfg['resident_engine'],'mpi')

if __name__=='__main__':
    unittest.main()
