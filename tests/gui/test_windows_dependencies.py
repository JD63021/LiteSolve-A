# SPDX-License-Identifier: GPL-3.0-or-later
"""No downloads, installer processes or solver runs."""
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import lite_runtime as rt

with patch.object(sys,'path',[str(Path(__file__).resolve().parents[2]/'windows'),*sys.path]):
    import dependencies as deps


class WindowsDependencies(unittest.TestCase):
    def test_optional_freecad(self):
        with patch.object(deps,'freecad_command',side_effect=[None,None,'found','found']), \
             patch.object(deps.shutil,'which',return_value='winget.exe'), \
             patch.object(deps.cuda_setup,'yes',side_effect=[False,True]), \
             patch.object(deps.subprocess,'run') as run:
            self.assertFalse(deps.install_cad())
            run.assert_not_called()
            self.assertTrue(deps.install_cad())
            self.assertTrue(deps.install_cad())
            run.assert_called_once_with(['winget.exe','install','--id','FreeCAD.FreeCAD',
                                         '--exact','--source','winget'],check=True)

    def test_find_installed(self):
        with tempfile.TemporaryDirectory(prefix='PV test ') as tmp:
            p=Path(tmp)/'ParaView 6.1.1/bin/paraview.exe'
            p.parent.mkdir(parents=True)
            p.touch()
            with patch.object(rt,'WINDOWS',True), patch.dict(os.environ,{'ProgramFiles':tmp},clear=True):
                self.assertEqual(rt.paraview_executable(),str(p))
                with patch.object(deps,'get_viewer') as fetch:
                    self.assertEqual(deps.install_viewer(),0)
                    fetch.assert_not_called()

    def test_download(self):
        data=b'Test only'
        with tempfile.TemporaryDirectory() as tmp, patch.object(Path,'home',return_value=Path(tmp)), \
             patch.object(deps.repair_cpu,'ROOT',Path(tmp)), \
             patch.object(deps.urllib.request,'urlopen') as url, \
             patch.object(deps,'PV_SHA256',hashlib.sha256(data).hexdigest()):
            target=Path(tmp)/'install'
            target.mkdir()
            url.return_value=io.BytesIO(b'wrong bytes')
            with self.assertRaises(ValueError):deps.get_viewer(target)
            self.assertFalse((target/deps.PV_FILE).exists())
            url.return_value=io.BytesIO(data)
            self.assertEqual(deps.get_viewer(target).read_bytes(),data)
            (Path(tmp)/deps.PV_FILE).write_bytes(data)
            self.assertEqual(deps.get_viewer(target).read_bytes(),data)
            self.assertEqual(url.call_count,2)

    def test_setup(self):
        with patch.object(deps,'paraview_executable',return_value=None), \
             patch.object(deps,'get_viewer') as get, \
             patch.object(deps.repair_cpu,'open_installer') as start:
            with patch('builtins.input',return_value='n'):
                self.assertEqual(deps.install_viewer(),0)
                get.assert_not_called()
                start.assert_not_called()
            with patch.object(deps,'paraview_executable',side_effect=[None,'installed']):
                self.assertEqual(deps.install_viewer(standalone=True),0)
                start.assert_called_once_with(get.return_value)
        with patch.object(deps.cuda_setup,'yes',return_value=False), \
             patch.object(deps,'toolchain',side_effect=[RuntimeError('missing'),{}]), \
             patch.object(deps.shutil,'which',return_value='winget.exe'), \
             patch('builtins.input',return_value='y'),patch.object(deps.subprocess,'run') as run:
            deps.ensure_cpp()
            self.assertIn('Microsoft.VisualStudio.2022.BuildTools',run.call_args.args[0])


class NativePrerequisites(unittest.TestCase):
    def test_compiler_outside_path(self):
        with tempfile.TemporaryDirectory(prefix='CUDA tools ') as tmp:
            root=Path(tmp)
            nvcc=root/'NVIDIA GPU Computing Toolkit/CUDA/v12.9/bin/nvcc.exe'
            nvcc.parent.mkdir(parents=True)
            nvcc.touch()
            env={'PROGRAMFILES':tmp,'PATH':str(root/'stale')}
            with patch.object(deps.cuda_setup.build,'installed_cuda_path',return_value=None), \
                 patch.object(deps.cuda_setup.build.shutil,'which',return_value=None):
                self.assertEqual(deps.cuda_setup.build.find_nvcc(env),str(nvcc.resolve()))
                self.assertEqual(env['CUDA_PATH'],str(nvcc.resolve().parents[1]))
                self.assertEqual(env['PATH'].split(os.pathsep)[0],str(nvcc.resolve().parent))

    def test_sdk_missing(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(deps.shutil,'which',return_value='present'):
            env=dict(PATH=tmp,INCLUDE=tmp,LIB=tmp)
            for name in ('windows.h','vector'):
                (Path(tmp)/name).touch()
            with self.assertRaisesRegex(RuntimeError,'kernel32.lib'):
                deps.cuda_setup.build.checked_toolchain(env)
            (Path(tmp)/'kernel32.lib').touch()
            self.assertEqual(deps.cuda_setup.build.checked_toolchain(env),env)

    def test_nvidia_smi_and_missing_driver(self):
        cu=deps.cuda_setup
        with patch.object(cu,'nvidia_smi',return_value='nvidia-smi.exe'), \
             patch.object(cu.subprocess,'check_output',return_value='NVIDIA GeForce RTX 2070 SUPER, 610.88, 7.5\n'):
            self.assertEqual(cu.query_gpu(0),'sm_75')
        with patch.object(cu,'query_gpu',return_value=None),patch.object(cu,'has_adapter',return_value=False), \
             patch.object(cu,'yes') as ask, patch.object(cu,'get_toolkit') as fetch:
            self.assertFalse(cu.ensure_gpu())
            ask.assert_not_called()
            fetch.assert_not_called()
        with patch.object(cu,'query_gpu',return_value=None),patch.object(cu,'has_adapter',return_value=True), \
             patch.object(cu,'yes',return_value=True),patch.object(cu.webbrowser,'open') as page:
            self.assertFalse(cu.ensure_gpu())
            page.assert_called_once_with(cu.DRIVER_PAGE)

    def test_no_gpu_download_when_working_or_declined(self):
        cu=deps.cuda_setup
        with patch.object(cu,'query_gpu',return_value='sm_75'),patch.object(cu.build,'toolchain',return_value={}), \
             patch.object(cu,'compiler_probe') as check,patch.object(cu,'get_toolkit') as fetch, \
             patch.object(cu,'yes',return_value=False) as ask:
            self.assertTrue(cu.ensure_gpu())
            ask.assert_not_called()
            check.side_effect=RuntimeError('Missing nvcc')
            self.assertFalse(cu.ensure_gpu())
            ask.assert_called_once()
            fetch.assert_not_called()

    def test_nvcc_rechecked_after_install(self):
        cu=deps.cuda_setup
        with tempfile.TemporaryDirectory() as tmp, patch.object(cu,'query_gpu',return_value='sm_75'), \
             patch.object(cu.build,'toolchain',return_value={'PROGRAMFILES':tmp}), \
             patch.object(cu,'compiler_probe',side_effect=[RuntimeError('Missing nvcc'),None]) as probe, \
             patch.object(cu,'get_toolkit',return_value='verified.exe'),patch.object(cu,'yes',return_value=True), \
             patch.object(cu.repair_cpu,'open_installer') as start:
            self.assertTrue(cu.ensure_gpu(required=True))
            start.assert_called_once_with('verified.exe')
            self.assertEqual(probe.call_count,2)

    def test_reject_wrong_cuda_bytes_and_reuse_verified_local_copy(self):
        cu=deps.cuda_setup
        data=b'fixture'
        with tempfile.TemporaryDirectory() as tmp,patch.object(Path,'home',return_value=Path(tmp)), \
             patch.object(cu.repair_cpu,'ROOT',Path(tmp)),patch.object(cu.urllib.request,'urlopen') as url, \
             patch.object(cu,'CUDA_SHA256',hashlib.sha256(data).hexdigest()):
            target=Path(tmp)/'stage'
            target.mkdir()
            url.return_value=io.BytesIO(b'bad')
            with self.assertRaises(ValueError):
                cu.get_toolkit(target)
            self.assertFalse((target/cu.CUDA_FILE).exists())
            (Path(tmp)/cu.CUDA_FILE).write_bytes(data)
            self.assertEqual(cu.get_toolkit(target).read_bytes(),data)
            self.assertEqual(url.call_count,1)

    def test_independent_solver_selection(self):
        for cpu,gpu in ((True,False),(False,True),(False,False),(True,True)):
            with self.subTest(cpu=cpu,gpu=gpu),patch.object(sys,'platform','win32'), \
                 patch.object(sys,'argv',['dependencies.py']),patch.object(deps,'ensure_cpp'), \
                 patch.object(deps.repair_cpu,'repair',return_value=int(not cpu)), \
                 patch.object(deps.cuda_setup,'ensure_gpu',return_value=gpu) as check, \
                 patch.object(deps,'install_viewer',return_value=0),patch.object(deps,'shortcuts'), \
                 patch.object(deps,'install_cad',return_value=False), \
                 patch.object(deps.subprocess,'run') as launch:
                self.assertEqual(deps.main(),0 if cpu or gpu else 1)
                check.assert_called_once()
                if gpu and not cpu:
                    self.assertIn('--launcher-only',launch.call_args.args[0])
                else:
                    launch.assert_not_called()

    def test_probe_compiles_and_links_only(self):
        cu=deps.cuda_setup
        from types import SimpleNamespace
        def compiler(args,cwd,**kw):
            self.assertIn('-arch=sm_75',args)
            self.assertIn('cuda_runtime.h',(Path(cwd)/'check.cu').read_text())
            (Path(cwd)/'check.exe').touch()
            return SimpleNamespace(returncode=0)
        with patch.object(cu.build,'find_nvcc',return_value='nvcc.exe'), \
             patch.object(cu.subprocess,'check_output',return_value='release 12.9'), \
             patch.object(cu.subprocess,'run',side_effect=compiler) as call:
            cu.compiler_probe({},'sm_75')
            self.assertEqual(call.call_count,1)
            call.side_effect=None
            call.return_value=SimpleNamespace(returncode=1)
            with self.assertRaisesRegex(RuntimeError,'compile/link'):
                cu.compiler_probe({},'sm_75')

    def test_mpi_runtime_sdk_detection_is_independent(self):
        repair=deps.repair_cpu
        with patch.object(rt,'mpi_executable',return_value='mpiexec.exe'), \
             patch.object(repair,'runtime_dll',return_value=True) as dll, \
             patch.object(rt,'mpi_sdk_paths',return_value=(None,None)) as sdk:
            self.assertEqual(repair.inspect_mpi(),[repair.SDK])
            sdk.return_value=(Path('inc'),Path('msmpi.lib'))
            self.assertEqual(repair.inspect_mpi(),[])
            dll.return_value=False
            self.assertEqual(repair.inspect_mpi(),[repair.RUNTIME])
