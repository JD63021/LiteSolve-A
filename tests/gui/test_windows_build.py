# SPDX-License-Identifier: GPL-3.0-or-later
"""Inspect build commands and the file cache with isolated simulated tools."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("win_builder",ROOT/"windows/build.py")
builder=importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class NativeBuild(unittest.TestCase):
    def test_x64_targets_and_cache(self):
        commands=[]
        def invoke(cmd,cwd,**kw):
            if '/fo' in cmd:
                self.assertEqual(cmd[-1],'launcher.rc')
                Path(cmd[cmd.index('/fo')+1]).write_bytes(b'resource')
                return
            commands.append(cmd)
            self.assertTrue(kw['check'])
            self.assertFalse(kw.get('shell',False))
            if '-o' in cmd:
                filename=cmd[cmd.index('-o')+1]
            else:
                filename=next(x for x in cmd if x.startswith('/Fe'))[3:]
            (Path(cwd)/filename).write_bytes(b'test')
        with tempfile.TemporaryDirectory(prefix='Windows build test ') as tmp:
            tmp=Path(tmp)
            (tmp/'mpi.h').touch()
            (tmp/'msmpi.lib').touch()
            (tmp/'windows').mkdir()
            for name in ('win_memory.cpp','launcher.cpp','launcher.rc','LiteSolve-A.ico'):
                (tmp/'windows'/name).write_bytes((ROOT/'windows'/name).read_bytes())
            env={'PATH':str(tmp),'NVCC':str(tmp/'nvcc.exe')}
            with patch.object(builder.sys,'platform','win32'),patch.object(builder,'BASE',tmp), \
                 patch.object(builder,'MPI_BIN',tmp/'cpu'),patch.object(builder,'GPU_BIN',tmp/'gpu'), \
                 patch.object(builder,'toolchain',return_value=env),patch.object(builder,'sdk',return_value=(tmp,tmp/'msmpi.lib')), \
                 patch.object(builder,'cpu_options',return_value=('cl.exe',['/DNODALS_MPI_NO_AVX2'])), \
                 patch.object(builder.shutil,'which',side_effect=lambda x,path:str(tmp/Path(x).name)), \
                 patch.object(builder.subprocess,'run',side_effect=invoke):
                for repeat in range(2):
                    for target in ('cpu','launcher','gpu'):
                        builder.build(target,arch='sm_86')
                    self.assertEqual(len(commands),9)
                self.assertTrue((tmp/'LiteSolve-A.exe').is_file())
                self.assertTrue(any(str(x).endswith('app.res') for c in commands for x in c))
                self.assertTrue((tmp/'cpu/nodals_mpi.exe').is_file())
                self.assertEqual({p.name for p in (tmp/'gpu').glob('*.dll')},
                    {'libsimple.dll','libdistance.dll','libhostcsr.dll','libtau11_audit.dll',
                     'librans_a4_adaptive_full32_wall_split.dll'})
                mpi=next(c for c in commands if '/Fenodals_mpi.exe' in c)
                self.assertIn(str(tmp/'msmpi.lib'),mpi)
                self.assertIn(str(tmp/'windows/win_memory.cpp'),mpi)
                self.assertIn('/DNODALS_WALL_SPLIT',mpi)
                self.assertTrue(all(Path(c[0]).is_absolute() for c in commands))
                self.assertEqual(sum('-arch=sm_86' in c for c in commands),2)
                self.assertFalse(any('bash' in c or 'wsl' in c for c in commands))
                builder.build('gpu',arch='sm_89')
                self.assertEqual(len(commands),11)

    def test_arch(self):
        with patch.dict(builder.os.environ,{'CUDA_ARCH':'sm_86'}):
            self.assertEqual(builder.cuda_arch(),'sm_86')
        with patch.dict(builder.os.environ,{'CUDA_ARCH':'not-an-architecture'}):
            with self.assertRaises(ValueError):builder.cuda_arch()

    def test_lock_and_live_file_retry(self):
        import lite_runtime as rt
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'history.json'
            src=Path(tmp)/'next.json'
            dest.write_text('old')
            src.write_text('new')
            real=Path.replace
            attempts=[]
            def busy(path,destination):
                attempts.append(path)
                if len(attempts)==1:raise PermissionError
                return real(path,destination)
            with rt.build_lock(Path(tmp)/'build.lock'),patch.object(rt,'WINDOWS',True),patch.object(Path,'replace',busy):
                rt.publish_file(src,dest)
            self.assertEqual(len(attempts),2)
            self.assertEqual(dest.read_text(),'new')


if __name__=='__main__':
    unittest.main()
