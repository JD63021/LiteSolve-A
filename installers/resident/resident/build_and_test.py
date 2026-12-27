# SPDX-License-Identifier: GPL-3.0-or-later
import ctypes as ct,json,os,sys
from pathlib import Path
from run_wall_sst import resolve
from build_support import prepare
cfg=resolve(json.loads(Path(sys.argv[1]).read_text()));prepare(cfg,Path(sys.argv[1]))
os.environ.update(NODALS_RESIDENT_FG_TOL='1e-10',NODALS_RESIDENT_FG_CAP='120',NODALS_RESIDENT_FG_RESTART='8')
lib=ct.CDLL(str(Path(__file__).resolve().parent/'build/libsimple.so'))
assert lib.simple_is_cuda()==1 and lib.simple_pmis_available()==1
lib.simple_resident_fg_selftest.argtypes=[ct.c_void_p,ct.c_int];lib.simple_resident_fg_selftest.restype=ct.c_int
msg=ct.create_string_buffer(2048)
if lib.simple_resident_fg_selftest(msg,len(msg)):raise RuntimeError('Resident native CUDA selftest: '+msg.value.decode())
print('RESIDENT_NATIVE_CUDA_SADDLE_POINT_TEST PASS',flush=True)
(Path(__file__).resolve().parent.parent/'RESIDENT_NATIVE_TEST.ok').write_text('native CUDA saddle-point self-test passed\n')
