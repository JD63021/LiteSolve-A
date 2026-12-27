# SPDX-License-Identifier: GPL-3.0-or-later
import sys,json
from pathlib import Path
from run_wall_sst import resolve
from a4_scalar_fgs import install
import run_a4_adaptive as runner
cfg=resolve(json.loads(Path(sys.argv[1]).read_text()))
install(runner.Native,cfg)
sys.exit(runner.run(cfg))
