#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Usage: bash LiteSolve-A_Live.sh [PERF13 run folder or project folder]
# This viewer never starts, stops or modifies a solver.
set -eu
here="$(cd -- "$(dirname -- "$0")" && pwd)"
app=""
for root in "$here" "${LITESOLVE_ROOT:-}" "$here/LiteSolve-A_PERF13" "$HOME/Downloads/LiteSolve-A_PERF13" "$here" "$PWD"; do
    if [[ -n "$root" && -f "$root/app/nodals_gui/step_gui.py" ]]; then
        app="$(cd -- "$root/app" && pwd)"
        break
    fi
done
if [[ -z "$app" ]]; then
    echo 'Set LITESOLVE_ROOT to your extracted LiteSolve-A_PERF13 folder.' >&2
    exit 1
fi
if (( $# > 1 )); then echo 'Pass one run or project folder, or omit it to use the latest PERF13 step run.' >&2; exit 1; fi
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$app${PYTHONPATH:+:$PYTHONPATH}"
gui=""
for py in "${LITESOLVE_GUI_PYTHON:-}" "$HOME/litesolve-gui-venv/bin/python" "$HOME/miniconda3/bin/python" python3; do
    if [[ -n "$py" ]] && "$py" -c 'import PySide6, scipy, matplotlib' >/dev/null 2>&1; then gui="$py"; break; fi
done
if [[ -z "$gui" ]]; then echo 'Set LITESOLVE_GUI_PYTHON to your existing GUI Python.' >&2; exit 1; fi
exec "$gui" -u - "$@" <<'PY'
import os, sys, re, math, json, time
from pathlib import Path
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QTabWidget, QVBoxLayout,
                                QLineEdit, QPushButton)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from nodals_gui.live_benchmark_gui import LiveBenchmark
from nodals_gui.live_benchmark import file_stamp
from nodals_gui.unified_step import STEP_IDS,SLIP_ID

def read(p):
    return json.loads(p.read_text())

def select_run(arg):
    if arg:
        p=Path(arg).expanduser().resolve()
        if p.name in ('case.json','run.log','history.json','checkpoint.npz'): p=p.parent
        if (p/'case.json').is_file(): candidates=[p/'case.json']
        else: candidates=list((p/'runs' if (p/'runs').is_dir() else p).glob('solution_perf13_simple_*/case.json'))
    else:
        candidates=[]
        for parent in ('LiteSolve-A_Unified_results','LiteSolve-A_projects'):
            candidates.extend((Path.home()/'Downloads'/parent).glob('project_*/runs/solution_perf13_simple_*/case.json'))
    for path in sorted(candidates,key=lambda p:p.parent.name,reverse=True):
        try:
            cfg=read(path)
            if cfg.get('benchmark_spec',{}).get('id') in STEP_IDS and cfg.get('resident_engine')=='perf13':
                return path.parent,cfg
        except (ValueError,OSError):
            continue
    raise SystemExit('No PERF13 step run found. Pass the OUTPUT folder printed by run_perf13.sh.')

def tail(path):
    try:
        with path.open('rb') as f:
            f.seek(max(0,os.fstat(f.fileno()).st_size-32768))
            return f.read().decode(errors='replace')
    except OSError:
        return ''

def finite(v):
    return isinstance(v,(float,int)) and math.isfinite(v)

def labelval(v):
    return f'{v:.3e}' if finite(v) else '—'

def error(v):
    return f'{v:+.2f}%' if finite(v) else 'no crossing'

class Monitor(QWidget):


    def __init__(self,run,cfg):
        super().__init__()
        self.benchmark_id=cfg["benchmark_spec"]["id"]
        self.run_dir=run
        self.cfg=cfg
        self.setWindowTitle('LiteSolve-A  •  PERF13  •  '+('3H slip step' if self.benchmark_id==SLIP_ID else 'Vogel–Eaton step'))
        self.resize(1270,850)
        box=QVBoxLayout(self)
        self.progress=QLabel()
        self.progress.setStyleSheet('font-size: 17px; font-weight: bold; padding: 4px')
        self.progress.setWordWrap(True)
        box.addWidget(self.progress)
        self.tabs=QTabWidget()
        box.addWidget(self.tabs,1)
        page=QWidget()
        layout=QVBoxLayout(page)
        self.tabs.addTab(page,'Convergence')
        self.summary=QLabel('Waiting for a completed checkpoint…')
        self.summary.setStyleSheet('background-color:#e3f2f0; color:#123f44; font-size:15px; font-weight:bold; padding:10px')
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.figure=Figure(figsize=(10,6),layout='constrained')
        self.canvas=FigureCanvasQTAgg(self.figure)
        layout.addWidget(self.canvas,1)
        self.axes=self.figure.subplots(2,1,sharex=True)
        self.info=QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.info)
        # Reuse the installed step panel and its separate CPU-only checkpoint reader.
        py=Path.home()/'miniconda3/bin/python'
        self.solver_python=QLineEdit(os.environ.get('LITESOLVE_SOLVER_PYTHON',str(py) if py.is_file() else sys.executable))
        self.report=LiveBenchmark(self,run)
        self.report.setWindowFlags(Qt.WindowType.Widget)
        for b in self.report.findChildren(QPushButton):
            if b.text()=='Close viewer': b.hide()
        self.tabs.addTab(self.report,'Reattachment errors  /  Floor shear  /  Wall y⁺')
        self.signal=None
        self.hsig=None
        self.gsig=None
        self.rows=[]
        self.timer=QTimer(self)
        self.timer.setInterval(1500)
        self.timer.timeout.connect(self.update_view)
        self.timer.start()
        self.update_view()

    def draw(self,rows,extra):
        data={r['it']:r for r in rows if 'it' in r}
        for i,m,c in extra:
            it=int(i)
            if 'nonlinear_mom' not in data.get(it,{}):
                data[it]=dict(data.get(it,{}),it=it,nonlinear_mom=float(m),nonlinear_cont=float(c))
        points=sorted(data.items())
        series=(('Nonlinear residuals','global_rtol', [('nonlinear_mom','Momentum','#086784'),('nonlinear_cont','Continuity','#c65b20')]),
                ('Relative field changes','outer_rtol',[('flow_change','Flow','#086784'),('k_change','k','#c65b20'),('tau_change','τ','#7051a4')]))
        for ax,(title,tol,lines) in zip(self.axes,series):
            ax.clear()
            ax.set_yscale('log')
            ax.grid(True,alpha=.24)
            ax.set_title(title,loc='left',fontweight='bold',fontsize=12,pad=10)
            for k,name,color in lines:
                pairs=[(i,r[k]) for i,r in points if finite(r.get(k)) and r[k]>=0]
                if not pairs: continue
                z,val=pairs[-1]
                ax.plot([i for i,v in pairs],[max(1e-30,v) for i,v in pairs],color=color,lw=1.8,
                        marker='.' if len(pairs)<35 else None,label=f'{name}  {labelval(val)}  (it {z:,})')
            target=self.cfg.get(tol)
            if target and target>0:
                ax.axhline(target,color='#54606d',ls='--',lw=1.3,label=f'Target  {target:.1e}')
            if ax.lines: ax.legend(loc='best',fontsize=9,framealpha=.92)
        self.axes[-1].set_xlabel('Outer iteration')
        self.canvas.draw_idle()

    def update_view(self):
        try:
            self.refresh()
        except (OSError,ValueError,TypeError,KeyError,IndexError) as exc:
            self.info.setText('Waiting for the next complete update. '+str(exc)[:160])

    def refresh(self):
        run=self.run_dir
        hsig=file_stamp(run/'history.json')
        if hsig and hsig!=self.hsig:
            self.rows=read(run/'history.json')
            self.hsig=hsig
        log=tail(run/'run.log')
        result=read(run/'result.json') if (run/'result.json').is_file() else {}
        amg=re.findall(r'AMG it=(\d+).*?PCG=(\d+).*?prod_s=([.0-9eE+-]+)',log)
        extra=re.findall(r'RESIDUAL it=(\d+) mom=([.0-9eE+-]+) cont=([.0-9eE+-]+) ',log)
        sig=(hsig,extra[-1] if extra else None)
        if sig!=self.gsig:
            self.draw(self.rows,extra)
            self.gsig=sig
        latest=max(int(amg[-1][0]) if amg else 0,self.rows[-1]['it'] if self.rows else 0,
                   int(result.get('steps',0)),self.report.step or 0,int(extra[-1][0]) if extra else 0)
        if result and result.get('steps')==latest:
            status='Converged' if result.get('converged') else 'Finished without convergence'
            if result.get('residual_audit_ok') is False: status+='  •  Check residual audit'
        elif 'Traceback (most recent call last)' in log or (run/'failure.json').exists():
            status='Solver error  •  Check run.log'
        else:
            status='Following' if latest else 'Waiting for the first iteration'
            stamps=[(run/f).stat().st_mtime for f in ('run.log','history.json') if (run/f).exists()]
            if stamps and time.time()-max(stamps)>90: status='No recent updates  •  Check solver terminal'
        suffix=f'    •    PCG {amg[-1][1]}    •    {float(amg[-1][2])*1000:.0f} ms/step' if amg and int(amg[-1][0])==latest else ''
        self.progress.setText(f'PERF13    •    {status}    •    Iteration {latest:,} / {self.cfg["outer_maxiter"]:,}'+suffix)
        if self.report.step is None:
            self.summary.setText(self.report.status.text() or 'Waiting for the checkpoint reader…')
        elif self.signal!=(self.report.step,self.report.last):
            step=self.report.step
            for p in (run/'benchmark_live').glob(f'it_{step:06d}_*/snapshot.json'):
                if read(p).get('revision')!=self.report.last: continue
                info=read(p.with_name('summary.json'))
                r=info['estimates'][0]
                self.summary.setText(f"Floor shear at iteration {step:,}    •    Midspan error {error(r['error_pct'])}    •    Full-width error {error(r['span_error_pct'])}    •    Mean floor y⁺ {info['reported_centroid_yplus']:.1f}")
                self.signal=(step,self.report.last)
                break
        self.info.setText(f'{run}\n{self.report.status.text()}    •    Closing this window leaves the solver running.')

    def closeEvent(self,event):
        self.timer.stop()
        self.report.shutdown()
        super().closeEvent(event)

if __name__=='__main__':
    run,cfg=select_run(sys.argv[1] if len(sys.argv)>1 else None)
    print('Monitoring',run,flush=True)
    app=QApplication([sys.argv[0]])
    window=Monitor(run,cfg)
    window.show()
    sys.exit(app.exec())
PY
