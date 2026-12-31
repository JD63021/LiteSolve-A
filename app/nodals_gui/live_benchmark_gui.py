# SPDX-License-Identifier: GPL-3.0-or-later
"""Non-modal checkpoint viewer. The reader and the solver have separate lifetimes."""
import json
from pathlib import Path

from PySide6.QtCore import QProcess,QProcessEnvironment,QTimer,Qt
from PySide6.QtWidgets import (QApplication,QCheckBox,QDialog,QHBoxLayout,QLabel,
                               QPushButton,QTabWidget,QVBoxLayout)
from .live_benchmark import revision
from .unified_benchmark import LAMINAR_ID,PIPE_500D_ID
from .unified_core import read
from .unified_gui import ROOT
from .unified_sudo import SUDO_ID
from .unified_choi import CHOI_ID
from .unified_ahmed import AHMED_ID
from .unified_step import STEP_IDS,SLIP_ID


class LiveBenchmark(QDialog):
    def __init__(self,workspace,run=None):
        super().__init__(workspace)
        self.workspace=workspace
        self.run=Path(run).resolve() if run else None
        self.kind=workspace.benchmark_id
        self.python=workspace.solver_python.text()
        self.setWindowTitle('Hagen–Poiseuille • pressure and velocity' if self.kind==LAMINAR_ID else '3H slip step • reattachment length' if self.kind==SLIP_ID else 'Vogel–Eaton • reattachment length' if self.kind in STEP_IDS else 'Ahmed body • drag and lift' if self.kind==AHMED_ID else 'Live Choi / Azore CFD' if self.kind==CHOI_ID else 'Live Sudo / Kim comparison' if self.kind==SUDO_ID else 'Live Moody comparison')
        if self.kind==PIPE_500D_ID:self.setWindowTitle('500D pipe • Live pressure drop vs Moody')
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(1320,820)
        self.box=QVBoxLayout(self)
        top=QHBoxLayout()
        self.box.addLayout(top)
        self.follow=QCheckBox('Follow new checkpoints')
        self.follow.setChecked(True)
        top.addWidget(self.follow)
        self.refresh=QPushButton('Refresh now')
        top.addWidget(self.refresh)
        top.addStretch(1)
        close=QPushButton('Close viewer')
        top.addWidget(close)
        close.clicked.connect(self.close)
        self.status=QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.box.addWidget(self.status)
        self.location=QLabel()
        self.location.setTextFormat(Qt.TextFormat.PlainText)
        self.location.setWordWrap(True)
        self.location.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.box.addWidget(self.location)
        self.empty=QLabel('The solver can continue while this window is open.')
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.box.addWidget(self.empty,1)
        self.panel=None
        self.step=None
        self.last=None
        self.closed=False
        self.reader=QProcess(self)
        self.reader.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.reader.setWorkingDirectory(str(ROOT))
        env=QProcessEnvironment.systemEnvironment()
        for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
            env.insert(key,'1')
        env.insert('MPLBACKEND','Agg')
        self.reader.setProcessEnvironment(env)
        self.reader.finished.connect(self.done_reading)
        self.reader.errorOccurred.connect(self.read_error)
        self.timer=QTimer(self)
        self.timer.setInterval(2000)
        self.timer.timeout.connect(self.poll)
        self.refresh.clicked.connect(lambda:self.poll(True))
        self.follow.toggled.connect(lambda checked:self.poll() if checked else None)
        self.finished.connect(self.shutdown)
        QApplication.instance().aboutToQuit.connect(self.shutdown)
        self.timer.start()
        QTimer.singleShot(0,self.poll)

    def poll(self,force=False):
        if self.closed or (not force and not self.follow.isChecked()):
            return
        if self.reader.state()!=QProcess.ProcessState.NotRunning:
            return
        if self.run is None:
            if self.workspace.run_dir:
                self.run=Path(self.workspace.run_dir).resolve()
            elif self.workspace.active=='solve':
                self.status.setText('Waiting for the solver to create the run folder…')
                return
            else:
                self.status.setText('No run folder was created. Check the solver log.')
                self.timer.stop()
                return
        try:
            if self.kind==PIPE_500D_ID:
                self.location.setText(self.run.name)
                self.location.setToolTip(str(self.run))
            else:self.location.setText(str(self.run))
            if not (self.run/'case.json').exists():
                self.status.setText('Waiting for case.json in the selected run folder…')
                return
            cfg=read(self.run/'case.json')
            if cfg.get('benchmark_spec',{}).get('id')!=self.kind:
                self.status.setText('This folder belongs to a different case. Select the matching benchmark run.')
                self.follow.setChecked(False)
                return
            sig=revision(self.run)
            if not sig[0]:
                n=cfg.get('checkpoint_every',50)
                cadence=f'Every {n} iterations.' if n else 'Periodic saves are disabled.'
                self.status.setText('Waiting for the first completed checkpoint. '+cadence)
                return
            if not force and sig==self.last:
                return
            self.last=sig
            self.refresh.setEnabled(False)
            previous='' if self.step is None else f' Showing iteration {self.step:,} until the report is ready.'
            self.status.setText('Reading the latest saved checkpoint…'+previous)
            self.reader.start(self.python,['-u','-m','nodals_gui.live_benchmark',str(self.run),self.kind])
        except (ValueError,OSError,AttributeError) as exc:
            self.status.setText('Cannot read the run folder. '+str(exc))

    def read_error(self,error):
        if not self.closed and error==QProcess.ProcessError.FailedToStart:
            self.refresh.setEnabled(True)
            self.status.setText('Could not start the report reader. '+self.reader.errorString())

    def done_reading(self,code,*_):
        if self.closed:return
        self.refresh.setEnabled(True)
        log=bytes(self.reader.readAllStandardOutput()).decode(errors='replace')
        try:
            msg=next((s for s in reversed(log.splitlines()) if s.startswith('LIVE_BENCHMARK ')),None)
            if code!=0 or not msg:
                raise RuntimeError(log.strip().splitlines()[-1] if log.strip() else 'Reader stopped')
            ticket=json.loads(msg.split(' ',1)[1])
            folder=self.run/'benchmark_live'/ticket['folder']
            if ticket['kind']!=self.kind or read(folder/'snapshot.json')!=ticket:
                raise ValueError('Inconsistent checkpoint report')
            bend=self.kind in (SUDO_ID,CHOI_ID)
            data=read(folder/('summary.json' if bend or self.kind in (LAMINAR_ID,AHMED_ID,*STEP_IDS) else 'moody_sections.json'))
            if data['checkpoint_step']!=ticket['step'] or data['benchmark']['id']!=self.kind:
                raise ValueError('Wrong iteration or benchmark in report')
            from .unified_benchmark_gui import SudoDialog,MoodyDialog,ChoiDialog
            from .ahmed_gui import AhmedPanel
            from .step_gui import StepPanel
            from .poiseuille_gui import PipePanel
            panel=(PipePanel if self.kind==LAMINAR_ID else StepPanel if self.kind in STEP_IDS else AhmedPanel if self.kind==AHMED_ID else ChoiDialog if self.kind==CHOI_ID else SudoDialog if bend else MoodyDialog)(self,data,folder,embedded=True)
            if self.panel:
                if bend or self.kind==LAMINAR_ID or self.kind in STEP_IDS:
                    panel.findChild(QTabWidget).setCurrentIndex(self.panel.findChild(QTabWidget).currentIndex())
                self.box.removeWidget(self.panel)
                self.panel.hide()
                self.panel.deleteLater()
            self.empty.hide()
            self.panel=panel
            self.box.addWidget(panel,1)
            panel.show()
            self.step=ticket['step']
            self.last=ticket['revision']
            status=('Converged' if data['converged'] else 'Finished without convergence') if ticket['final'] else 'Interim results'
            self.status.setText(f'{status}   •   Saved iteration {self.step:,}')
        except Exception as exc:
            prev=f' Still showing iteration {self.step:,}.' if self.step is not None else ''
            self.status.setText('Checkpoint report unavailable. '+str(exc)[:350]+prev)

    def shutdown(self,*_):
        if self.closed:return
        self.closed=True
        self.timer.stop()
        if self.reader.state()!=QProcess.ProcessState.NotRunning:
            # Only the separate CPU reader. Never touch the main process or its stop token.
            self.reader.terminate()
            if not self.reader.waitForFinished(500):
                self.reader.kill()
                self.reader.waitForFinished(500)
