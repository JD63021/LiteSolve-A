# SPDX-License-Identifier: GPL-3.0-or-later
from PySide6.QtCore import QSettings,Qt
from PySide6.QtWidgets import QApplication,QWidget,QVBoxLayout,QHBoxLayout,QScrollArea,QStackedWidget,QPushButton,QLabel,QComboBox,QMessageBox,QSpinBox,QFormLayout
from .readability import apply_font

class ModeWorkspace(QWidget):
    windows_native=False
    def __init__(self,parent=None):
        super().__init__(parent)
        self.settings=QSettings('MathBridge','LiteSolve-A-Unified')
        self.workspaces={}
        v=QVBoxLayout(self)
        row=QHBoxLayout()
        v.addLayout(row)
        self.home_btn=QPushButton('← Workflow selection')
        self.home_btn.clicked.connect(self.home)
        row.addWidget(self.home_btn)
        if self.windows_native:
            from .windows_workspace import StatusLine
            self.benchmark_title=StatusLine()
            self.benchmark_title.setProperty('font_scale',1.08)
            row.addWidget(self.benchmark_title,1)
            v.setContentsMargins(8,6,8,6)
        else:
            row.addStretch()
        row.addWidget(QLabel('Text size [pt]'))
        self.size=QComboBox()
        # Use a new setting so an old forced minimum or default does not stick.
        self.font_key='windows_ui_font_pt' if self.windows_native else 'ui_font_pt'
        self.default_pt=10 if self.windows_native else 17
        choices=range(8,26) if self.windows_native else range(13,26,2)
        self.size.addItems([str(i) for i in choices])
        saved=str(self.settings.value(self.font_key,self.default_pt))
        self.size.setCurrentText(saved if self.size.findText(saved)>=0 else str(self.default_pt))
        row.addWidget(self.size)
        self.stack=QStackedWidget()
        v.addWidget(self.stack,1)
        panel=QWidget();scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(panel);l=QVBoxLayout(panel);l.setContentsMargins(35,35,35,35);l.addStretch(1);title=QLabel('LiteSolve-A');title.setAlignment(Qt.AlignmentFlag.AlignCenter);title.setProperty('font_scale',2.);l.addWidget(title);sub=QLabel('NodalS-lite  •  Generalized CFD');sub.setAlignment(Qt.AlignmentFlag.AlignCenter);l.addWidget(sub)
        if self.windows_native:
            sub.setText('Steady k–τ SST RANS   •   CPU MPI and NVIDIA GPU')
            workflows=[
                ('guided','Stepwise','Start with a cylinder, a CAD solid or a named mesh. Follow six steps to solve your case.'),
                ('expert','Expert','Set up your own case in six tabs. Review the solver settings and edit the case file.'),
                ('family/rans','RANS benchmarks','Compare the pipe, bends, Ahmed body and backward-facing steps with reference data.')]
        else:
            workflows=[('guided','Stepwise / Guided','Geometry → physics → boundary groups → mesh → review → solve.'),('expert','Expert','All validated steady and transient solver options in editable tabs.'),('benchmarking','Benchmarking','Choose RANS or laminar flow, generate a mesh and compare the solution with reference data.'),('adaptive','Adaptive','Retained original wall-layer and bulk-refinement workspace. Unified adaptation comes later.')]
        for mode,title,desc in workflows:
            b=QPushButton(title);b.setMinimumHeight(65);b.setProperty('font_scale',1.15);b.clicked.connect(lambda _,m=mode:self.open_mode(m));l.addWidget(b);w=QLabel(desc);w.setWordWrap(True);w.setAlignment(Qt.AlignmentFlag.AlignCenter);l.addWidget(w);l.addSpacing(12)
        l.addStretch(2);self.stack.addWidget(scroll);self.size.currentTextChanged.connect(self.change_size);self.change_size(self.size.currentText());self.home()
    def benchmark_menu(self,family=None):
        from .unified_benchmark import RANS_BENCHMARKS,LAMINAR_BENCHMARKS
        menus={'rans':RANS_BENCHMARKS,'laminar':LAMINAR_BENCHMARKS}
        families={
            'rans':dict(title='RANS benchmarks',description='Choose GPU or multicore CPU MPI for the pipe, Sudo and Choi bends, Ahmed body and two backward-facing steps.'),
            'laminar':dict(title='Laminar benchmarks',description='Hagen–Poiseuille pipe, MMS refinement study and Schäfer–Turek 3D cylinder at Re 20.')}
        items=menus[family] if family else families
        panel=QWidget()
        scroll=QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        layout=QVBoxLayout(panel)
        if self.windows_native:
            layout.setContentsMargins(22,12,22,12)
        else:
            layout.setContentsMargins(40,30,40,30)
        layout.addStretch()
        if family and not self.windows_native:
            back=QPushButton('← Benchmarking')
            back.clicked.connect(lambda:self.open_mode('benchmarking'))
            layout.addWidget(back)
        title=QLabel(families[family]['title'] if family else 'Choose a benchmark family')
        if self.windows_native:
            title.setText('LiteSolve-A   •   RANS benchmarks')
        title.setProperty('font_scale',1.5)
        layout.addWidget(title)
        if family=='rans':
            from cpu_mpi.settings import physical_cores
            form=QFormLayout()
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            self.rans_solver=QComboBox()
            self.rans_solver.addItem('Keep individual case settings','case')
            self.rans_solver.addItem('CPU MPI SIMPLE • index16','mpi_simple')
            self.rans_solver.addItem('GPU PERF13 SIMPLE','perf13_simple')
            self.rans_solver.addItem('GPU PERF10 SIMPLE','resident_simple')
            if self.windows_native:
                self.rans_solver.addItem('GPU PERF10 FGMRES + SIMPLE','resident_coupled')
            self.rans_cores=QSpinBox()
            self.rans_cores.setRange(1,physical_cores())
            self.rans_cores.setValue(min(16,self.rans_cores.maximum()))
            self.rans_cores.setEnabled(False)
            self.rans_solver.currentIndexChanged.connect(
                lambda *_:self.rans_cores.setEnabled(self.rans_solver.currentData()=='mpi_simple'))
            form.addRow('Solver when opening a case',self.rans_solver)
            form.addRow('CPU cores (MPI)',self.rans_cores)
            from .mpi_settings_gui import NumericalPanel
            self.rans_numerics=NumericalPanel()
            form.addRow(self.rans_numerics)
            form.setRowVisible(self.rans_numerics,False)
            self.rans_solver.currentIndexChanged.connect(
                lambda *_: form.setRowVisible(self.rans_numerics,self.rans_solver.currentData()=='mpi_simple'))
            if self.windows_native:
                self.rans_solver.setCurrentIndex(self.rans_solver.findData('mpi_simple'))
            layout.addLayout(form)
            info=QLabel('These settings apply when you open a case. You can adjust them in Physics & solver before preparing the case.')
            info.setWordWrap(True)
            layout.addWidget(info)
            layout.addSpacing(16)
        for key,item in items.items():
            button=QPushButton(item['title'])
            button.setMinimumHeight(34 if self.windows_native else 64)
            button.clicked.connect(lambda _,k=key:self.open_mode(('benchmark/' if family else 'family/')+k))
            layout.addWidget(button)
            info=QLabel(item['description'])
            info.setWordWrap(True)
            layout.addWidget(info)
            layout.addSpacing(8 if self.windows_native else 24)
        layout.addStretch()
        return scroll

    def change_size(self,text):
        try:size=int(text)
        except ValueError:size=self.default_pt
        self.settings.setValue(self.font_key,size)
        apply_font(QApplication.instance(),self,size)
    def busy(self):return any(w.busy() for w in self.workspaces.values() if hasattr(w,'busy'))
    def home(self):
        if self.busy():QMessageBox.information(self,'Job active','Stop or finish the current job before switching workflows.');return
        self.stack.setCurrentIndex(0);self.home_btn.hide()
    def open_mode(self,mode):
        if self.busy():return
        try:
            if mode not in self.workspaces:
                if mode=='adaptive':
                    from .adaptive_gui import AdaptiveWorkspace
                    w=AdaptiveWorkspace(self)
                elif mode=='benchmarking':
                    w=self.benchmark_menu()
                elif mode.startswith('family/'):
                    w=self.benchmark_menu(mode.split('/',1)[1])
                elif mode.startswith('benchmark/'):
                    from .unified_benchmark_gui import BenchmarkWorkspace
                    from .unified_benchmark import AHMED_ID,STEP_IDS,CYLINDER_ID,LAMINAR_ID,MMS_ID
                    key=mode.split('/',1)[1]
                    if key==MMS_ID:
                        from .pipe_mms_gui import MMSWorkspace
                        w=MMSWorkspace(self)
                    elif key==CYLINDER_ID:
                        from .schaefer_gui import CylinderWorkspace
                        w=CylinderWorkspace(self)
                    elif key==LAMINAR_ID:
                        from .poiseuille_gui import PipeWorkspace
                        w=PipeWorkspace(self)
                    elif key in STEP_IDS:
                        from .step_gui import StepWorkspace
                        w=StepWorkspace(self,key)
                    elif key==AHMED_ID:
                        from .ahmed_gui import AhmedWorkspace
                        w=AhmedWorkspace(self)
                    else:w=BenchmarkWorkspace(self,key)
                elif self.windows_native:
                    from .windows_general import GeneralWorkspace
                    w=GeneralWorkspace(self,expert=mode=='expert')
                else:
                    from .unified_gui import UnifiedWorkspace
                    w=UnifiedWorkspace(self,expert=mode=='expert')
                if self.windows_native and hasattr(w,'mpi_cores'):
                    from .windows_workspace import configure_window
                    configure_window(w)
                self.workspaces[mode]=w;self.stack.addWidget(w)
            w=self.workspaces[mode]
            if mode.startswith('benchmark/') and hasattr(w,'mpi_cores') and hasattr(self,'rans_solver'):
                choice=self.rans_solver.currentData()
                if choice!='case':
                    old=(w.mode.currentData(),w.mpi_cores.value(),w.backend.currentData())
                    w.mode.setCurrentIndex(w.mode.findData(choice))
                    if choice=='mpi_simple':
                        w.mpi_cores.setValue(self.rans_cores.value())
                        # Keep local edits on return unless the menu defaults changed.
                        preset=self.rans_numerics.options()
                        if getattr(w,'mpi_menu_preset',None)!=preset:
                            w.mpi_panel.set_options(preset)
                            w.mpi_menu_preset=preset
                    else:
                        w.backend.setCurrentIndex(w.backend.findData('gpu'))
                    if w.prepared_key and old!=(w.mode.currentData(),w.mpi_cores.value(),w.backend.currentData()):
                        w.status.setText('Solver selection changed. Prepare the case again before running.')
            self.stack.setCurrentWidget(w);self.home_btn.show();self.change_size(self.size.currentText())
            self.layout().activate()
        except Exception as e:
            import traceback;traceback.print_exc();QMessageBox.critical(self,'Workflow could not open',str(e))
    def closeEvent(self,event):
        if self.busy():QMessageBox.warning(self,'Job active','Stop or finish the current job before closing.');event.ignore()
        else:event.accept()
