"""Seven-step CPU wizard. Existing Expert Workspace remains independent."""
import codecs
import json
import os
import shutil
import sys
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, QSettings, QTimer, Qt
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGridLayout,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea, QSplitter, QStackedWidget, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget, QAbstractItemView,
)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from . import core, preprocess, guided_core, backend_controls, pipe_demo, traction
from .geometry import FaceView, Geometry
from .workspace import Results
from .readability import apply_font, scroll_plot


STEPS = ('CAD', 'Mesh', 'Physics', 'Boundary conditions', 'Solver settings', 'Run', 'Results')


def label(text):
    w = QLabel(text)
    w.setWordWrap(True)
    return w


def button(text, action, layout):
    w = QPushButton(text)
    w.clicked.connect(action)
    layout.addWidget(w)
    return w


def table(headers):
    w = QTableWidget(0, len(headers))
    w.setHorizontalHeaderLabels(headers)
    w.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    w.horizontalHeader().setStretchLastSection(True)
    w.setMinimumHeight(190)
    return w


def readonly(value):
    w = QTableWidgetItem(str(value))
    w.setFlags(w.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return w


class GuidedWorkspace(QWidget):
    # Reuse the advanced face/group and BC editor contracts, not its page layout.
    assignments = Geometry.assignments
    read_patches = Geometry.read_patches
    sync_patches = Geometry.sync_patches
    select_face = Geometry.select_face
    highlight = Geometry.highlight
    assign = Geometry.assign
    apply_preset = Geometry.apply_preset

    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = QSettings('MathBridge', 'LiteSolve-NodalS')
        self.metadata = self.scan_step = self.project = self.setup = self.run = None
        self.mesh_signature = self.active_cfg = self.stop_token = None
        self.job = None
        self.stop_requested = self.run_finished = self.cooperative = self.force_requested = False
        self.signature = None
        self.decoder = None
        self.pending = ''
        self.log_file = None
        self.scan_dir = tempfile.TemporaryDirectory(prefix='nodals-guided-cad-')
        outer = QVBoxLayout(self)
        self.trail = label('')
        outer.addWidget(self.trail)
        self.stack = QStackedWidget()
        outer.addWidget(self.stack, 1)
        self.status = label('Select a STEP file or use the supplied demo duct.')
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        outer.addWidget(self.status)
        nav = QHBoxLayout()
        outer.addLayout(nav)
        self.back = button('← Back', self.previous, nav)
        nav.addStretch()
        self.next = button('Next →', self.advance, nav)
        self.fields = {}
        self.cad_page()
        self.mesh_page()
        self.physics_page()
        self.boundary_page()
        self.settings_page()
        self.run_page()
        self.results_page()
        self.model_changed()
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.read_output)
        self.proc.finished.connect(self.finished)
        self.proc.errorOccurred.connect(self.error)
        self.timer = QTimer(self)
        self.timer.setInterval(1500)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.go(0)

    def page(self, title, intro):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        panel = QWidget()
        v = QVBoxLayout(panel)
        heading = label(title)
        heading.setStyleSheet('color: #2478ad;')
        heading.setProperty('font_scale', 1.3)
        v.addWidget(heading)
        v.addWidget(label(intro))
        scroll.setWidget(panel)
        self.stack.addWidget(scroll)
        return v

    def path(self, form, title, default='', folder=False, filter='All files (*)', key=None):
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        edit = QLineEdit(str(self.settings.value(key, default)) if key else default)
        h.addWidget(edit, 1)
        def choose():
            path = (QFileDialog.getExistingDirectory(self, title, edit.text()) if folder
                    else QFileDialog.getOpenFileName(self, title, edit.text(), filter)[0])
            if path:
                edit.setText(path)
        button('Browse…', choose, h)
        form.addRow(title, row)
        if key:
            edit.textChanged.connect(lambda value: self.settings.setValue(key, value))
        return edit

    def form(self, layout):
        f = QFormLayout()
        f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        layout.addLayout(f)
        return f

    def field(self, form, key, title, value):
        edit = QLineEdit(value)
        self.fields[key] = edit
        form.addRow(title, edit)
        return edit

    def cad_page(self):
        v = self.page('Load the fluid geometry',
                      'Choose a STEP file containing one closed fluid volume. Dimensions are converted to metres.')
        f = self.form(v)
        self.step = self.path(f, 'Fluid STEP', filter='STEP (*.step *.stp *.STEP *.STP)')
        self.step.textChanged.connect(self.invalidate_cad)
        h = QHBoxLayout()
        v.addLayout(h)
        self.demo_btn = button('Use demo duct', self.demo, h)
        self.pipe_btn = button('Use structured Re10k pipe', self.demo_pipe, h)
        self.scan_btn = button('Load CAD', self.scan, h)
        self.cad_note = label('No CAD loaded.')
        v.addWidget(self.cad_note)
        self.cad_view = FaceView(lambda tag: self.cad_note.setText(f'Selected CAD surface {tag}'))
        self.cad_view.setMinimumHeight(300)
        v.addWidget(self.cad_view, 1)

    def mesh_page(self):
        v = self.page('Generate the volume mesh',
                      'Set a global tetrahedron size. Optional local sizes apply to CAD faces; zero uses the global size.')
        f = self.form(v)
        self.dest = self.path(f, 'Project parent', str(Path.home()/'NodalS_projects'), folder=True)
        self.field(f, 'h', 'Global mesh size [m]', '0.005')
        self.fields['h'].textChanged.connect(self.mesh_changed)
        self.local = table(['Surface ID', 'Area [m²]', 'Local size [m]'])
        self.local.itemChanged.connect(self.mesh_changed)
        self.refine = QCheckBox('Edit local face sizes')
        v.addWidget(self.refine)
        v.addWidget(self.local)
        self.local.hide()
        self.refine.toggled.connect(self.local.setVisible)
        self.mesh_btn = button('Generate tetrahedral mesh', self.generate_mesh, v)
        self.mesh_note = label('No volume mesh generated.')
        v.addWidget(self.mesh_note)
        self.mesh_tabs = QTabWidget()
        v.addWidget(self.mesh_tabs, 1)
        self.mesh_view = Results(controls='mesh')
        self.mesh_view.setMinimumHeight(320)
        self.mesh_tabs.addTab(self.mesh_view, 'Mesh preview')
        self.mesh_log = QPlainTextEdit()
        self.mesh_log.setReadOnly(True)
        self.mesh_log.setMaximumBlockCount(5000)
        self.mesh_tabs.addTab(self.mesh_log, 'Meshing log')

    def physics_page(self):
        v = self.page('Select the flow physics',
                      'For a first simulation, use steady incompressible laminar flow.')
        f = self.form(v)
        self.backend = QComboBox()
        self.backend.addItem('CPU — OpenMP', 'cpu')
        self.backend.addItem('GPU — CUDA (experimental named SST)', 'gpu')
        f.addRow('Computational backend', self.backend)
        self.model = QComboBox()
        self.model.addItem('Laminar flow', 'laminar')
        self.model.addItem('Turbulent flow — k–τ SST', 'ktau_sst')
        f.addRow('Flow model', self.model)
        self.field(f, 'density', 'Density [kg/m³]', '1.0')
        self.field(f, 'nu', 'Kinematic viscosity [m²/s]', '1e-5')
        self.rans_panel = QWidget()
        v.addWidget(self.rans_panel)
        r = QFormLayout(self.rans_panel)
        r.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.sampling = QComboBox()
        self.sampling.addItems(['adaptive', 'centroid'])
        r.addRow('Wall sampling', self.sampling)
        self.preset = QComboBox()
        self.preset.addItems(['Narrow 30–100 / 100', 'Wide 30–300 / 300', 'Custom'])
        r.addRow('RANS preset', self.preset)
        for key, caption, value in (
                ('low', 'Spalding lower y+', '30'), ('high', 'Spalding upper y+', '100'),
                ('tau', 'Turbulence target y+', '100'), ('ray_max', 'Max wall ray [m]', '0.05')):
            self.field(r, key, caption, value)
        self.preset.currentIndexChanged.connect(self.apply_preset)
        self.model.currentIndexChanged.connect(self.model_changed)
        self.backend.currentIndexChanged.connect(self.backend_changed)
        self.sampling.currentIndexChanged.connect(self.update_controls)
        self.rans_panel.hide()
        v.addStretch()

    def boundary_page(self):
        v = self.page('Assign the boundary conditions',
                      'Select faces in the CAD view or table. Group them by name, then specify the physical condition for each group.')
        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        l = QVBoxLayout(left)
        self.faces = table(['Surface ID', 'Type', 'Area [m²] / centre [m]', 'Patch name'])
        self.faces.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.faces.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        l.addWidget(self.faces)
        h = QHBoxLayout()
        l.addLayout(h)
        self.group = QLineEdit('wall')
        h.addWidget(self.group, 1)
        button('Assign selected faces', self.assign, h)
        button('Assign demo ports', self.demo_ports, l)
        split.addWidget(left)
        self.preview = FaceView(self.select_face)
        split.addWidget(self.preview)
        split.setSizes([650, 500])
        split.setMinimumHeight(280)
        v.addWidget(split, 1)
        self.faces.itemSelectionChanged.connect(self.highlight)
        button('Update patch table', self.sync_patches, v)
        self.patches = table(['Name', 'Type', 'Ux, Uy, Uz [m/s]', 'k [m²/s²]', 'omega [1/s]',
                              'p [Pa]', 'Monitor force', 'Local h [m]', 'Faces'])
        self.patches.setMinimumHeight(220)
        v.addWidget(self.patches, 1)
        # Local refinement has moved to the mesh step.
        self.patches.setColumnHidden(7, True)
        self.patches.setColumnHidden(3, True)
        self.patches.setColumnHidden(4, True)
        self.faces.itemChanged.connect(self.face_changed)

    def settings_page(self):
        v = self.page('Set solver controls',
                      'Choose the iteration limit, convergence tolerances and how often to save results. The advanced workspace provides full JSON editing.')
        f = self.form(v)
        home = Path.home()
        default_root = str(home/'NodalS_LITE_GENERALIZED_CPU/turbulence/nodals_lite')
        self.root = self.path(f, 'NodalS solver folder', str(self.settings.value('root',default_root)), folder=True)
        self.root.textChanged.connect(lambda value: self.settings.setValue('gpu_root' if self.backend.currentData()=='gpu' else 'root',value))
        self.field(f,'gpu_device','CUDA device index','0')
        default_py = str(home/'miniconda3/bin/python') if (home/'miniconda3/bin/python').is_file() else sys.executable
        self.python = self.path(f, 'Solver Python', default_py, key='python')
        for key, title, default in (
                ('threads', 'OpenMP threads', '32'), ('iterations', 'Maximum SIMPLE iterations', '1200'),
                ('outer_rtol', 'Outer change tolerance', '1e-5'), ('global_rtol', 'Global residual tolerance', '0.01'),
                ('report_every', 'Report every N iterations', '10'),
                ('vtu_every', 'Save VTU every N iterations', '10'),
                ('checkpoint_every', 'Checkpoint every N iterations', '100')):
            self.field(f, key, title, default)
        v.addWidget(label('Linear solvers and advanced numerical controls'))
        v.addWidget(label('Momentum uses fixed MCGS sweeps on this route. Pressure uses PCG; k and τ/ω share BiCGStab controls. VMS remains invariant Bazilevs.'))
        self.advanced_form=self.form(v)
        self.amg_smoother=QComboBox();self.amg_smoother.addItems(['l1jacobi','jacobi']);self.advanced_form.addRow('Pressure AMG smoother',self.amg_smoother)
        self.precond=QComboBox();self.precond.addItems(['jacobi','mcfgs'])
        self.advanced_form.addRow('GPU scalar preconditioner',self.precond)
        self.precond.currentIndexChanged.connect(self.update_controls)
        for key,title,default,kind,scope in backend_controls.CONTROLS:
            self.field(self.advanced_form,key,title,default)
        self.archive=QCheckBox('Archive checkpoints for force postprocessing (uses extra disk space)')
        self.archive.setChecked(True);v.addWidget(self.archive)
        self.setup_log = QPlainTextEdit()
        self.setup_log.setReadOnly(True)
        self.setup_log.setMinimumHeight(120)
        v.addWidget(self.setup_log, 1)
        v.addWidget(label('Next validates the boundary conditions and prepares the solver case from the existing mesh.'))

    def run_page(self):
        v = self.page('Run the simulation',
                      'Monitor the live convergence and solver output. Stop simulation requests a safe iteration-boundary stop when supported. Otherwise it interrupts the solver; completed saved snapshots remain available.')
        self.summary = label('')
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.summary)
        h = QHBoxLayout()
        v.addLayout(h)
        self.run_btn = button('Run simulation', self.start_run, h)
        self.stop_btn = button('Stop simulation', self.stop_run, h)
        self.stop_btn.setEnabled(False)
        self.run_tabs = QTabWidget()
        v.addWidget(self.run_tabs, 1)
        panel = QWidget()
        p = QVBoxLayout(panel)
        self.patch = QComboBox()
        self.patch.addItem('All patches')
        self.patch.currentIndexChanged.connect(self.redraw)
        p.addWidget(self.patch)
        self.fig = Figure(figsize=(10, 8))
        self.canvas = FigureCanvasQTAgg(self.fig)
        p.addWidget(NavigationToolbar2QT(self.canvas, panel))
        p.addWidget(scroll_plot(self.canvas, 1050, 1020), 1)
        self.run_tabs.addTab(panel, 'Convergence')
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(15000)
        self.run_tabs.addTab(self.log, 'Solver log')

    def results_page(self):
        v = self.page('Postprocess the results',
                      'Inspect the last complete saved solution in LiteSolve or open the same VTU in ParaView.')
        self.result_note = label('No saved solution yet.')
        v.addWidget(self.result_note)
        h = QHBoxLayout()
        v.addLayout(h)
        self.view_btn = button('View solution in LiteSolve', self.view_result, h)
        self.pv_btn = button('Open solution in ParaView', self.open_paraview, h)
        self.result_selector=QComboBox();v.addWidget(label('Saved solution VTU'));v.addWidget(self.result_selector)
        self.result_selector.currentIndexChanged.connect(self.select_vtu)
        self.results = Results(controls='solution')
        self.results.setMinimumHeight(340)
        self.result_tabs=QTabWidget();v.addWidget(self.result_tabs,1)
        self.result_tabs.addTab(self.results,'Visualization')
        force_panel=QWidget();fv=QVBoxLayout(force_panel);ff=self.form(fv)
        self.checkpoint_box=QComboBox();ff.addRow('Saved checkpoint',self.checkpoint_box)
        self.force_patch=QComboBox();ff.addRow('Boundary patch or CAD surface',self.force_patch)
        self.drag_axis=QComboBox();self.lift_axis=QComboBox()
        for box in (self.drag_axis,self.lift_axis):box.addItems(['+X','+Y','+Z','-X','-Y','-Z'])
        self.drag_axis.setCurrentText('+X');self.lift_axis.setCurrentText('+Y')
        ff.addRow('Drag direction',self.drag_axis);ff.addRow('Lift direction',self.lift_axis)
        self.force_ref_speed=QLineEdit('');self.force_ref_area=QLineEdit('')
        self.force_ref_speed.setPlaceholderText('Optional — for force coefficients');self.force_ref_area.setPlaceholderText('Optional — for force coefficients')
        ff.addRow('Reference speed [m/s]',self.force_ref_speed);ff.addRow('Reference area [m²]',self.force_ref_area)
        self.force_btn=button('Integrate traction',self.integrate_force,fv)
        self.force_report=QPlainTextEdit();self.force_report.setReadOnly(True);self.force_report.setMinimumHeight(300);fv.addWidget(self.force_report,1)
        self.result_tabs.addTab(force_panel,'Integrated traction / Moody')
        self.results.hide()
        self.result_path = None

    def busy(self):
        return self.job is not None or (hasattr(self, 'proc') and self.proc.state() != QProcess.ProcessState.NotRunning)

    def go(self, index):
        self.stack.setCurrentIndex(index)
        self.trail.setText(f'<b>Step {index+1} of {len(STEPS)} — {STEPS[index]}</b><br>' +
                           '  →  '.join(f'<b>{name}</b>' if j == index else name for j, name in enumerate(STEPS)))
        if index == 3 and self.metadata and not self.preview.actors:
            QTimer.singleShot(0, self.load_boundary_preview)
        if index == 6:
            self.find_results()
        self.navigation()

    def navigation(self):
        i = self.stack.currentIndex()
        idle = not self.busy()
        self.back.setEnabled(idle and i > 0)
        permitted = (i == 0 and self.metadata is not None or i == 1 and self.mesh_valid() or
                     i in (2, 3, 4) or i == 5 and self.run_finished)
        self.next.setEnabled(idle and permitted)
        self.next.setVisible(i != 6)
        self.next.setText('Prepare case →' if i == 4 else 'Postprocess results →' if i == 5 else 'Next →')
        self.run_btn.setEnabled(idle and self.setup is not None)
        self.stop_btn.setEnabled(self.job == 'run' and (not self.stop_requested or (self.cooperative and not self.force_requested)))
        self.stop_btn.setText('Force stop…' if self.stop_requested and self.cooperative else 'Stop simulation')
        for w in (self.scan_btn, self.demo_btn, self.pipe_btn, self.step, self.mesh_btn, self.fields['h'], self.local, self.dest):
            w.setEnabled(idle)

    def previous(self):
        if not self.busy():
            self.go(max(0, self.stack.currentIndex()-1))

    def advance(self):
        if self.busy():
            return
        i = self.stack.currentIndex()
        try:
            if i == 0:
                if not self.metadata or preprocess.digest(self.scan_step) != self.metadata['sha256']:
                    raise ValueError('Load the current STEP first.')
            elif i == 1:
                if not self.mesh_valid():
                    raise ValueError('Generate the volume mesh with the current sizes first.')
            elif i == 2:
                for key in ('density', 'nu'):
                    preprocess.positive(self.fields[key].text(), key)
            elif i == 3:
                self.validate_boundaries()
            elif i == 4:
                self.prepare_case()
                return
            elif i == 5 and not self.run_finished:
                raise ValueError('Run the simulation first.')
            self.go(i+1)
        except Exception as e:
            self.fail(e)

    def fail(self, e):
        self.status.setText(str(e))
        QMessageBox.warning(self, 'Guided Workflow', str(e))

    def invalidate_cad(self, *_):
        self.metadata = self.scan_step = self.project = self.setup = None
        self.mesh_signature = None
        self.run_finished = False
        self.cad_note.setText('CAD changed — load it again.')
        self.mesh_note.setText('No volume mesh generated for this CAD.')
        self.mesh_view.hide()
        self.clear_face_view(self.cad_view)
        self.clear_face_view(self.preview)
        self.navigation()

    @staticmethod
    def clear_face_view(view):
        if view.view is not None:
            view.renderer.RemoveAllViewProps()
            view.actors = {}
            if view.isVisible():
                view.view.GetRenderWindow().Render()

    def demo(self):
        self.step.setText(str(Path(__file__).resolve().parent/'examples'/'duct_200x40x40mm.step'))
        self.fields['h'].setText('0.006')
        self.backend.setCurrentIndex(0)
        self.model.setCurrentIndex(0)
        self.fields['nu'].setText('1e-5');self.fields['density'].setText('1.0')
        self.scan()

    def demo_pipe(self):
        self.step.setText(str(Path(__file__).resolve().parent/'examples'/pipe_demo.NAME))
        self.fields['h'].setText('0.02')
        self.backend.setCurrentIndex(1);self.model.setCurrentIndex(0)
        self.fields['nu'].setText(str(pipe_demo.NU));self.fields['density'].setText('1.0')
        self.sampling.setCurrentText('centroid')
        self.fields['threads'].setText('8');self.fields['iterations'].setText('1200');self.fields['checkpoint_every'].setText('100')
        self.fields['vtu_every'].setText('100');self.archive.setChecked(True)
        self.scan()

    def is_pipe(self):
        return self.scan_step == Path(__file__).resolve().parent/'examples'/pipe_demo.NAME

    def scan(self):
        try:
            if self.busy():
                return
            p = Path(self.step.text()).expanduser().resolve()
            if not p.is_file():
                raise ValueError('Select a STEP file.')
            self.invalidate_cad()
            self.scan_step = p
            self.launch('scan', 'scan', str(p), '--out', self.scan_dir.name)
        except Exception as e:
            self.fail(e)

    def populate_cad(self):
        self.local.blockSignals(True)
        self.faces.blockSignals(True)
        self.local.setRowCount(0)
        self.faces.setRowCount(0)
        self.patches.setRowCount(0)
        for i, s in enumerate(self.metadata['surfaces']):
            self.local.insertRow(i)
            self.faces.insertRow(i)
            for j, value in enumerate([s['tag'], f"{s['area']:.5g}"]):
                self.local.setItem(i, j, readonly(value))
            self.local.setItem(i, 2, QTableWidgetItem('0'))
            for j, value in enumerate([s['tag'], s['type'], f"{s['area']:.5g} / "+', '.join(f'{x:.5g}' for x in s['center'])]):
                self.faces.setItem(i, j, readonly(value))
            self.faces.setItem(i, 3, QTableWidgetItem('wall'))
        self.local.blockSignals(False)
        self.faces.blockSignals(False)
        self.sync_patches()
        self.cad_view.load(Path(self.scan_dir.name)/'preview.npz')
        b = self.metadata['bounds']
        self.cad_note.setText(f"{len(self.metadata['surfaces'])} surfaces | volume {self.metadata['volume_m3']:.6g} m³ | dimensions " +
                              ' × '.join(f'{b[i+3]-b[i]:.5g}' for i in range(3))+' m')
        if self.is_pipe() or self.scan_step == Path(__file__).resolve().parent/'examples'/'duct_200x40x40mm.step':
            self.demo_ports()
        self.mesh_btn.setText('Generate structured pipe (24,576 tets)' if self.is_pipe() else 'Generate tetrahedral mesh')
        self.refine.setEnabled(not self.is_pipe())
        self.fields['h'].setReadOnly(self.is_pipe())
        if self.is_pipe():self.mesh_note.setText('Structured benchmark: 4 radial rings, 64 axial intervals. Global/local sizes do not apply.')
        if self.is_pipe(): self.refine.setChecked(False)

    def load_boundary_preview(self):
        if self.stack.currentIndex() == 3 and self.metadata and not self.preview.actors:
            try:
                self.preview.load(Path(self.scan_dir.name)/'preview.npz')
                self.highlight()
            except Exception as e:
                self.fail(e)

    def demo_ports(self):
        try:
            if not self.metadata or (not self.is_pipe() and self.scan_step != Path(__file__).resolve().parent/'examples'/'duct_200x40x40mm.step'):
                raise ValueError('Demo ports are only available for the supplied demo STEP.')
            names=pipe_demo.port_names(self.metadata) if self.is_pipe() else None
            self.faces.blockSignals(True)
            for i, s in enumerate(self.metadata['surfaces']):
                x = s['center'][0]
                name = names[str(s['tag'])] if names else 'inlet' if abs(x) < 1e-8 else 'outlet' if abs(x-.2) < 1e-8 else 'wall'
                self.faces.item(i, 3).setText(name)
            self.faces.blockSignals(False)
            self.sync_patches()
            if names:
                for i in range(self.patches.rowCount()):
                    if self.patches.item(i,0).text()=='inlet':
                        self.patches.item(i,2).setText(f'0, 0, {pipe_demo.UB:.16g}')
                        self.patches.item(i,3).setText(str(pipe_demo.K))
                        self.patches.item(i,4).setText(str(pipe_demo.OMEGA))
        except Exception as e:
            self.fail(e)

    def mesh_values(self):
        local = {self.local.item(i, 0).text(): self.local.item(i, 2).text() for i in range(self.local.rowCount())}
        h, sizes = guided_core.mesh_sizes(self.metadata, self.fields['h'].text(), local)
        return h, sizes

    def mesh_valid(self):
        try:
            return bool(self.project and self.metadata and self.mesh_signature == self.mesh_values() and
                        (self.project/'geometry_report.json').is_file() and
                        preprocess.digest(self.scan_step) == self.metadata['sha256'])
        except (ValueError, OSError, TypeError, AttributeError):
            return False

    def mesh_changed(self, *_):
        if hasattr(self, 'mesh_note'):
            self.mesh_note.setText('Mesh size changed — generate again before continuing.')
            self.navigation()

    def generate_mesh(self):
        try:
            if not self.metadata:
                raise ValueError('Load the CAD first.')
            h, sizes = self.mesh_values()
            parent = Path(self.dest.text()).expanduser().resolve()
            parent.mkdir(parents=True, exist_ok=True)
            self.project = parent/('guided_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            self.project.mkdir()
            self.mesh_signature = (h, sizes)
            self.setup = None
            self.run_finished = False
            req = dict(step=str(self.scan_step), metadata=self.metadata, h=h, structured_pipe=self.is_pipe(),
                       local={k[5:]: v for k, v in sizes.items()})
            path = self.project/'mesh_request.json'
            path.write_text(json.dumps(req, indent=2))
            self.mesh_log.clear()
            self.mesh_tabs.setCurrentWidget(self.mesh_log)
            self.launch('mesh', 'geometry-mesh', str(path))
        except Exception as e:
            self.fail(e)

    def backend_changed(self,*_):
        backend=self.backend.currentData();old=self.model.currentData()
        self.model.blockSignals(True);self.model.clear()
        if backend=='cpu': self.model.addItem('Laminar flow','laminar')
        self.model.addItem('Turbulent flow — k–τ SST','ktau_sst')
        if backend=='gpu': self.model.addItem('Turbulent flow — k–ω SST','komega_sst')
        ix=self.model.findData(old);self.model.setCurrentIndex(max(0,ix));self.model.blockSignals(False)
        home=Path.home();default=home/('NodalS_LITE_GENERALIZED_GPU' if backend=='gpu' else 'NodalS_LITE_GENERALIZED_CPU')/'turbulence/nodals_lite'
        self.root.setText(str(self.settings.value('gpu_root' if backend=='gpu' else 'root',str(default))))
        self.amg_smoother.clear();self.amg_smoother.addItems(['l1jacobi','jacobi']+(['mcgs'] if backend=='gpu' else []))
        self.model_changed()

    def model_changed(self, *_):
        model=self.model.currentData();self.rans_panel.setVisible(model!='laminar')
        self.sync_patches()
        self.patches.setColumnHidden(3, model=='laminar');self.patches.setColumnHidden(4, model=='laminar')
        if hasattr(self,'advanced_form'):
            # Switching model selects its baseline; later edits remain editable.
            for key,value in {'pressure_rtol':'1e-6' if model=='laminar' else '0.001',
                              'simple_rtol':'1e-4' if model=='laminar' else '0.01',
                              'pressure_relaxation':'0.5' if model=='laminar' else '0.3',
                              'momentum_sweeps':'4' if self.backend.currentData()=='gpu' else '10'}.items(): self.fields[key].setText(value)
        self.update_controls()

    def update_controls(self,*_):
        if not hasattr(self,'advanced_form'):return
        backend=self.backend.currentData();model=self.model.currentData();sampling=self.sampling.currentText();pc=self.precond.currentText()
        self.fields['gpu_device'].setEnabled(backend=='gpu')
        self.advanced_form.setRowVisible(self.precond,backend=='gpu')
        for key,title,default,kind,scope in backend_controls.CONTROLS:
            self.advanced_form.setRowVisible(self.fields[key],backend_controls.active(scope,backend,model,sampling,pc))
        for key in ('low','high','tau','ray_max'):self.fields[key].setEnabled(sampling=='adaptive')
        self.preset.setEnabled(sampling=='adaptive')

    def face_changed(self, item):
        if item.column() == 3:
            self.sync_patches()

    def settings_values(self):
        settings = {k: v.text() for k, v in self.fields.items()}
        settings.update(model=self.model.currentData(), sampling=self.sampling.currentText(),backend=self.backend.currentData(), scalar_preconditioner=self.precond.currentText(),amg_smoother=self.amg_smoother.currentText(),archive_checkpoints=self.archive.isChecked())
        return settings

    def validate_boundaries(self):
        # Update the table after direct face name edits, but preserve values by name.
        if not self.mesh_valid():
            raise ValueError('CAD or mesh changed. Return to the mesh step.')
        self.sync_patches()
        _, bcs, _ = preprocess.patch_specs(self.metadata, self.assignments(), self.read_patches(),
                                           self.model.currentData(), self.mesh_signature[0])
        return bcs

    def prepare_case(self):
        bcs = self.validate_boundaries()
        root = Path(self.root.text()).expanduser().resolve()
        interpreter = self.python.text().strip()
        python = shutil.which(os.path.expanduser(interpreter)) if interpreter else None
        if not python:
            raise ValueError('Select an executable solver Python.')
        backend_controls.solver_path(root,self.backend.currentData())
        setup = self.project/('case_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        settings = self.settings_values()
        if settings['backend']=='gpu' and (not settings['gpu_device'].isdigit() or int(settings['gpu_device'])<0):raise ValueError('CUDA device must be a nonnegative integer')
        guided_core.case_config(settings, bcs, setup)
        setup.mkdir()
        self.setup = setup
        self.run_finished = False
        self.run = None
        self.result_path = None
        req = dict(source=str(self.project), settings=settings, assignments=self.assignments(),
                   patches=self.read_patches(), solver_root=str(root), solver_python=python)
        path = setup/'case_request.json'
        path.write_text(json.dumps(req, indent=2))
        self.setup_log.clear()
        self.launch('prepare', 'prepare-guided', str(path))

    def launch(self, job, *args):
        self.job = job
        self.status.setText({'scan':'Loading CAD…', 'mesh':'Generating the mesh…',
                             'prepare':'Validating mesh and preparing case…'}[job])
        self.proc.setProcessEnvironment(QProcessEnvironment.systemEnvironment())
        self.proc.setWorkingDirectory(str(Path(__file__).resolve().parent.parent))
        self.proc.setProgram(sys.executable)
        self.proc.setArguments(['-u', '-m', 'nodals_gui.mesh_worker', *args])
        self.navigation()
        self.proc.start()

    def read_output(self):
        raw = bytes(self.proc.readAllStandardOutput())
        if not raw:
            return
        if self.job == 'run':
            text = self.decoder.decode(raw)
            if self.log_file:
                with self.log_file.open('a', encoding='utf-8') as f:
                    f.write(text)
            self.pending += text
            lines = self.pending.split('\n')
            self.pending = lines.pop()
            for line in lines:
                self.handle_line(line.rstrip('\r'))
        else:
            target = self.setup_log if self.job == 'prepare' else self.mesh_log
            target.appendPlainText(raw.decode('utf-8', errors='replace'))

    def start_run(self):
        if self.busy():
            return
        try:
            case = self.setup/'model.case'
            req = core.read_json(self.setup/'case_request.json')
            self.active_root = Path(req['solver_root'])
            self.active_cfg = core.validate(self.active_root, case)
            program, args = core.command(self.active_root, req['solver_python'], case)
            self.run = None
            self.results.run = None
            self.results.hide()
            self.result_path = None
            self.run_finished = self.stop_requested = self.force_requested = False
            self.cooperative = backend_controls.cooperative_support(self.active_root,self.active_cfg)
            self.signature = None
            self.rows = []
            self.log.clear()
            self.fig.clear()
            self.canvas.draw_idle()
            self.patch.clear()
            self.patch.addItem('All patches')
            token_id = uuid.uuid4().hex
            self.stop_token = self.setup/('.stop_'+token_id)
            self.log_file = self.setup/('solver_'+token_id+'.log')
            self.decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
            self.pending = ''
            self.job = 'run'
            self.status.setText('Starting solver…')
            self.run_tabs.setCurrentIndex(0)
            env=QProcessEnvironment.systemEnvironment()
            if self.active_cfg['backend']=='gpu':
                env.insert('CUDA_VISIBLE_DEVICES',str(int(req['settings']['gpu_device'])))
                if not env.contains('NVCC'):
                    nvcc=shutil.which('nvcc') or next((str(p) for p in (Path('/usr/local/cuda/bin/nvcc'),Path('/usr/local/cuda-12.2/bin/nvcc')) if p.is_file()),None)
                    if nvcc:env.insert('NVCC',nvcc)
            self.proc.setProcessEnvironment(env)
            self.proc.setWorkingDirectory(str(self.active_root))
            self.proc.setProgram(sys.executable)
            self.proc.setArguments(['-u', str(Path(__file__).with_name('managed_run.py')),
                                    str(self.stop_token), *(['--cooperative'] if self.cooperative else []), program, *args])
            self.navigation()
            self.proc.start()
        except Exception as e:
            self.fail(e)

    def stop_run(self):
        if self.job != 'run':
            return
        if self.stop_requested:
            if self.cooperative and not self.force_requested and QMessageBox.question(
                    self, 'Force stop', 'Interrupt the solver now? The current iteration may be lost. Previously saved snapshots remain available.') == QMessageBox.StandardButton.Yes:
                try:
                    Path(str(self.stop_token)+'.force').touch()
                    self.force_requested = True
                    self.status.setText('Force stopping…')
                    self.navigation()
                except OSError as e:
                    self.fail(e)
            return
        try:
            self.stop_token.touch(exist_ok=True)
            self.stop_requested = True
            self.status.setText('Stop requested — saving after the current iteration.' if self.cooperative else 'Stopping simulation… waiting for the solver process group to exit.')
            self.navigation()
        except OSError as e:
            self.fail(e)

    def handle_line(self, line):
        self.log.appendPlainText(line)
        try:
            run = core.output_run(line, self.active_root, self.active_cfg)
            if run:
                self.run = run
                self.signature = None
                if not self.stop_requested:
                    self.status.setText('Running: '+run.name)
                self.refresh()
        except (ValueError, OSError) as e:
            self.log.appendPlainText('Output path error: '+str(e))

    def error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.job = None
            self.status.setText('Could not start process: '+self.proc.errorString())
            self.navigation()

    def finished(self, code, exit_status):
        job = self.job
        self.read_output()
        self.job = None
        try:
            if job == 'run':
                self.pending += self.decoder.decode(b'', final=True)
                if self.pending:
                    self.handle_line(self.pending)
                    self.pending = ''
                self.refresh()
                self.run_finished = True
                saved_stop = converged = False
                if self.run:
                    try:
                        result = core.read_json(self.run/'result.json')
                        saved_stop = result.get('stopped', False)
                        converged = result.get('converged', False)
                    except (OSError, ValueError):
                        pass
                self.status.setText('Converged' if converged and code == 0 else
                                    'Stopped at an iteration boundary; final solution saved.' if saved_stop else
                                    'Stopped by user — only completed saved data is available.' if self.stop_requested
                                    else core.outcome(self.run, code))
                self.run_tabs.setCurrentIndex(0)
            elif code != 0 or exit_status != QProcess.ExitStatus.NormalExit:
                if job == 'scan':
                    self.metadata = None
                if job == 'mesh':
                    self.mesh_signature = None
                if job == 'prepare':
                    self.setup = None
                self.status.setText(f'{job} failed (exit {code}). See the job log.')
                if job == 'scan':
                    self.fail(self.mesh_log.toPlainText()[-1500:] or 'CAD import failed.')
            elif job == 'scan':
                self.metadata = core.read_json(Path(self.scan_dir.name)/'cad.json')
                self.populate_cad()
                self.status.setText('CAD loaded. Continue to mesh.')
            elif job == 'mesh':
                report = core.read_json(self.project/'geometry_report.json')
                self.mesh_note.setText(f"Mesh ready: {report['nodes']:,} nodes, {report['tets']:,} tetrahedra.")
                self.mesh_tabs.setCurrentWidget(self.mesh_view)
                self.mesh_view.show()
                self.mesh_view.load(self.project/'mesh.vtu', 1.0)
                self.mesh_view.edges.setChecked(True)
                self.status.setText('Volume mesh generated. Continue to Physics.')
            elif job == 'prepare':
                req = core.read_json(self.setup/'case_request.json')
                cfg = core.validate(req['solver_root'], self.setup/'model.case')
                self.summary.setText(f"{cfg['backend'].upper()} | {cfg['flow_model']} | {cfg['cpu_threads']} host threads | maximum {cfg['outer_maxiter']} iterations\nCase: {self.setup/'model.case'}")
                cooperative = backend_controls.cooperative_support(req['solver_root'],cfg)
                self.summary.setText(self.summary.text() + ('\nStop: finish current iteration and save solution.' if cooperative else '\nStop: interrupt only; install optional solver stop support for a final saved solution.'))
                self.status.setText('Case validated. Ready to run.')
                self.go(5)
        except Exception as e:
            if job == 'scan':
                self.metadata = None
            if job == 'mesh':
                self.mesh_signature = None
            if job == 'prepare':
                self.setup = None
            self.fail(e)
        finally:
            self.navigation()

    def refresh(self):
        if not self.run:
            return
        try:
            sig = tuple((self.run/n).stat().st_mtime_ns if (self.run/n).exists() else 0
                        for n in ('history.json', 'result.json'))
            if sig == self.signature:
                return
            self.signature = sig
            self.rows = core.history(self.run)
            names = sorted({k for r in self.rows for k in r.get('wall_patches', {})})
            old = self.patch.currentText()
            self.patch.blockSignals(True)
            self.patch.clear()
            self.patch.addItems(['All patches']+names)
            self.patch.setCurrentText(old if old in names else 'All patches')
            self.patch.blockSignals(False)
            self.redraw()
        except OSError:
            pass

    def redraw(self, *_):
        if self.run:
            core.plot(self.fig, getattr(self, 'rows', []), float(self.active_cfg.get('density', 1)),
                      self.patch.currentText() if self.patch.currentIndex() > 0 else None)
            self.canvas.draw_idle()

    def find_results(self):
        self.results.hide()
        self.result_path = guided_core.latest_complete_result(self.run)
        self.result_selector.blockSignals(True);self.result_selector.clear()
        for p in guided_core.result_candidates(self.run):
            try:
                with p.open('rb') as f:
                    f.seek(max(0,p.stat().st_size-4096))
                    if not f.read().rstrip().endswith(b'</VTKFile>'):continue
                if p.name=='flow_000000.vtu':continue
                self.result_selector.addItem(p.name,str(p))
            except OSError:pass
        if self.result_path:
            ix=self.result_selector.findData(str(self.result_path));self.result_selector.setCurrentIndex(ix)
        self.result_selector.blockSignals(False)
        self.checkpoint_box.clear();self.force_patch.clear();self.force_report.clear()
        for it,p in traction.checkpoints(self.run):self.checkpoint_box.addItem(f'Iteration {it}',str(p))
        if self.run and self.active_cfg:
            for name,bc in self.active_cfg['boundaries'].items():self.force_patch.addItem(f'{name} — {bc["type"]}',(name,None))
            if self.setup:
                try:
                    req=core.read_json(self.setup/'case_request.json')
                    for tag,name in req['assignments'].items():self.force_patch.addItem(f'CAD surface {tag} — {name}',(name,tag))
                except (OSError,ValueError,KeyError):pass
        self.force_btn.setEnabled(self.checkpoint_box.count()>0 and self.force_patch.count()>0)
        if self.is_pipe():
            self.drag_axis.setCurrentText('+Z');self.lift_axis.setCurrentText('+Y')
        self.view_btn.setEnabled(self.result_path is not None)
        self.pv_btn.setEnabled(self.result_path is not None)
        self.result_note.setText(f'Saved solution: {self.result_path}' if self.result_path else
                                 'No complete solution VTU was saved. Review the solver log or run longer with a smaller VTU interval.')

    def select_vtu(self,*_):
        data=self.result_selector.currentData();self.result_path=Path(data) if data else None
        self.view_btn.setEnabled(bool(data));self.pv_btn.setEnabled(bool(data))
        self.result_note.setText(f'Saved solution: {data}' if data else 'No complete solution VTU was saved.')

    def integrate_force(self):
        try:
            path=self.checkpoint_box.currentData();sel=self.force_patch.currentData()
            if not path or not sel:raise ValueError('Select a saved checkpoint and a boundary.')
            name,face=sel;d=traction.read_force(self.run,Path(path),name,face,self.active_root)
            self.force_report.setPlainText(traction.report(d)+'\n\n'+traction.drag_lift(d,self.drag_axis.currentText(),self.lift_axis.currentText(),self.force_ref_speed.text(),self.force_ref_area.text(),float(self.active_cfg['density']))+'\n\n'+traction.pipe_report(self.run,Path(path)))
        except Exception as e:self.force_report.setPlainText('Traction unavailable: '+str(e))

    def view_result(self):
        if self.result_path:
            self.results.run = self.run
            self.results.density = float(self.active_cfg.get('density', 1))
            self.results.show()
            self.results.edges.setChecked(False)
            self.results.load(self.result_path, self.results.density)

    def open_paraview(self):
        if self.result_path:
            self.results.run = self.run
            self.results.loaded_path = self.result_path
            self.results.paraview()

    def closeEvent(self, event):
        if self.busy():
            QMessageBox.warning(self, 'Simulation active', 'Stop the simulation or allow preprocessing to finish first.')
            event.ignore()
        else:
            event.accept()
