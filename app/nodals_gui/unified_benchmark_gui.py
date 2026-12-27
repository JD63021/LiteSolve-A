# SPDX-License-Identifier: GPL-3.0-or-later
"""Benchmark workspace: same geometry/physics/BC/mesh/review/solve workflow.
Adds only benchmark-specific inputs, advisory sizing and pressure postprocessing.
"""
import json,sys,math
from pathlib import Path
from PySide6.QtCore import Qt,QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QLineEdit,QDialog,QPlainTextEdit,QFileDialog,QTableWidgetItem,QComboBox,QScrollArea)
from .unified_gui import UnifiedWorkspace,combo,table,cell,NAMES,SOLVER
from .unified_core import positive,read
from .unified_benchmark import BENCHMARKS,PIPE_ID,spec,guidance,inlet_defaults,layer_input_advice

class BenchmarkWorkspace(UnifiedWorkspace):
    def __init__(self,parent=None):
        self.moody_run=None
        super().__init__(parent,expert=False)
        self.physics.setCurrentIndex(self.physics.findData('rans'));self.physics.setEnabled(False)
        self.scheme.setCurrentIndex(self.scheme.findData('steady'));self.scheme.setEnabled(False)
        self.mode.setCurrentIndex(self.mode.findData('resident_simple'));self.backend.setCurrentIndex(self.backend.findData('gpu'))
        # No unsupported laminar/transient/pure PCD choices in this benchmark.
        for i in reversed(range(self.mode.count())):
            if self.mode.itemData(i) not in ('resident_simple','resident_coupled','segregated','simple_full','simple_lower','hybrid'):self.mode.removeItem(i)
        self.fields['nu'].setText('1.460735e-5');self.fields['density'].setText('1.0')
        self.fields['outer'].setText('2000');self.fields['outer_tol'].setText('0.001');self.fields['global_tol'].setText('0.01');self.fields['report'].setText('10');self.fields['vtu'].setText('100')
        self.bulk_first.clear();self.bulk_layers.setText('3');self.bulk_ratio.setText('1.2')
        self.physics_changed();self.update_guidance();self.status.setText('50D turbulent pipe: enter diameter and initial Reynolds number, then scan the Gmsh geometry.')
        # Update the advisory from current conditions without altering any mesh control.
        self.fields['nu'].textChanged.connect(self.update_guidance);self.diameter.textChanged.connect(self.update_guidance);self.target_re.textChanged.connect(self.update_guidance);self.bc_table.itemChanged.connect(self.update_guidance)
        self.pages.currentChanged.connect(self.update_guidance)

    def build_geometry(self):
        l=self.page(NAMES[0],True)
        self.note(l,'Benchmarking • Build a smooth circular pipe of length 50D. The same editable meshing, solver, wall patch and traction tools are used as in the normal Stepwise workflow.')
        f=self.form(l);self.benchmark_kind=combo([(v['title'],k) for k,v in BENCHMARKS.items()],PIPE_ID);f.addRow('Benchmark',self.benchmark_kind)
        # Common contract fields, intentionally fixed to the Gmsh cylinder route.
        self.source=combo([('Gmsh cylinder','cylinder')]);self.benchmark=combo([('RANS pipe','rans')]);self.geom_path=QLineEdit();self.scale=QLineEdit('1')
        self.diameter=self.line(f,'Pipe diameter D [m]',.0889);self.length=self.line(f,'Length L = 50D [m]',4.445);self.length.setReadOnly(True)
        self.target_re=self.line(f,'Initial Reynolds number (sets inlet on scan)',100000)
        self.note(l,'The initial Re sets the inlet speed using the current viscosity and diameter. After scanning, inlet speed and turbulence conditions remain editable on Boundary patches. The advisory and final Moody reference use the actual case conditions.')
        self.solver_root=self.path(f,'Unified NodalS solver folder',self.settings.value('solver_root',str(SOLVER)),True)
        default=Path.home()/'miniconda3/bin/python';default=str(default if default.exists() else Path(sys.executable));self.solver_python=self.path(f,'Solver Python',self.settings.value('solver_python',default))
        self.mesher_python=self.path(f,'Gmsh / mesher Python',self.settings.value('mesher_python',sys.executable));self.output_root=self.path(f,'Project parent folder',self.settings.value('output_root',str(Path.home()/'Downloads/LiteSolve-A_Unified_results')),True)
        row=QHBoxLayout();l.addLayout(row);self.button(row,'Scan benchmark pipe',lambda:self.guard(self.scan));self.button(row,'Stop active job',self.stop);self.geometry_info=self.note(l,'No geometry loaded.');self.diameter.textChanged.connect(self.update_length);l.addStretch(1)
    def update_length(self,*_):
        try:self.length.setText(format(50*positive(self.diameter.text(),'D'),'.15g'))
        except ValueError:self.length.clear()
    def source_req(self):
        self.update_length();r=super().source_req();r['length']=50*r['diameter'];return r
    def scan(self):
        D=positive(self.diameter.text(),'D');inlet_defaults(D,self.fields['nu'].text(),self.target_re.text())
        self.bulk_h.setText(format(D/6,'.10g'));self.bulk_local.setText('0');self.bulk_first.clear()
        self.box_lo.setText(f'{-D/4:g},{-D/4:g},{20*D:g}');self.box_hi.setText(f'{D/4:g},{D/4:g},{30*D:g}');self.box_h.setText(str(D/10));self.box_enabled.setChecked(False)
        super().scan()
    def scan_complete(self):
        super().scan_complete();self.apply_initial_re()
    def apply_initial_re(self):
        self.require_geometry();v=inlet_defaults(self.scan_req['diameter'],self.fields['nu'].text(),self.target_re.text());found=0
        for i in range(self.bc_table.rowCount()):
            if self.bc_table.cellWidget(i,1).currentData()=='inlet':
                found+=1
                for j,k in ((2,'speed_m_s'),(3,'k'),(4,'omega')):self.bc_table.item(i,j).setText(format(v[k],'.12g'))
        if found!=1:raise ValueError('Benchmark needs one inlet group')
        self.bc_cache.update(self.current_conditions());self.update_guidance();self.status.setText('Inlet set from initial Re. Conditions remain editable. Inlet defaults: 5% turbulence intensity, length scale 0.07D.')
    def build_patches(self):
        super().build_patches();l=self.pages.widget(2).layout();self.button(l,'Apply initial Re to inlet (updates speed, k and omega)',lambda:self.guard(self.apply_initial_re))
    def build_mesh(self):
        super().build_mesh();l=self.pages.widget(3).widget().layout()
        # The old remesh shortcut is not appropriate for a fixed 50D benchmark.
        for b in l.parentWidget().findChildren(QPushButton):
            if b.text().startswith('Remesh verified pipe'):b.hide()
        self.layer_input_label=QLabel();self.layer_input_label.setWordWrap(True);self.layer_input_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse);self.layer_input_label.setStyleSheet('font-weight: bold;');l.insertWidget(1,self.layer_input_label)
        self.yplus_label=QLabel();self.yplus_label.setWordWrap(True);self.yplus_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse);l.insertWidget(2,self.yplus_label);b=QPushButton('Refresh first-layer height recommendation');b.clicked.connect(self.update_guidance);l.insertWidget(3,b)
    def remesh_pipe(self):
        raise ValueError('Use Scan benchmark pipe, then Generate / regenerate mesh. The benchmark length remains 50D.')
    def update_guidance(self,*_):
        if not hasattr(self,'yplus_label') or self._syncing:return
        try:
            D=positive(self.diameter.text(),'D');nu=positive(self.fields['nu'].text(),'nu')
            b=[v for v in self.current_conditions().values() if v['type']=='inlet'] if hasattr(self,'bc_table') else []
            if self.meta and b:
                if len(b)!=1:raise ValueError('Use one inlet group')
                U=positive(b[0]['speed'],'Inlet speed')
            else:U=inlet_defaults(D,nu,self.target_re.text())['speed_m_s']
            g=guidance(D,nu,U);primary,detail=layer_input_advice(g)
            self.layer_input_label.setText(primary);self.yplus_label.setText(detail)
        except (ValueError,KeyError,TypeError,OverflowError) as e:
            self.layer_input_label.setText('BOUNDARY LAYER INPUT — recommendation unavailable')
            self.yplus_label.setText('Wall-height guidance: '+str(e))
    def get_settings(self):
        s=super().get_settings()
        if s['physics']!='rans' or s['scheme']!='steady':raise ValueError('Benchmark requires steady RANS')
        return s
    def prepare_data(self):
        d=super().prepare_data();d['benchmark_spec']=spec(self.scan_req['diameter']);return d
    def save_edits(self):
        self.require_prepared();c=json.loads(self.edit_case.toPlainText())
        for k in ('benchmark_spec','benchmark_continuity_scale'):
            if c.get(k)!=self.prepared_cfg.get(k):raise ValueError('Benchmark metadata and reference scales are protected; prepare again')
        return super().save_edits()
    def build_run(self):
        super().build_run();l=self.pages.widget(5).layout();row=QHBoxLayout();self.button(row,'Moody / section pressure errors',lambda:self.guard(self.current_moody));self.button(row,'Moody report for saved benchmark…',lambda:self.guard(self.saved_moody));row.addStretch(1);l.insertLayout(2,row)
    def current_moody(self):
        if not self.run_dir:raise ValueError('Solve the benchmark or open a saved benchmark run first')
        self.request_moody(self.run_dir)
    def saved_moody(self):
        p=QFileDialog.getExistingDirectory(self,'Select saved 50D benchmark result',str(self.run_dir or self.project or Path.home()/'Downloads'))
        if p:self.request_moody(Path(p))
    def request_moody(self,run):
        run=Path(run).resolve()
        for k in ('case.json','checkpoint.npz'):
            if not (run/k).is_file():raise ValueError('Missing '+k+' in '+str(run))
        if read(run/'case.json').get('benchmark_spec',{}).get('id')!=PIPE_ID:raise ValueError('Select a result from this Benchmarking workflow')
        self.moody_run=run
        # Reuse the managed subprocess, logging and Stop button. The job directory
        # is captured by launch, but the current geometry project stays unchanged.
        saved=self.project
        try:
            self.project=run;self.launch('moody',[self.solver_python.text(),'-u','-m','nodals_gui.unified_benchmark',str(run)])
        finally:self.project=saved
    def finished(self,code,*args):
        stage=self.active;super().finished(code,*args)
        if stage=='moody' and code==0:
            try:
                d=read(self.moody_run/'moody_sections.json');self.status.setText('Moody section report ready: '+str(self.moody_run));MoodyDialog(self,d,self.moody_run).exec()
            except Exception as e:self.alert(e)

class MoodyDialog(QDialog):
    def __init__(self,parent,d,run):
        super().__init__(parent);self.setWindowTitle('Turbulent pipe • Moody benchmark');self.resize(1250,720);l=QVBoxLayout(self)
        text=QLabel(f"{'CONVERGED' if d['converged'] else 'NOT CONVERGED — diagnostic only'}   |   Iteration {d['checkpoint_step']}\nRe = {d['Re']:,.0f}  |  Measured inlet bulk speed = {d['measured_Ub_m_s']:.6g} m/s  |  Reference Darcy f = {d['reference_darcy']:.7g}\nD = {d['benchmark']['diameter_m']:.6g} m  |  Smooth-pipe reference pressure gradient = {d['reference_gradient_Pa_m']:.6g} Pa/m")
        text.setWordWrap(True);l.addWidget(text)
        w=table(['Section [D]','p start [Pa]','p end [Pa]','Δp CFD [Pa]','Δp reference [Pa]','Darcy f CFD','Error [%]']);w.setRowCount(len(d['sections']));w.setMinimumHeight(300)
        for i,r in enumerate(d['sections']):
            for j,val in enumerate([f"{r['from_D']:g}–{r['to_D']:g}",*[f"{r[k]:.7g}" for k in ('p_start_Pa','p_end_Pa','dp_Pa','reference_dp_Pa','darcy')],f"{r['error_pct']:+.3f}"]):w.setItem(i,j,cell(val,False))
        l.addWidget(w,2)
        info=QPlainTextEdit();info.setReadOnly(True);yp=d.get('reported_centroid_yplus');info.setPlainText(('Reported mean centroid y+: '+(f'{yp:.4g}' if yp is not None else 'not available')+'\n')+d['pressure_note']+'\n'+d['reference_note']+'\n'+'\n'.join('WARNING: '+q for q in d['warnings']));l.addWidget(info,1)
        row=QHBoxLayout();l.addLayout(row)
        for title,path in [('Open section CSV',run/'moody_sections.csv'),('Open pressure station CSV',run/'moody_stations.csv'),('Open result folder',run)]:
            b=QPushButton(title);b.clicked.connect(lambda _,p=path:QDesktopServices.openUrl(QUrl.fromLocalFile(str(p))));row.addWidget(b)
        close=QPushButton('Close');close.clicked.connect(self.accept);row.addWidget(close)
