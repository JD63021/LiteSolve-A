# SPDX-License-Identifier: GPL-3.0-only
"""Adaptive pipe workflow for the existing LiteSolve launcher."""
import json,sys,time,shutil,re
from pathlib import Path
from PySide6.QtCore import QProcess,QTimer,QUrl
from PySide6.QtGui import QDesktopServices,QTextCursor
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QScrollArea,QStackedWidget,QLabel,QPushButton,QLineEdit,QComboBox,QCheckBox,QPlainTextEdit,QFileDialog,QMessageBox,QTableWidget,QTableWidgetItem,QHeaderView,QTabWidget,QAbstractItemView,QInputDialog,QDialog,QDialogButtonBox)
from .adaptive_run import DEFAULT,validate,study_baseline,bulk_plan,selected_start,GEOMETRY_KEYS
from .adaptive_monitor import residual
from .adaptive_view_data import solution_files
from .adaptive_viewer import AdaptiveResults
from .adaptive_compare_gui import EndcapComparison
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PySide6.QtWidgets import QSplitter
from PySide6.QtCore import Qt

class AdaptiveWorkspace(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent);self.fields={};self.root=None;self.baseline=None;self.mode='adaptive';self.rows=[];self.active=None;self.points={};self.partial="";self.dirty=False;self.pending=False;self.latest_yp=None;self.displayed=None;self.viewer=None;self.wall_rows=[];self.bulk_rows=[];self.wall_root=None;self.bulk_root=None
        v=QVBoxLayout(self);self.title=QLabel();self.title.setProperty('font_scale',1.25);v.addWidget(self.title)
        self.stack=QStackedWidget();v.addWidget(self.stack,1);self.status=QLabel('Pipe validation workflow');self.status.setWordWrap(True);v.addWidget(self.status)
        nav=QHBoxLayout();v.addLayout(nav);self.back=self.button(nav,'← Back',lambda:self.go(self.stack.currentIndex()-1));nav.addStretch();self.next=self.button(nav,'Next →',lambda:self.go(self.stack.currentIndex()+1))
        self.names=['Geometry and physics','Wall and bulk mesh','Adaptation and solver','Run and monitor','Stage 1: Adaptive boundary-layer meshing','Stage 2: Adaptive bulk refinement']
        f=self.page('Circular pipe benchmark. Existing CAD and expert workflows remain available.')
        self.add(f,[('diameter','Diameter [m]'),('length_d','Length / diameter'),('re','Reynolds number'),('nu','Kinematic viscosity [m²/s]'),('density','Density [kg/m³]'),('intensity','Inlet turbulence intensity [fraction]')])
        f=self.page('One structured annular layer split into tets. The cross-section core is graded Delaunay and extruded axially. Stage 2 offers exact frozen-wall radial refinement or a balanced remesh with fixed wall thickness.')
        self.add(f,[('ntheta','Circumferential divisions (multiple of 4)'),('nz','Axial divisions'),('nr','Initial radial core divisions'),('initial_mm','Pilot layer thickness [mm]'),('min_mm','Minimum layer thickness [mm]'),('max_mm','Maximum layer thickness [mm]'),('max_tets','Maximum tetrahedra')])
        f=self.page('Accept a running cycle manually from the live residual graph, or let it reach the iteration cap. Minimum wall cycles force continued thickness updates even inside the y+ band. You can finish the wall study explicitly. Residual gates are advisory unless strict mode is selected. Thickness changes by at most 1.5× per cycle.')
        self.add(f,[('target_yplus','Target mean y+'),('yplus_tol','Relative y+ tolerance (0.2 = ±20%)'),('cycles','Maximum adaptation cycles (1–10)'),('min_wall_cycles','Minimum wall cycles before auto stop'),('steps','Maximum iterations per cycle'),('report','Reporting interval'),('mom_tol','Momentum residual gate'),('cont_tol','Continuity residual gate'),('flux_tol_pct','Mass imbalance gate [%]'),('pressure_rtol','Pressure PCG relative tolerance'),('pressure_maxiter','Pressure PCG maximum iterations'),('momentum_sweeps','Momentum predictor sweeps'),('scalar_sweeps','CPU scalar sweeps (GPU fixed at 2)'),('threads','CPU threads'),('gpu','GPU index')])
        self.backend=QComboBox();self.backend.addItems(['gpu','cpu']);f.addRow('Backend',self.backend);self.allow=QCheckBox('Continue despite independent residual audit warning (diagnostic only)');self.allow.setChecked(DEFAULT['allow_audit_warning']);f.addRow(self.allow);self.soft=QCheckBox('Continue mesh cycles despite momentum / continuity residual warnings');self.soft.setChecked(DEFAULT['continue_residual_warning']);f.addRow(self.soft)
        self.pathfield(f,'backend_dir','MultiPort solver',str(Path.home()/'Downloads/NodalS_MultiPort'),True);self.pathfield(f,'solver_python','Solver Python',str(Path.home()/'miniconda3/bin/python'),False);self.pathfield(f,'outdir','Results parent folder',str(Path.home()/'Downloads/LiteSolve-A_results'),True)
        w=QWidget();l=QVBoxLayout(w);r=QHBoxLayout();l.addLayout(r);self.start=self.button(r,'Start adaptive boundary-layer meshing',lambda:self.launch('adaptive'));self.stop=self.button(r,'Stop entire run',self.stop_run);self.stop.setEnabled(False)
        self.accept=self.button(l,'Finish current solve / Continue mesh cycles',self.accept_cycle);self.accept.setEnabled(False)
        self.finish_wall=self.button(l,'Accept current wall mesh / Finish Stage 1',self.accept_wall);self.finish_wall.setEnabled(False)
        self.cycle_label=QLabel('Waiting for solver');self.cycle_label.setWordWrap(True);l.addWidget(self.cycle_label)
        split=QSplitter(Qt.Orientation.Vertical);self.fig=Figure(figsize=(8,4),layout='constrained');self.canvas=FigureCanvasQTAgg(self.fig);self.ax=self.fig.add_subplot(111);self.ax.set_yscale('log');self.ax.set_xlabel('SIMPLE iteration',fontsize=14);self.ax.set_ylabel('Relative residual',fontsize=14);self.ax.tick_params(labelsize=12);self.ax.grid(True,alpha=.3);self.mline,=self.ax.plot([],[],lw=2.7,label='Momentum');self.cline,=self.ax.plot([],[],lw=2.7,label='Continuity');self.ax.legend(fontsize=13);split.addWidget(self.canvas)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.document().setMaximumBlockCount(10000);split.addWidget(self.log);split.setStretchFactor(0,3);split.setStretchFactor(1,2);l.addWidget(split,1);self.stack.addWidget(w)
        # A separate acceptance page for wall adaptation. No bulk execution here.
        w=QWidget();l=QVBoxLayout(w);self.wall_status=QLabel('Complete or load adaptive boundary-layer meshing first.');self.wall_status.setWordWrap(True);l.addWidget(self.wall_status)
        self.wall_table=self.make_table();l.addWidget(self.wall_table,1)
        desc=QLabel('Stage 1 automatically adjusts the wall layer from computed y+ and re-solves until the target band is reached after the selected minimum cycles, or you accept the wall manually. Core resolution stays fixed. Stage 2 keeps the accepted wall thickness; choose exact frozen connectivity or balanced remeshing.');desc.setWordWrap(True);l.addWidget(desc)
        r=QHBoxLayout();l.addLayout(r);self.button(r,'Load adapted wall mesh',self.load_baseline);self.button(r,'Open selected in ParaView',self.paraview_wall);self.button(r,'Wall results folder',self.open_wall_folder)
        r=QHBoxLayout();l.addLayout(r);self.button(r,'Restart boundary-layer adaptation',lambda:self.launch('adaptive'));self.to_bulk=self.button(r,'Accept wall mesh / Proceed to bulk refinement →',lambda:self.go(5));self.to_bulk.setEnabled(False);self.button(r,'Load saved bulk study',self.load_saved);self.stack.addWidget(w)
        # Bulk study has its own results, independent of wall-adaptation history.
        w=QWidget();l=QVBoxLayout(w);self.result_status=QLabel('Wall baseline required');self.result_status.setWordWrap(True);l.addWidget(self.result_status)
        self.result_tabs=QTabWidget();l.addWidget(self.result_tabs,1);report=QWidget();rl=QVBoxLayout(report);self.result_tabs.addTab(report,'Bulk study results')
        self.table=self.make_table();rl.addWidget(self.table,1);self.table.cellDoubleClicked.connect(lambda *_:self.view())
        desc=QLabel('Stage 2: balanced remesh rebuilds from the accepted wall thickness (wall connectivity changes); its factor is total cell growth. Frozen-wall mode uses the factor for radial divisions only. Select any saved row to continue from that mesh. New refinements are appended to the complete history. Core quality is reported; mesh cap applies.');desc.setWordWrap(True);rl.addWidget(desc)
        f=QFormLayout();rl.addLayout(f);self.add(f,[('study_levels','Additional refinements (1–10)'),('study_factor','Refinement factor (>1 to 3)'),('study_tol_pct','Darcy change threshold [%]')]);self.fields['study_levels'].setText(str(DEFAULT['study_levels']-1));self.mesh_mode=QComboBox();self.mesh_mode.addItem('Balanced radial + axial (fixed layer thickness)','balanced');self.mesh_mode.addItem('Radial only (exact frozen wall)','frozen');f.addRow('Mesh strategy',self.mesh_mode);r=QHBoxLayout();rl.addLayout(r);self.button(r,'Edit solver settings',self.edit_solver_settings);r=QHBoxLayout();rl.addLayout(r)
        self.button(r,'Load saved bulk study',self.load_saved);self.study_start=self.button(r,'Refine from selected mesh',lambda:self.launch('study'));self.study_start.setEnabled(False);r=QHBoxLayout();rl.addLayout(r);self.button(r,'View selected solution',self.view);self.button(r,'Open selected in ParaView',self.paraview);self.button(r,'Results folder',self.open_bulk_folder)
        self.view_page=QWidget();self.view_layout=QVBoxLayout(self.view_page);r=QHBoxLayout();self.view_layout.addLayout(r);self.view_label=QLabel('Select a completed mesh');r.addWidget(self.view_label,1);self.view_choice=QComboBox();r.addWidget(self.view_choice,1);self.view_choice.currentIndexChanged.connect(self.choose_view);self.button(r,'Open in ParaView',self.paraview_view);self.result_tabs.addTab(self.view_page,'3D field and mesh')
        self.compare=EndcapComparison();self.compare.open_requested.connect(self.launch_paraview);self.result_tabs.addTab(self.compare,'Compare cross-sections');self.result_tabs.currentChanged.connect(self.tab_changed);self.stack.addWidget(w)
        self.proc=QProcess(self);self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels);self.proc.readyReadStandardOutput.connect(self.read);self.proc.finished.connect(self.finished);self.proc.errorOccurred.connect(self.process_error);self.timer=QTimer(self);self.timer.timeout.connect(self.refresh);self.timer.start(1500);self.go(0)
    def button(self,l,t,cb):
        b=QPushButton(t);b.clicked.connect(cb);l.addWidget(b);return b
    def page(self,desc):
        w=QWidget();v=QVBoxLayout(w);l=QLabel(desc);l.setWordWrap(True);v.addWidget(l);f=QFormLayout();f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow);v.addLayout(f);v.addStretch();s=QScrollArea();s.setWidgetResizable(True);s.setWidget(w);self.stack.addWidget(s);return f
    def add(self,f,fields):
        for k,title in fields:
            w=QLineEdit(str(DEFAULT[k]));self.fields[k]=w;f.addRow(title,w)
    def pathfield(self,f,k,title,default,directory):
        w=QLineEdit(default);self.fields[k]=w;r=QHBoxLayout();r.addWidget(w,1)
        def pick():
            path=QFileDialog.getExistingDirectory(self,title,w.text()) if directory else QFileDialog.getOpenFileName(self,title,w.text())[0]
            if path:w.setText(path)
        self.button(r,'Browse',pick);f.addRow(title,r)
    def config(self,mode="adaptive"):
        c={k:type(v)(self.fields[k].text()) for k,v in DEFAULT.items() if k in self.fields};c.update(backend=self.backend.currentText(),study_mesh_mode=self.mesh_mode.currentData(),allow_audit_warning=self.allow.isChecked(),continue_residual_warning=self.soft.isChecked());c['study_levels']+=1;validate(c,mode);return c
    def edit_solver_settings(self):
        dialog=QDialog(self);dialog.setWindowTitle('Solver controls for next run');layout=QVBoxLayout(dialog);form=QFormLayout();layout.addLayout(form);fields={}
        for key,label in [('steps','Maximum SIMPLE iterations'),('report','Report interval'),('pressure_rtol','Pressure PCG rtol'),('pressure_maxiter','Maximum PCG iterations'),('momentum_sweeps','Momentum sweeps'),('scalar_sweeps','CPU scalar sweeps (GPU fixed at 2)'),('mom_tol','Nonlinear momentum threshold'),('cont_tol','Nonlinear continuity threshold')]:
            fields[key]=QLineEdit(self.fields[key].text());form.addRow(label,fields[key])
        note=QLabel('Controls apply to subsequent solves, not an already running solver. Changing linear controls or the iteration cap re-solves the selected starting mesh and retains earlier results. GPU k and tau use two fixed sweeps.');note.setWordWrap(True);layout.addWidget(note)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);layout.addWidget(buttons);buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject)
        if dialog.exec():
            before={k:self.fields[k].text() for k in fields}
            try:
                for k,w in fields.items():self.fields[k].setText(w.text())
                self.config('study')
            except Exception as e:
                for k,v in before.items():self.fields[k].setText(v)
                QMessageBox.warning(self,'Invalid solver settings',str(e))
    def busy(self):return self.proc.state()!=QProcess.ProcessState.NotRunning
    def make_table(self):
        t=QTableWidget(0,17);t.setHorizontalHeaderLabels(['Cycle','Tets','Wall tets','Core tets','Layer [mm]','Mean y+','Mom','Cont','Flux error %','Δp [Pa]','Darcy f','Change %','Audit','Residual gate','Core Q p01','Core Q median','Parent mesh']);t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents);t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers);t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows);t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection);return t
    def update_navigation(self):
        i=self.stack.currentIndex();ready=bool(self.baseline)
        self.to_bulk.setEnabled(ready and not self.busy());self.study_start.setEnabled((ready or bool(self.bulk_root and self.bulk_rows)) and not self.busy())
        self.back.setEnabled(i>0 and not self.busy());self.next.setEnabled(i<5 and (i!=4 or ready or bool(self.bulk_rows)) and not self.busy())
    def go(self,i):
        if not 0<=i<self.stack.count() or self.busy():return
        if i==5 and not (self.baseline or self.bulk_rows):return
        self.stack.setCurrentIndex(i);self.title.setText(f'{i+1} / 6   {self.names[i]}');self.update_navigation()
        if i==5 and not self.bulk_rows and self.baseline:
            try:
                b=study_baseline(json.loads(self.baseline.read_text()),DEFAULT|self.config())
                self.bulk_rows=[dict(b,cycle='baseline')];self.fill_table(self.table,self.bulk_rows)
                self.view_choice.clear();self.view_choice.addItem(f"baseline  |  {b['tets']:,} tets")
                self.result_status.setText('Adapted wall thickness accepted. Select the Stage 2 meshing strategy.')
            except Exception as e:self.result_status.setText('Baseline unavailable: '+str(e))
    def launch(self,mode):
        if self.busy():return
        try:
            c=self.config(mode);b=Path(self.fields['backend_dir'].text()).expanduser().resolve();py=Path(self.fields['solver_python'].text()).expanduser().absolute();parent=Path(self.fields['outdir'].text()).expanduser().resolve();parent.mkdir(parents=True,exist_ok=True)
            if not (b/'run.py').is_file() or not py.is_file():raise ValueError('Select your existing MultiPort solver and solver Python.')
            resume=None; index=None
            if mode=='study':
                if self.bulk_root and self.bulk_rows and (self.bulk_root/'summary.json').is_file():
                    resume=self.bulk_root/'summary.json';index=self.table.currentRow();index=index if index>=0 else len(self.bulk_rows)-1
                    old=json.loads(resume.read_text());oldc=DEFAULT|json.loads((resume.parent/'config.json').read_text())
                    for key in GEOMETRY_KEYS:
                        if c[key]!=oldc[key]:raise ValueError('Study setting differs from original geometry/physics: '+key)
                    _,baseline=selected_start(old,index,DEFAULT|c,oldc)
                else:
                    if not self.baseline:raise ValueError('Complete or load accepted boundary-layer adaptation first.')
                    baseline=study_baseline(json.loads(self.baseline.read_text()),DEFAULT|c)
                plan,limit=bulk_plan(dict(c,nz=baseline.get('nz',c['nz'])),baseline['nr'])
                if not plan:raise ValueError(limit)
                details='Start: '+baseline['cycle']+' | '+str(baseline['tets'])+' tets\n'+'\n'.join(f"Refinement {p['level']}: {p['tets']:,} tets (radial {p['nr']}, axial {p['nz']})"+(' — capped' if p['limited'] else '') for p in plan)
                if limit:details+='\n'+limit
                if QMessageBox.question(self,'Confirm mesh refinement batch',details)!=QMessageBox.StandardButton.Yes:return
                self.result_status.setText(details)
            stamp=time.strftime('%Y%m%d_%H%M%S')+'_'+str(time.time_ns()%1000000000);self.root=parent/(mode+'_'+stamp);cf=parent/(stamp+'.json');cf.write_text(json.dumps(c,indent=2));args=['-u','-m','nodals_gui.adaptive_run','--config',str(cf),'--backend-dir',str(b),'--solver-python',str(py),'--out',str(self.root),'--mode',mode]
            if mode=='study':
                args+=['--resume',str(resume),'--from-index',str(index)] if resume else ['--baseline',str(self.baseline)]
            else:
                self.baseline=None;self.wall_rows=[];self.wall_table.setRowCount(0);self.wall_root=self.root;self.wall_status.setText('Boundary-layer adaptation running…')
            if mode=='adaptive':
                self.bulk_rows=[];self.bulk_root=None;self.table.setRowCount(0);self.view_choice.clear()
            self.compare.clear();self.mode=mode;self.rows=[];self.displayed=None;self.result_tabs.setCurrentIndex(0);self.log.clear();self.active=None;self.points={};self.partial="";self.pending=False;self.dirty=True;self.accept.setEnabled(False);self.finish_wall.setEnabled(False);self.cycle_label.setText(('Boundary-layer adaptation' if mode=='adaptive' else 'Bulk refinement study')+' | Preparing mesh…');self.draw_plot();self.proc.setWorkingDirectory(str(Path(__file__).resolve().parent.parent));self.go(3);self.start.setEnabled(False);self.to_bulk.setEnabled(False);self.study_start.setEnabled(False);self.stop.setEnabled(True);self.back.setEnabled(False);self.next.setEnabled(False);self.proc.start(sys.executable,args)
        except Exception as e:QMessageBox.warning(self,'Cannot start',str(e))
    def stop_run(self):
        self.accept.setEnabled(False);self.finish_wall.setEnabled(False);self.pending=True;self.proc.terminate();self.status.setText('Stopping solver and preserving completed cycles…')
    def accept_cycle(self):
        if not self.busy() or not self.active or self.pending or not self.points:return
        try:
            if self.mode=='adaptive' and not (self.root/self.active/'finish_wall.request').is_file():
                (self.root/self.active/'next_wall.request').touch()
            (self.root/self.active/'accept_cycle.request').touch()
            self.pending=True;self.accept.setEnabled(False);self.finish_wall.setEnabled(False);self.cycle_label.setText(self.active+' | Finishing current SIMPLE iteration and saving solution…')
        except OSError as e:QMessageBox.warning(self,'Cannot accept cycle',str(e))
    def accept_wall(self):
        if self.mode!='adaptive' or not self.busy() or not self.active or self.pending or not self.points:return
        try:
            (self.root/self.active/'finish_wall.request').touch()
            self.accept_cycle()
        except OSError as e:QMessageBox.warning(self,'Cannot finish wall study',str(e))
    def monitor_line(self,line):
        if line.startswith('ADAPT ACTIVE '):
            self.active=line.split()[-1];self.points={};self.latest_yp=None;self.pending=False;self.dirty=True;self.accept.setEnabled(False);self.finish_wall.setEnabled(False);self.cycle_label.setText(('Boundary-layer adaptation' if self.mode=='adaptive' else 'Bulk refinement study')+' | '+self.active+' | Starting solver…')
        elif line.startswith('ADAPT INACTIVE '):
            self.active=None;self.accept.setEnabled(False);self.finish_wall.setEnabled(False);self.cycle_label.setText('Evaluating completed cycle…')
        elif self.active:
            q=residual(line)
            if q:
                it,m,c=q;self.points[it]=(m,c);self.dirty=True
                match=re.search(r"y\+\s*=?\s*([0-9.eE+\-]+)",line)
                if match:self.latest_yp=match[1]
                if not self.pending:
                    self.cycle_label.setText(f'{self.active} | Iteration {it} | Momentum {m:.3e} | Continuity {c:.3e}'+(f' | Last mean y+ {self.latest_yp}' if self.latest_yp else ''))
                    self.accept.setEnabled(it>=4);self.finish_wall.setEnabled(self.mode=='adaptive' and it>=4)
    def draw_plot(self):
        if not self.dirty:return
        its=sorted(self.points);self.mline.set_data(its,[max(self.points[i][0],1e-30) for i in its]);self.cline.set_data(its,[max(self.points[i][1],1e-30) for i in its]);self.ax.relim();self.ax.autoscale_view();self.canvas.draw_idle();self.dirty=False
    def read(self):
        s=bytes(self.proc.readAllStandardOutput()).decode(errors='replace');self.log.moveCursor(QTextCursor.MoveOperation.End);self.log.insertPlainText(s);self.log.ensureCursorVisible()
        lines=(self.partial+s).split('\n');self.partial=lines.pop()
        for line in lines:self.monitor_line(line)
    def refresh(self):
        self.draw_plot()
        if not self.root:return
        try:d=json.loads((self.root/'summary.json').read_text())
        except (OSError,ValueError):return
        self.display(d)
    def fill_table(self,table,rows):
        old=table.currentRow();table.setRowCount(len(rows))
        for i,r in enumerate(rows):
            change=r.get('darcy_change_pct');vals=[r['cycle'],str(r['tets']),str(r.get('layer_tets','—')),str(r.get('core_tets','—')),f"{1000*r['height_m']:.3f}",f"{r['yplus']:.2f}",f"{r['mom']:.2e}",f"{r['cont']:.2e}",f"{r['flux_error_pct']:.3g}",f"{r['dp_pa']:.3f}",f"{r['apparent_darcy']:.6f}",f"{change:.3f}" if change is not None else '—',"WARNING" if r.get("audit_ok") is False else ("PASS" if r.get("audit_ok") is True else "N/A"), "PASS" if r.get("residual_ok",r.get("eligible",True)) else "APPROX"]
            vals += [f'{r[k]:.4f}' if k in r else '—' for k in ('core_q_p01','core_q_median')];vals += [r.get('parent_cycle') or (rows[i-1]['cycle'] if i and 'parent_cycle' not in r else '—')]
            for j,val in enumerate(vals):table.setItem(i,j,QTableWidgetItem(val))
        if rows:table.selectRow(old if 0<=old<len(rows) else len(rows)-1)
    def display(self,d):
        if d==self.displayed:return
        self.displayed=d;self.status.setText(d['status']);self.rows=d['rows']
        if self.mode=='adaptive':
            self.wall_rows=self.rows;self.wall_root=self.root;self.wall_status.setText(d['status']);self.fill_table(self.wall_table,self.wall_rows)
            self.baseline=None
            if self.wall_rows and d['status']!='running':
                try:
                    study_baseline(d,DEFAULT|self.config());self.baseline=self.root/'summary.json';self.wall_status.setText(d['status']+' | Ready for bulk refinement.')
                except Exception as e:self.wall_status.setText(d['status']+' | Bulk study unavailable: '+str(e))
        else:
            self.bulk_rows=self.rows;self.bulk_root=self.root;self.result_status.setText(d['status']);self.fill_table(self.table,self.bulk_rows)
            old_view=self.view_choice.currentIndex();self.view_choice.blockSignals(True);self.view_choice.clear();self.view_choice.addItems([f"{r['cycle']}  |  {r['tets']:,} tets" for r in self.bulk_rows]);self.view_choice.setCurrentIndex(old_view if 0<=old_view<len(self.bulk_rows) else len(self.bulk_rows)-1);self.view_choice.blockSignals(False)
        self.update_navigation()
    def finished(self,*_):
        self.read();self.refresh();self.start.setEnabled(True);self.stop.setEnabled(False);self.accept.setEnabled(False);self.finish_wall.setEnabled(False);self.active=None;self.go(4 if self.mode=='adaptive' else 5)
        if self.mode=='study' and self.bulk_rows:
            self.table.selectRow(len(self.bulk_rows)-1);self.view_choice.setCurrentIndex(len(self.bulk_rows)-1)
            if len(self.bulk_rows)>1:self.result_tabs.setCurrentIndex(2);self.show_comparison()
        self.update_navigation()
    def process_error(self,*_):
        if not self.busy():self.start.setEnabled(True);self.stop.setEnabled(False);self.accept.setEnabled(False);self.finish_wall.setEnabled(False);self.go(3)
        self.status.setText('Process error: '+self.proc.errorString())
    def restore_config(self,c):
        for k in DEFAULT:
            if k in self.fields and k not in ('study_levels','study_factor','study_tol_pct') and k in c:self.fields[k].setText(str(c[k]))
        self.backend.setCurrentText(c.get('backend',DEFAULT['backend']));self.mesh_mode.setCurrentIndex(max(0,self.mesh_mode.findData(c.get('study_mesh_mode',DEFAULT['study_mesh_mode']))));self.fields['min_wall_cycles'].setText(str(min(int(c.get('min_wall_cycles',DEFAULT['min_wall_cycles'])),int(c.get('cycles',DEFAULT['cycles'])))))
    def load_baseline(self):
        p=QFileDialog.getOpenFileName(self,'Wall adaptation summary',str(Path.home()),'JSON (*.json)')[0]
        if not p:return
        try:
            p=Path(p);d=json.loads(p.read_text());c=json.loads((p.parent/'config.json').read_text())
            c['allow_audit_warning']=self.allow.isChecked();c['continue_residual_warning']=self.soft.isChecked();study_baseline(d,DEFAULT|c);self.restore_config(c)
            self.bulk_rows=[];self.bulk_root=None;self.table.setRowCount(0);self.view_choice.clear();self.compare.clear()
            self.root=p.parent;self.mode='adaptive';self.displayed=None;self.display(d);self.baseline=p;self.go(4)
            self.wall_status.setText('Saved adapted wall mesh accepted. Ready for bulk refinement.'+(' — residual audit warning; diagnostic only' if d['rows'][-1].get('audit_ok') is False else ''));self.update_navigation()
        except Exception as e:QMessageBox.warning(self,'Invalid baseline',str(e))
    def load_saved(self):
        p=QFileDialog.getOpenFileName(self,'Saved bulk study summary',str(self.bulk_root or self.wall_root or Path.home()),'JSON (*.json)')[0]
        if not p:return
        try:
            p=Path(p);d=json.loads(p.read_text());c=json.loads((p.parent/'config.json').read_text());rows=d['rows']
            if not rows or rows[0]['cycle']!='baseline':raise ValueError('Select a bulk study summary containing the baseline and refinements.')
            self.restore_config(c);self.mode='study';self.baseline=None;self.wall_rows=[];self.wall_root=None;self.wall_table.setRowCount(0);self.wall_status.setText('Original wall study not available. Saved bulk solutions can still be viewed.')
            candidate=Path(d['wall_baseline']) if d.get('wall_baseline') else Path(rows[0]['solution']).parent.parent/'summary.json'
            if candidate.is_file() and candidate.resolve()!=p.resolve() and json.loads(candidate.read_text()).get('rows',[{}])[0].get('cycle','').startswith('adapt_'):
                wd=json.loads(candidate.read_text());self.wall_rows=wd['rows'];self.wall_root=candidate.parent;self.fill_table(self.wall_table,self.wall_rows);self.wall_status.setText(wd['status'])
                try:study_baseline(wd,DEFAULT|self.config());self.baseline=candidate
                except Exception as e:self.wall_status.setText(wd['status']+' | Bulk rerun unavailable: '+str(e))
            self.root=p.parent;self.displayed=None;self.table.setRowCount(0);self.display(d);self.table.selectRow(len(self.bulk_rows)-1);self.go(5);self.result_tabs.setCurrentIndex(2);self.show_comparison()
        except Exception as e:QMessageBox.warning(self,'Cannot load results',str(e))
    def view(self):
        if not self.bulk_rows:return
        i=self.table.currentRow();i=i if i>=0 else len(self.bulk_rows)-1
        self.view_choice.blockSignals(True);self.view_choice.setCurrentIndex(i);self.view_choice.blockSignals(False)
        self.result_tabs.setCurrentIndex(1);self.choose_view(i)
    def tab_changed(self,index):
        if index==1:self.choose_view(self.view_choice.currentIndex())
        elif index==2:self.show_comparison()
    def show_comparison(self):
        if not self.bulk_rows:return
        try:self.compare.load_rows(self.bulk_rows,float(self.fields['density'].text()))
        except Exception as e:self.compare.clear();self.compare.note.setText('Cannot compare: '+str(e))
    def choose_view(self,i):
        if self.result_tabs.currentIndex()!=1 or not 0<=i<len(self.bulk_rows):return
        try:
            r=self.bulk_rows[i];p,_=solution_files(r['solution']);density=float(json.loads((Path(r['solution']).parent/'pipe.case').read_text())['density']) if (Path(r['solution']).parent/'pipe.case').is_file() else float(self.fields['density'].text())
            if self.viewer is None:self.viewer=AdaptiveResults();self.view_layout.addWidget(self.viewer,1)
            self.view_label.setText(r['cycle']+' | '+str(r['tets'])+' tetrahedra')
            if self.viewer.loaded_path!=p:self.viewer.load_cycle(p,density)
        except Exception as e:QMessageBox.warning(self,'Solution viewer',str(e))
    def paraview(self):
        i=self.table.currentRow();self.launch_paraview(i if i>=0 else len(self.bulk_rows)-1)
    def paraview_view(self):self.launch_paraview(self.view_choice.currentIndex())
    def paraview_wall(self):
        i=self.wall_table.currentRow();self.launch_paraview(i if i>=0 else len(self.wall_rows)-1,self.wall_rows)
    def launch_paraview(self,i,rows=None):
        rows=self.bulk_rows if rows is None else rows
        if not 0<=i<len(rows):return
        try:
            _,p=solution_files(rows[i]['solution']);exe=shutil.which('paraview')
            if not exe:
                exe=QFileDialog.getOpenFileName(self,'Select ParaView executable',str(Path.home()))[0]
            if not exe:return
            ok,_=QProcess.startDetached(exe,['--data='+str(p)])
            if not ok:raise RuntimeError('Could not start ParaView')
        except Exception as e:QMessageBox.warning(self,'ParaView',str(e))
    def open_wall_folder(self):
        if self.wall_root:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.wall_root)))
    def open_bulk_folder(self):
        if self.bulk_root:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.bulk_root)))
