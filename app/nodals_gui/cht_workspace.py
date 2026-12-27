"""Independent Spherex GPU workflow. No changes to the CPU workspace or solver."""
import json,sys,codecs,os
from pathlib import Path
from PySide6.QtCore import QProcess,QProcessEnvironment,QSettings,QTimer
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLineEdit,QPushButton,QFileDialog,QLabel,QPlainTextEdit,QTabWidget,QSpinBox,QMessageBox,QScrollArea)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT
from . import cht_core as c
from .workspace import Results
from .readability import scroll_plot

class CHTWorkspace(QWidget):
    def __init__(self,parent):
        super().__init__(parent);self.owner=parent;self.settings=QSettings('MathBridge','LiteSolve-NodalS');self.proc=QProcess(self);self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels);self.proc.readyReadStandardOutput.connect(self.read_output);self.proc.finished.connect(self.finished);self.proc.errorOccurred.connect(self.error);self.active=None;self.run=None;self.expected=None;self.export_file=None;self.pending='';self.signature=None;self.thermal_run=None;self.flow_history_run=None;self.history_limit={};self.flow_signature=None;self.history_mode='saved'
        outer=QVBoxLayout(self);self.tabs=QTabWidget();outer.addWidget(self.tabs);self.status=QLabel('Existing Spherex backend — mesh, frozen-flow CHT or saved snapshot.');self.status.setWordWrap(True);outer.addWidget(self.status)
        self.controls=QWidget();v=QVBoxLayout(self.controls);form=QFormLayout();form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows);v.addLayout(form);home=Path.home();default=home/'NodalS_LITE_THERMAL/turbulence/nodals_lite'
        self.root=self.path(form,'Thermal GPU solver folder','cht_root',str(default),True);self.python=self.path(form,'Thermal solver Python','cht_python',str(home/'miniconda3/bin/python') if (home/'miniconda3/bin/python').is_file() else str(parent.python.text()))
        self.flow_case=self.path(form,'T10A flow template','cht_flow_case',str(default/'cases/spherex_T10A.case'));self.thermal_case=self.path(form,'Advective thermal template','cht_thermal_case',str(default/'cases/spherex_T10B_advective.case'))
        self.cad={n:self.path(form,n+' STEP','cht_step_'+n,str(home/'Downloads'/f)) for n,f in zip(c.REGIONS,('spherex-fluid1.step','spherex-fluid2.step','spherex-wall.step'))}
        self.flow_run=self.path(form,'Existing matched mesh/flow run','cht_flow_run',str(default/'results/spherex_T10A_20261215_092612_5498'),True)
        self.hot=self.path(form,'Exact hot flow checkpoint','cht_hot_cp',str(default/'results/spherex_hot_centroid_20261215_130421_191989/checkpoints/it_001500.npz'));self.cold=self.path(form,'Exact cold flow checkpoint','cht_cold_cp',str(default/'results/spherex_cold_centroid_20261215_140201_252337/checkpoints/it_001000.npz'))
        box=QWidget();b=QHBoxLayout(box);b.setContentsMargins(0,0,0,0);self.hot_min=QSpinBox();self.cold_min=QSpinBox()
        for w,k,val in ((self.hot_min,'cht_hot_min',1500),(self.cold_min,'cht_cold_min',1000)):
            w.setRange(0,10000000);w.setValue(int(self.settings.value(k,val)));w.valueChanged.connect(lambda x,key=k:self.settings.setValue(key,x));b.addWidget(w)
        form.addRow('Minimum checkpoint iterations (hot / cold)',box)
        self.saved=self.path(form,'Saved thermal result folder','cht_saved',str(default/'results/spherex_T10B_advective_20261215_152523_292908'),True)
        self.mesh_run=self.path(form,'Mesh preview folder (separate from old flow)','cht_mesh_run','',True)
        self.history_edits={n:self.path(form,n+' residual history folder','cht_history_'+n,str(default/'results'/f),True) for n,f in zip(c.REGIONS[:2],('spherex_hot_centroid_20261215_130421_191989','spherex_cold_centroid_20261215_140201_252337'))}
        for label,cb in [('Preview STEP surfaces',self.preview_cad),('Load flow + thermal JSON templates',self.templates),('Use single GPU (edit flow JSON)',self.single_gpu),('Mesh STEP solids only',lambda:self.start_flow(True)),('Fresh mesh + GPU flow (long run)',lambda:self.start_flow(False)),('Solve thermal from exact flow checkpoints',self.start_thermal),('Load saved flow + thermal convergence',self.open_convergence),('Open saved CHT result (zero iterations)',self.open_saved),('Export thermal checkpoint (zero iterations)',lambda:self.start_export(True)),('View saved three-region mesh',lambda:self.start_export(False))]:
            btn=QPushButton(label);btn.clicked.connect(cb);v.addWidget(btn)
        scope=QLabel('Scope: original Spherex CAD arrangement and port classifier. No generic multi-region CAD BC editor yet. Thermal solve starts from initial T, not saved T. New jobs use new directories.');scope.setWordWrap(True);v.addWidget(scope)
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(self.controls);self.tabs.addTab(scroll,'CHT setup')
        self.flow_json=QPlainTextEdit();self.thermal_json=QPlainTextEdit();self.tabs.addTab(self.flow_json,'Flow JSON');self.tabs.addTab(self.thermal_json,'Thermal JSON')
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumBlockCount(15000);self.tabs.addTab(self.log,'Job log')
        panel=QWidget();pl=QVBoxLayout(panel);self.summary=QLabel('No thermal result selected.');self.summary.setWordWrap(True);pl.addWidget(self.summary);self.fig=Figure(figsize=(9,6));self.canvas=FigureCanvasQTAgg(self.fig);pl.addWidget(NavigationToolbar2QT(self.canvas,panel))
        pl.addWidget(scroll_plot(self.canvas,950,680),1);self.tabs.addTab(panel,'Thermal convergence');self.thermal_panel=panel
        self.flow_panel=QWidget();fl=QVBoxLayout(self.flow_panel);self.flow_note=QLabel('Load existing hot and cold residual histories.');self.flow_note.setWordWrap(True);fl.addWidget(self.flow_note);self.flow_fig=Figure(figsize=(11,7));self.flow_canvas=FigureCanvasQTAgg(self.flow_fig);fl.addWidget(NavigationToolbar2QT(self.flow_canvas,self.flow_panel));fl.addWidget(scroll_plot(self.flow_canvas,1300,760),1);self.tabs.addTab(self.flow_panel,'Flow convergence')
        self.mesh_view=Results(cht=True);self.tabs.addTab(self.mesh_view,'CAD / mesh preview')
        self.results=Results(cht=True);self.tabs.addTab(self.results,'CHT visualization')
        self.timer=QTimer(self);self.timer.setInterval(1800);self.timer.timeout.connect(self.refresh);self.timer.start()
        # Migrate an old GUI mesh-only selection without altering saved run files.
        old=Path(self.flow_run.text()).expanduser();saved=Path(self.saved.text()).expanduser()
        if (old/'mesh_audit.json').is_file() and not (old/'hot.case').is_file():
            if not self.mesh_run.text():self.mesh_run.setText(str(old))
            source,_=c.saved_metadata(saved)
            if source and (Path(source).expanduser()/'hot.case').is_file():self.flow_run.setText(str(Path(source).expanduser()))
    def path(self,form,label,key,default,folder=False):
        box=QWidget();row=QHBoxLayout(box);row.setContentsMargins(0,0,0,0);edit=QLineEdit(str(self.settings.value(key,default)));row.addWidget(edit,1);btn=QPushButton('Browse');row.addWidget(btn)
        def browse():
            p=QFileDialog.getExistingDirectory(self,label,edit.text()) if folder else QFileDialog.getOpenFileName(self,label,edit.text())[0]
            if p:edit.setText(p)
        btn.clicked.connect(browse);edit.textChanged.connect(lambda x:self.settings.setValue(key,x));form.addRow(label,box);return edit
    def busy(self):return self.proc.state()!=QProcess.ProcessState.NotRunning
    def guard(self):
        if self.busy() or self.owner.proc.state()!=QProcess.ProcessState.NotRunning or self.owner.geometry.busy():raise ValueError('Another job is active. Let it finish first.')
    def failure(self,e):QMessageBox.critical(self,'CHT error',str(e))
    def templates(self):
        try:
            self.guard();f=c.read_json(c.existing(self.flow_case.text()));t=c.read_json(c.existing(self.thermal_case.text()));self.flow_json.setPlainText(json.dumps(f,indent=2));self.thermal_json.setPlainText(json.dumps(t,indent=2));
            for n in c.REGIONS:self.cad[n].setText(str(Path(f['step_files'][n]).expanduser()))
            self.tabs.setCurrentWidget(self.flow_json);self.status.setText('Templates loaded; edit JSON as needed. Original files stay unchanged.')
        except Exception as e:self.failure(e)
    def single_gpu(self):
        try:
            self.guard();f=self.config(False);f['parallel_flow']=False;f['hot']['gpu']='0';f['cold']['gpu']='0';self.flow_json.setPlainText(json.dumps(f,indent=2));self.status.setText('Fresh flow jobs will run sequentially on GPU 0.')
        except Exception as e:self.failure(e)
    def config(self,thermal):
        ed=self.thermal_json if thermal else self.flow_json;path=self.thermal_case if thermal else self.flow_case
        return json.loads(ed.toPlainText()) if ed.toPlainText().strip() else c.read_json(c.existing(path.text()))
    def launch(self,kind,program,args,cwd,prefix=None,export=None):
        program=os.path.abspath(os.path.expanduser(program.strip().strip('"').strip("'")))
        cwd=Path(cwd).expanduser().resolve()
        if not os.path.isfile(program) or not os.access(program,os.X_OK):raise ValueError(f'Python executable missing or not executable: {program!r}')
        if not cwd.is_dir():raise ValueError(f'Working directory missing: {str(cwd)!r}')
        self.active=kind;self.run=None;self.expected=prefix;self.export_file=export;self.pending='';self.decoder=codecs.getincrementaldecoder('utf-8')(errors='replace');self.log.clear();self.tabs.setCurrentWidget(self.log);self.status.setText('Starting '+kind);self.controls.setEnabled(False);self.flow_json.setEnabled(False);self.thermal_json.setEnabled(False)
        env=QProcessEnvironment.systemEnvironment()
        for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):env.insert(k,'1')
        bridge="import os,sys; print('EXEC:', repr(sys.argv[1:]), flush=True); os.execv(sys.argv[1], sys.argv[1:])"
        self.log.appendPlainText(f'GUI Python: {sys.executable!r}\nSolver Python: {program!r}\nWorking directory: {str(cwd)!r}\nArguments: {args!r}')
        self.proc.setProcessEnvironment(env);self.proc.setWorkingDirectory(str(cwd));self.proc.setProgram(sys.executable);self.proc.setArguments(['-u','-c',bridge,program,*args]);self.proc.start()
    def preview_cad(self):
        try:
            self.guard();paths=[str(c.existing(self.cad[n].text())) for n in c.REGIONS];project=c.new_project();dst=project/'cad_preview.vtu';self.launch('CAD surface preview',sys.executable,['-u','-m','nodals_gui.cht_cad',*paths,str(dst)],Path(__file__).resolve().parent.parent,export=dst)
        except Exception as e:self.failure(e)
    def saved_convergence(self,r):
        self.thermal_run=r;source,limits=c.saved_metadata(r);self.flow_history_run=Path(source).expanduser() if source else None
        if self.flow_history_run and not self.flow_history_run.is_absolute():self.flow_history_run=Path(self.root.text()).expanduser()/self.flow_history_run
        self.history_mode='saved';self.history_limit=limits;self.signature=None;self.flow_signature=None;self.refresh()
    def open_convergence(self):
        try:
            self.guard();r=Path(self.saved.text()).expanduser().resolve()
            if not r.is_dir():raise ValueError('Saved thermal folder missing: '+str(r))
            self.saved_convergence(r);self.tabs.setCurrentWidget(self.flow_panel)
        except Exception as e:self.failure(e)
    def refresh_flow(self):
        paths={}
        for n,edit in self.history_edits.items():
            if self.history_mode=='saved':paths[n]=c.history_file(edit.text()) or c.regional_history(self.flow_history_run,n)
            else:paths[n]=c.regional_history(self.flow_history_run,n)
        sig=tuple((str(p),p.stat().st_mtime_ns if p and p.is_file() else 0,self.history_limit.get(n)) for n,p in paths.items())
        if sig==self.flow_signature:return
        rows={n:c.history_rows(p,self.history_limit.get(n)) for n,p in paths.items()};c.plot_flow(self.flow_fig,rows);self.flow_canvas.draw_idle();self.flow_signature=sig
        notes=[]
        for n,p in paths.items():
            cap=self.history_limit.get(n);notes.append(f'{n}: {p or "history not found — select original run folder"} | {len(rows[n])} reports'+(f' | through saved iteration {cap}' if cap is not None else ''))
        self.flow_note.setText('Selected histories (not a new solve; check run provenance):\n'+'\n'.join(notes))
    def start_flow(self,mesh_only):
        try:
            self.guard();root,script=c.solver(self.root.text(),'RUN_SPHEREX.py');project=c.new_project();cfg=c.flow_config(root,self.config(False),{n:w.text() for n,w in self.cad.items()},project);case=c.save_case(project/'flow.case',cfg)
            self.launch('mesh only' if mesh_only else 'fresh mesh and flow',self.python.text(),['-u',str(script),str(case)]+(['--mesh-only'] if mesh_only else []),root,cfg['output'])
        except Exception as e:self.failure(e)
    def start_thermal(self):
        try:
            self.guard();root,_=c.solver(self.root.text(),'THERMAL_SPHEREX_ADVECTIVE.py');project=c.new_project();cfg=c.thermal_config(self.config(True),self.flow_run.text(),project);case=c.save_case(project/'thermal.case',cfg);args=c.thermal_args(root,case,self.flow_run.text(),self.hot.text(),self.cold.text(),self.hot_min.value(),self.cold_min.value());self.launch('thermal solve (initial temperature)',self.python.text(),args,root,cfg['output'])
        except Exception as e:self.failure(e)
    def open_saved(self):
        try:
            self.guard();r=Path(self.saved.text()).expanduser().resolve();self.saved_convergence(r);self.results.run=r;p=r/'CHT_complete.vtu'
            if p.is_file():self.tabs.setCurrentWidget(self.results);self.results.load(p);self.status.setText('Saved result selected — zero solver iterations.')
            else:self.start_export(True)
        except Exception as e:self.failure(e)
    def start_export(self,thermal):
        try:
            self.guard();r=Path(self.saved.text() if thermal else (self.mesh_run.text() or self.flow_run.text())).expanduser().resolve();project=c.new_project();dst=project/('saved_temperature.vtu' if thermal else 'region_mesh.vtu');args=['-u','-m','nodals_gui.cht_snapshot',str(r),str(dst)]+(['--thermal'] if thermal else []);self.launch('thermal snapshot export' if thermal else 'mesh preview export',sys.executable,args,Path(__file__).resolve().parent.parent,export=dst)
            if thermal:self.saved_convergence(r)
        except Exception as e:self.failure(e)
    def line(self,line):
        self.log.appendPlainText(line)
        if self.expected:
            try:
                r=c.output_path(line,self.expected)
                if r:
                    self.run=r;self.status.setText('Running: '+r.name)
                    if self.active.startswith('thermal solve'):self.thermal_run=r;self.signature=None
                    elif self.active=='fresh mesh and flow':self.flow_history_run=r;self.history_mode='live';self.history_limit={};self.flow_signature=None
            except (OSError,ValueError) as e:self.log.appendPlainText(str(e))
    def read_output(self):
        if not hasattr(self,'decoder'):return
        self.pending+=self.decoder.decode(bytes(self.proc.readAllStandardOutput()));ls=self.pending.split('\n');self.pending=ls.pop()
        for l in ls:self.line(l.rstrip('\r'))
    def unlock(self):
        self.controls.setEnabled(True);self.flow_json.setEnabled(True);self.thermal_json.setEnabled(True)
    def error(self,*_):
        self.status.setText(self.proc.errorString());self.log.appendPlainText('QProcess error: '+self.proc.errorString())
        if not self.busy():self.unlock()
    def finished(self,code,exit_status):
        self.read_output()
        if self.pending:self.line(self.pending);self.pending=''
        self.unlock();self.refresh()
        if code!=0:self.status.setText(f'Job failed/incomplete (exit {code}); inspect log.');return
        if self.export_file and self.export_file.is_file():
            view=self.results if self.active=='thermal snapshot export' else self.mesh_view
            view.run=self.export_file.parent;self.tabs.setCurrentWidget(view);view.load(self.export_file);self.status.setText('Read-only preview/export completed — zero solver iterations.');return
        if self.run and self.active in ('mesh only','fresh mesh and flow'):
            self.mesh_run.setText(str(self.run))
            if self.active=='mesh only':
                # Preserve the old flow and thermal references when generating a new mesh.
                self.status.setText('Mesh complete — opening mesh preview. Original solution references preserved.')
                self.start_export(False);return
            else:
                self.flow_run.setText(str(self.run))
                # Never carry checkpoints from a different mesh to a new job.
                self.hot.clear();self.cold.clear();self.hot_min.setValue(0);self.cold_min.setValue(0)
                try:
                    import numpy as np
                    paths=c.read_json(self.run/'flow_runs.json')
                    for path,edit,minimum in zip(paths,(self.hot,self.cold),(self.hot_min,self.cold_min)):
                        cp=c.existing(Path(path)/'checkpoint.npz');edit.setText(str(cp))
                        with np.load(cp,allow_pickle=False) as d:minimum.setValue(int(d['it']))
                except (OSError,ValueError,KeyError,TypeError):self.log.appendPlainText('Select the new hot/cold checkpoints manually.')
            self.status.setText('Flow job finished — inspect flow convergence and quality.');self.tabs.setCurrentWidget(self.flow_panel);return
        if self.run and self.active.startswith('thermal solve'):
            self.saved.setText(str(self.run));self.results.run=self.run;self.status.setText('Thermal job finished; review thermal_pass and energy balance.')
            if (self.run/'CHT_complete.vtu').is_file():self.tabs.setCurrentWidget(self.results);self.results.load(self.run/'CHT_complete.vtu')
            else:self.tabs.setCurrentWidget(self.thermal_panel)
            return
        self.status.setText('Job exited; expected output not found. Inspect log.')
    def refresh(self):
        try:self.refresh_flow()
        except (OSError,ValueError,TypeError):pass
        if not self.thermal_run:return
        r=self.thermal_run
        try:
            sig=tuple((r/n).stat().st_mtime_ns if (r/n).exists() else 0 for n in ('thermal_history.json','thermal_result.json'))
            if sig==self.signature:return
            rows=c.thermal_rows(r);c.plot(self.fig,rows);self.canvas.draw_idle();self.signature=sig
            if sig[1]:
                d=c.read_json(r/'thermal_result.json');fl=d.get('flow',{});self.summary.setText(f"{r.name} | Algebraic pass: {d.get('algebraic_pass','not recorded')} | Thermal/energy pass: {d.get('thermal_pass')} | Heat duty hot→solid: {d.get('hot_to_solid_W')} W | solid→cold: {d.get('solid_to_cold_W')} W | Hot outlet: {fl.get('hot',{}).get('Tout_K')} K | Cold outlet: {fl.get('cold',{}).get('Tout_K')} K")
            elif rows:self.summary.setText(f'{r.name}: thermal correction {rows[-1].get("update")}')
        except (OSError,ValueError,TypeError):pass
