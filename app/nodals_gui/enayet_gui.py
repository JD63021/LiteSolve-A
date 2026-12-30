# SPDX-License-Identifier: GPL-3.0-or-later
import os,sys,signal,shutil,subprocess
from pathlib import Path
from datetime import datetime
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QSplitter,QScrollArea,QPushButton,QLineEdit,QLabel,QTabWidget,QComboBox,QFileDialog,QPlainTextEdit,QCheckBox,QSizePolicy)
from PySide6.QtCore import Qt,QProcess,QTimer,QUrl,QSettings,QProcessEnvironment
from PySide6.QtGui import QDesktopServices,QPixmap
from .enayet import DEFAULT,RUN,VIS
from .unified_core import positive,integer,read,write
APP=Path(__file__).resolve().parents[1]
class Picture(QLabel):
    def __init__(self):
        super().__init__();self.setAlignment(Qt.AlignCenter);self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored)
        self.pic=None
    def showfile(self,path):
        self.pic=QPixmap(str(path));self.fit()
    def fit(self):
        if self.pic and not self.pic.isNull():self.setPixmap(self.pic.scaled(self.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation))
    def resizeEvent(self,e):
        super().resizeEvent(e);self.fit()

class EnayetWorkspace(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.folder=self.run_dir=self.reporting=self.stage=self.last=None
        self.cfg=QSettings('MathBridge','LiteSolve-A-Unified')
        self.proc=QProcess(self);self.post=QProcess(self)
        for p in (self.proc,self.post):
            p.setWorkingDirectory(str(APP));p.setProcessChannelMode(QProcess.MergedChannels)
            env=QProcessEnvironment.systemEnvironment()
            for k,v in [('PYTHONPATH',str(APP)),('OPENBLAS_NUM_THREADS','1'),('MKL_NUM_THREADS','1'),('PYTHONUNBUFFERED','1')]:env.insert(k,v)
            p.setProcessEnvironment(env)
            p.readyReadStandardOutput.connect(lambda p=p:self.output(p))
            p.errorOccurred.connect(lambda e,p=p:self.failed(p,e))
        self.proc.finished.connect(self.finish);self.post.finished.connect(self.reported)
        self.timer=QTimer(self);self.timer.setInterval(3000);self.timer.timeout.connect(self.follow);self.timer.start()
        main=QVBoxLayout(self)
        top=QLabel('Enayet 90° bend   •   VMFL030   •   Re 43,000');top.setProperty('font_scale',1.18);main.addWidget(top)
        main.addWidget(self.note('Full 3D   •   D = 1 m   •   Rc/D = 2.8   •   5D inlet and 15D outlet   •   Selectable inlet   •   BF3 Spalding'))
        split=QSplitter();main.addWidget(split,1)
        self.tabs=QTabWidget();split.addWidget(self.tabs)
        self.fields={};self.labels={}
        mesh=self.page('Mesh');self.method=QComboBox();self.method.addItems(['Structured • mirror symmetric','Gmsh 5 • layers + Delaunay']);mesh.addWidget(self.method)
        form=self.form(mesh)
        self.input(form,'height','First radial height [m]',DEFAULT['height'])
        yp=QHBoxLayout();mesh.addLayout(yp);self.yp=QLineEdit('50');yp.addWidget(QLabel('Centroid y⁺'));yp.addWidget(self.yp)
        self.button(yp,'Set height',self.setheight)
        self.advice=self.note('');mesh.addWidget(self.advice)
        self.groups=[]
        for labels in [dict(radial='Interior radial layers',circ='Around circumference',up='Upstream intervals',bend='Bend intervals',down='Downstream intervals'),dict(layers='Wall layers',ratio='Growth ratio',surface='Wall surface h [m]',bulk='Core h [m]',smoothing='Smoothing rings')]:
            w=QWidget();lay=QVBoxLayout(w);lay.setContentsMargins(0,0,0,0);frm=self.form(lay)
            for key,title in labels.items():self.input(frm,key,title,DEFAULT[key]-(key=='radial'))
            mesh.addWidget(w);self.groups.append(w)
        self.tip=self.note('');mesh.addWidget(self.tip)
        self.input(self.form(mesh),'cap','Tetrahedron limit',DEFAULT['cap'])
        self.button(mesh,'Generate mesh and preview',self.generate)
        row=QHBoxLayout();mesh.addLayout(row)
        self.button(row,'Reuse mesh…',self.reuse)
        self.button(row,'ParaView',lambda:self.paraview(False));mesh.addStretch()
        solve=self.page('Solver');solve.addWidget(self.note('GPU resident SIMPLE   •   k–τ SST   •   PMIS AMG'))
        self.engine=QComboBox()
        self.engine.addItem('PERF10 SIMPLE  •  Invariant  •  FP64 fields','perf10')
        self.engine.addItem('PERF13 SIMPLE  •  Legacy  •  FP32 fields','perf13')
        solve.addWidget(self.engine)
        self.model=QComboBox();self.model.addItems(['Original SST','Integrated production + destruction']);self.model.setCurrentIndex(0);solve.addWidget(self.model)
        from .enayet_inlet import discover
        self.inlet=QComboBox()
        for name,key in [('1/7 power law · uniform k and τ','power'),('Pipe 400D · axial velocity only','axial'),('Pipe 400D · axial velocity + k + τ','full')]:
            self.inlet.addItem(name,key)
        solve.addWidget(self.inlet)
        row=QHBoxLayout();solve.addLayout(row)
        self.pipe=QLineEdit(discover());self.pipe.setReadOnly(True)
        self.pipe.setPlaceholderText('Pipe43000 / comparison / sections.npz')
        row.addWidget(self.pipe)
        self.button(row,'Choose section…',self.choose_pipe)
        self.button(row,'Reload',self.load_pipe)
        self.pipe_note=self.note('');solve.addWidget(self.pipe_note)
        self.pipe_hash=None
        if os.getenv('LITESOLVE_ENAYET_PIPE'):self.inlet.setCurrentIndex(2)
        self.inlet.currentIndexChanged.connect(self.load_pipe)
        self.load_pipe()
        self.engineNote=self.note('')
        solve.addWidget(self.engineNote)
        self.engine.currentIndexChanged.connect(self.engine_changed)
        self.engine_changed()
        form=self.form(solve)
        for key,title in dict(tau_floor_s='Minimum τ [s]',gpu='GPU index',threads='CPU threads',outer='Maximum iterations',checkpoint='Checkpoint interval',vtu='VTU interval',outer_tol='Update tolerance',global_tol='Global tolerance').items():
            self.input(form,key,title,RUN[key])
        self.button(solve,'Validate without GPU',lambda:self.start_run('check'))
        self.button(solve,'Solve on GPU',lambda:self.start_run('solve'))
        self.button(solve,'Open latest VTU in ParaView',lambda:self.paraview(True));solve.addStretch()
        paths=self.page('Paths')
        for key,caption,default in [('out','Result folder',str(Path.home()/'Downloads/LiteSolve-A_Unified_results/Enayet')),('mesher','Gmsh 5 Python',os.getenv('LITESOLVE_MESH_PYTHON') or self.cfg.value('mesher_python',sys.executable)),('solver','Solver Python',os.getenv('LITESOLVE_SOLVER_PYTHON') or self.cfg.value('solver_python',sys.executable))]:
            paths.addWidget(QLabel(caption));row=QHBoxLayout();paths.addLayout(row)
            self.fields[key]=QLineEdit(str(self.cfg.value('enayet/'+key,default)));row.addWidget(self.fields[key]);self.button(row,'…',lambda key=key:self.browse(key))
        paths.addWidget(self.note('Each mesh gets a new folder. Repeating a solve on that mesh creates a separate run folder. The core size controls the interior target independently of the requested first height.'))
        paths.addStretch()
        right=QWidget();split.addWidget(right);side=QVBoxLayout(right)
        self.info=self.note('Example • structured grid, 8,748 tets. Generate or reuse a mesh to start.');side.addWidget(self.info)
        self.views=QTabWidget();side.addWidget(self.views,1);self.preview=Picture();self.chart=Picture()
        self.preview.showfile(Path(__file__).with_name('enayet_ref')/'example.png');self.chart.setText('Waiting for a saved checkpoint.')
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumBlockCount(3000)
        for w,name in [(self.preview,'Mesh'),(self.chart,'75° profile'),(self.log,'Run log')]:self.views.addTab(w,name)
        self.score=self.note('');side.addWidget(self.score)
        row=QHBoxLayout();side.addLayout(row)
        self.auto=QCheckBox('Follow checkpoints');self.auto.setChecked(True);row.addWidget(self.auto)
        self.button(row,'Refresh',lambda:self.compare(self.run_dir))
        self.button(row,'Saved run…',self.saved)
        row=QHBoxLayout();side.addLayout(row)
        self.button(row,'Open folder',lambda:self.openfile(''))
        self.button(row,'Profile CSV',lambda:self.openfile('markers75.csv'))
        self.button(row,'Stop',self.stop)
        self.status=self.note('Ready');main.addWidget(self.status)
        self.method.currentIndexChanged.connect(self.changed)
        for k in ['height','circ','radial','up','bend','down','ratio','layers','bulk','surface','cap','smoothing']:self.fields[k].textChanged.connect(self.hint)
        self.changed();split.setSizes([490,780]);split.setChildrenCollapsible(False)
        folder=os.environ.get('LITESOLVE_ENAYET_MESH')
        if folder:self.guard(lambda:self.reuse(folder))
        elif os.environ.get('LITESOLVE_ENAYET_TETS'):
            self.guard(lambda:self.reuse_by_size(int(os.environ['LITESOLVE_ENAYET_TETS'])))
    def note(self,text):
        w=QLabel(text);w.setWordWrap(True);w.setTextFormat(Qt.PlainText);w.setTextInteractionFlags(Qt.TextSelectableByMouse);return w
    def page(self,name):
        w=QWidget();sc=QScrollArea();sc.setWidgetResizable(True);sc.setWidget(w);self.tabs.addTab(sc,name);return QVBoxLayout(w)
    def form(self,lay):
        f=QFormLayout();f.setRowWrapPolicy(QFormLayout.WrapLongRows);lay.addLayout(f);return f
    def input(self,f,key,title,value):
        box=QLineEdit(str(value));box.setMinimumWidth(92);self.fields[key]=box;self.labels[key]=title;f.addRow(title,box)
    def button(self,lay,title,fn):
        b=QPushButton(title);b.clicked.connect(lambda _=False:self.guard(fn));lay.addWidget(b)
    def guard(self,fn):
        try:fn()
        except Exception as e:self.status.setText(str(e));self.log.appendPlainText(str(e))
    def browse(self,k):
        val=QFileDialog.getExistingDirectory(self,'Output folder') if k=='out' else QFileDialog.getOpenFileName(self,'Python interpreter')[0]
        if val:self.fields[k].setText(val)
    def changed(self,*args):
        i=self.method.currentIndex()
        for j,w in enumerate(self.groups):w.setVisible(i==j)
        self.tip.setText('Set core h smaller to refine. Gmsh 5 inserts the wall layers and splits them into conforming tets. The mesh is unstructured.' if i else 'One wall layer plus the interior layers. Remaining heights follow a geometric series. Use multiples of 4 around the pipe and 6 through the bend.')
        self.hint()
    def val(self,k):
        v=self.fields[k].text().strip()
        if k=='gpu' and v=='0':return 0
        if type(DEFAULT.get(k,RUN.get(k)))==int:
            lo,hi={'gpu':(0,63),'circ':(8,2048),'radial':(1,80),'up':(2,5000),'bend':(6,6000),'down':(4,5000),'layers':(1,30),'smoothing':(1,50),'cap':(100,10000000),'outer':(4,100000),'threads':(1,256)}.get(k,(1,100000))
            return integer(v,self.labels[k],lo,hi)
        return positive(v,self.labels[k])
    def geom(self):
        g=self.method.currentIndex()
        keys=['height','cap']+(['layers','ratio','surface','bulk','smoothing'] if g else ['radial','circ','up','bend','down'])
        r={k:self.val(k) for k in keys}
        if g:
            if r['ratio']<1 or r['ratio']>3:raise ValueError('Use growth from 1 to 3.')
        else:
            r['radial']+=1
            if r['circ']%4 or r['bend']%6:raise ValueError('Circumference must divide by 4 and bend count by 6.')
        return dict(r,method='gmsh' if g else 'structured')
    def projection(self):
        import math
        return 1. if self.method.currentIndex() else math.cos(math.pi/self.val('circ'))
    def setheight(self):
        self.fields['height'].setText(str(4*VIS*positive(self.yp.text(),'Target y⁺')/self.projection()))
    def hint(self,*args):
        try:
            r=self.geom();s=f"Estimated centroid y⁺ ≈ {r['height']*self.projection()/4/VIS:.1f}"
            if self.method.currentIndex():s+=f"   •   Total layer height {r['height']*sum(r['ratio']**j for j in range(r['layers'])):.4g} m"
            else:s+=f"   •   {3*r['circ']*(2*r['radial']-1)*(r['up']+r['bend']+r['down']):,} tets"
        except Exception as e:s=str(e)
        self.advice.setText(s)
    def path(self,k):return Path(self.fields[k].text().strip()).expanduser().absolute()
    def busy(self):return any(p.state()!=QProcess.NotRunning for p in (self.proc,self.post))
    def generate(self):
        if self.busy():raise ValueError('Wait for the current job.')
        r=self.geom();self.folder=None;self.run_dir=None;self.last=None
        self.dest=self.path('out')/(r['method']+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        self.dest.mkdir(parents=True);write(self.dest/'request.json',r)
        self.preview.pic=None;self.preview.clear();self.info.setText('Generating mesh…');self.score.clear();self.chart.pic=None;self.chart.clear()
        self.launch('mesh',self.dest,str(self.path('mesher')) if self.method.currentIndex() else sys.executable)
    def reuse_by_size(self,count):
        matches=[]
        for meta in self.path('out').glob('gmsh_*/mesh.json'):
            try:
                if read(meta).get('tets')==count and (meta.parent/'mesh.npz').is_file():
                    matches.append(meta.parent)
            except (OSError,ValueError):
                continue
        if len(matches)!=1:
            raise ValueError(f'Found {len(matches)} Gmsh meshes with {count:,} tets. Select the folder with Reuse mesh…')
        self.reuse(matches[0])
        self.status.setText('Loaded '+str(self.folder))
    def reuse(self,folder=None):
        if self.busy():raise ValueError('Wait for the current job.')
        raw=folder or QFileDialog.getExistingDirectory(self,'Select an Enayet mesh or run folder',str(self.path('out')))
        if not raw:return
        d=Path(raw)
        if (d/'case.json').exists():d=d.parent
        if not all((d/k).is_file() for k in ['request.json','mesh.json','mesh.npz','mesh.png']):raise ValueError('Choose a mesh created by this Enayet benchmark.')
        r=read(d/'request.json')
        self.method.setCurrentIndex(int(r['method']=='gmsh'))
        for key,val in r.items():
            if key!='method':self.fields[key].setText(str(val-1 if key=='radial' else val))
        self.dest=d;self.run_dir=None;self.last=None;self.score.clear();self.chart.pic=None;self.chart.clear()
        self.stage='mesh';self.finish(0);self.tabs.setCurrentIndex(1)
    def choose_pipe(self):
        path=QFileDialog.getOpenFileName(self,'Select Pipe43000 report',self.pipe.text() or str(Path.home()/'Downloads/Pipe43000/results'),'Pipe sections (*.npz)')[0]
        if path:
            self.pipe.setText(path)
            self.engine.setCurrentIndex(0)
            if not self.inlet.currentIndex():self.inlet.setCurrentIndex(2)
            else:self.load_pipe()
    def load_pipe(self,*args):
        from .enayet_inlet import snapshot
        self.pipe_hash=None
        self.pipe.setToolTip(self.pipe.text())
        if not self.inlet.currentIndex():
            self.pipe_note.setText('Using the original 1/7 inlet.')
            return
        try:
            if not self.pipe.text():raise ValueError('Select comparison/sections.npz from Pipe43000.')
            meta,*_=snapshot(self.pipe.text())
            self.pipe_hash=meta['sha256']
            self.pipe_note.setText(f"400D · {meta['model']} · {meta['status']} step {meta['step']} · azimuthal mean · flux matched to Re 43,000")
        except Exception as e:
            self.pipe_note.setText('Cannot load pipe inlet. '+str(e))
    def engine_changed(self,*args):
        invariant=self.engine.currentData()=='perf10'
        if not invariant:self.inlet.setCurrentIndex(0)
        self.inlet.setEnabled(invariant)
        quadrature='Symmetric degree-6 wall quadrature.' if invariant else 'Legacy metric and Duffy quadrature.'
        self.engineNote.setText(quadrature+' Integrated P and D changes only the wall-adjacent k budget. Both models use centroid Spalding and the same τ equation.')
    def start_run(self,mode):
        if self.busy():raise ValueError('Wait for the current job.')
        if not self.folder or self.geom()!=read(self.folder/'request.json'):raise ValueError('Generate the mesh for the current settings first.')
        s={k:self.val(k) for k in RUN if k!='integrated_budget'}
        s['engine']=self.engine.currentData()
        s['inlet_kind']=self.inlet.currentData()
        if s['inlet_kind']!='power':
            if not self.pipe_hash:raise ValueError('Choose a valid Pipe43000 section first.')
            s.update(pipe_path=self.pipe.text(),pipe_hash=self.pipe_hash)
        s['integrated_budget']=bool(self.model.currentIndex());write(self.folder/'settings.json',s)
        if mode=='solve':
            self.run_pattern='solution_'+s['engine']+'_simple_*'
            self.old=set(self.folder.glob(self.run_pattern))
            self.run_dir=None;self.last=None;self.auto.setChecked(True);self.score.clear();self.chart.pic=None;self.chart.setText('Waiting for first checkpoint.')
        self.launch(mode,self.folder,str(self.path('solver')))
    def launch(self,mode,d,python):
        if not Path(python).is_file():raise ValueError('Check Python on the Paths tab. Missing '+python)
        for k in ('out','mesher','solver'):self.cfg.setValue('enayet/'+k,str(self.path(k)))
        self.stage=mode;self.status.setText(mode+' • '+str(d));self.views.setCurrentIndex(2);self.log.clear()
        self.proc.start('setsid',[python,'-u','-m','nodals_gui.enayet',mode,str(d)])
    def output(self,p):
        t=bytes(p.readAllStandardOutput()).decode(errors='replace')
        if t:self.log.appendPlainText(t.rstrip())
    def failed(self,p,e):
        if e==QProcess.FailedToStart:self.status.setText(p.errorString());self.stage=None
    def finish(self,code,*args):
        if self.proc.isOpen():self.output(self.proc)
        job=self.stage;self.stage=None
        if job=='mesh' and not code:
            self.folder=self.dest;info=read(self.folder/'mesh.json')
            ys=info['estimated_yplus']
            self.info.setText(f"{info['tets']:,} tets   •   {info['nodes']:,} nodes   •   Minimum quality {info['min_quality']:.3f}\nEstimated centroid y⁺   min / median / max   {ys[0]:.1f} / {ys[1]:.1f} / {ys[2]:.1f}")
            self.preview.showfile(self.folder/'mesh.png');self.views.setCurrentIndex(0)
            self.status.setText('Mesh ready. Select Solver to check or run.')
        elif job=='check' and not code:self.status.setText('Mesh and solver settings passed validation.')
        elif job=='solve':
            self.follow(True);self.status.setText('Solver exited with code '+str(code)+' • See run log and checkpoint status.')
        else:self.status.setText('Stopped or failed. See the run log.');self.views.setCurrentIndex(2)
    def follow(self,force=False):
        if self.post.state()!=QProcess.NotRunning or not (self.auto.isChecked() or force):return
        if self.folder and (self.stage=='solve' or force):
            dirs=sorted(self.folder.glob(self.run_pattern))
            if dirs and (self.run_dir or dirs[-1] not in getattr(self,'old',())):self.run_dir=dirs[-1]
        d=self.run_dir
        if d and (d/'checkpoint.npz').is_file():
            stamp=(d,(d/'checkpoint.npz').stat().st_mtime_ns,(d/'result.json').is_file())
            if force or self.last!=stamp:self.last=stamp;self.guard(lambda:self.compare(d))
    def compare(self,d):
        if not d or not (d/'checkpoint.npz').is_file():raise ValueError('Waiting for a checkpoint. You can also open a saved run.')
        if self.post.state()!=QProcess.NotRunning:return
        self.reporting=d
        self.post.start(sys.executable,['-m','nodals_gui.enayet','report',str(d)])
    def reported(self,code,*args):
        self.output(self.post)
        if code:self.status.setText('Profile unavailable. See run log.');return
        d=self.reporting;v=read(d/'summary75.json');self.chart.showfile(d/'Enayet75.png')
        self.score.setText(f"{v['engine']}  •  {v['model']}  •  {v['status']}  •  Step {v['step']}  •  y⁺ {v['yplus']:.2f}  •  RMSE [m/s]   Enayet {v['rmse_exp']:.5f}   Fluent {v['rmse_fluent']:.5f}\n{v.get('inlet','1/7')}  •  Speed at 0.6988D {v['dip_speed']:.4f}   •   Recovery {v['recovery']:+.4f} m/s (measured +0.1210)")
        self.views.setCurrentIndex(1)
    def saved(self):
        if self.busy():raise ValueError('Wait for the active job to finish.')
        s=QFileDialog.getExistingDirectory(self,'Select an Enayet solver run containing checkpoint.npz',str(self.path('out')))
        if s:
            d=Path(s)
            if not (d/'checkpoint.npz').is_file():raise ValueError('Select the solver run containing checkpoint.npz.')
            if read(d/'case.json').get('benchmark_spec',{}).get('id')!='enayet_vmfl030':raise ValueError('Select a VMFL030 result.')
            self.run_dir=d;self.last=None;self.follow()
            if not self.auto.isChecked():self.compare(d)
    def openfile(self,file):
        p=self.run_dir or self.folder
        if not p or not (p/file).exists():raise ValueError('No output available yet.')
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p/file)))
    def paraview(self,solution):
        if solution:
            files=sorted((self.run_dir/'vtu').glob('*.vtu')) if self.run_dir else []
            p=files[-1] if files else None
        else:p=self.folder/'mesh.vtu' if self.folder else None
        if not p or not p.is_file():raise ValueError('No VTU available yet.')
        if shutil.which('paraview'):subprocess.Popen(['paraview',str(p)])
        else:QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))
    def stop(self):
        if self.proc.state()==QProcess.Running:
            try:os.killpg(self.proc.processId(),signal.SIGTERM)
            except ProcessLookupError:self.proc.terminate()
