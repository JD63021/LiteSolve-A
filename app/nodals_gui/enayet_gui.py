# SPDX-License-Identifier: GPL-3.0-or-later
import os,sys,signal,shutil,subprocess
from pathlib import Path
from datetime import datetime
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QSplitter,QScrollArea,QPushButton,QLineEdit,QLabel,QTabWidget,QComboBox,QFileDialog,QPlainTextEdit,QCheckBox,QSizePolicy)
from PySide6.QtCore import Qt,QProcess,QTimer,QUrl,QSettings,QProcessEnvironment
from PySide6.QtGui import QDesktopServices,QPixmap
from .enayet import DEFAULT,RUN,VIS
from .enayet_ogrid import DEFAULTS as OGRID,layout as ogrid_layout
from .enayet_hybrid import DEFAULTS as HYBRID,sizes as hybrid_sizes
METHODS=('structured','gmsh','ogrid','hybrid')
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
        top=QLabel('Enayet 90° bend   •   Re 43,000');top.setProperty('font_scale',1.18);main.addWidget(top)
        main.addWidget(self.note('Full 3D   •   D = 1 m   •   Rc/D = 2.8   •   5D inlet and 15D outlet   •   Selectable inlet   •   BF3 Spalding'))
        split=QSplitter();main.addWidget(split,1)
        self.tabs=QTabWidget();split.addWidget(self.tabs)
        self.fields={};self.labels={}
        mesh=self.page('Mesh');self.method=QComboBox();self.method.addItems(['Structured • mirror symmetric','Gmsh 5 • layers + Delaunay','O-grid • square core + graded rings','Hybrid • Delaunay bend and outlet']);mesh.addWidget(self.method)
        form=self.form(mesh)
        self.input(form,'height','First radial height [m]',DEFAULT['height'])
        yp=QHBoxLayout();mesh.addLayout(yp);self.yp=QLineEdit('50');yp.addWidget(QLabel('Centroid y⁺'));yp.addWidget(self.yp)
        self.button(yp,'Set height',self.setheight)
        self.advice=self.note('');mesh.addWidget(self.advice)
        self.groups=[]
        for labels in [dict(radial='Interior radial layers',circ='Around circumference',up='Upstream intervals',bend='Bend intervals',down='Downstream intervals'),dict(layers='Wall layers',ratio='Growth ratio',surface='Wall surface h [m]',bulk='Core h [m]',smoothing='Smoothing rings'),
                       dict(core='Core cells per side',box='Core width [m]',rings='Rings including wall',o_up='Upstream intervals',o_bend='Bend intervals',o_down='Downstream intervals')]:
            w=QWidget();lay=QVBoxLayout(w);lay.setContentsMargins(0,0,0,0);frm=self.form(lay)
            for key,title in labels.items():self.input(frm,key,title,OGRID[key] if key in OGRID else DEFAULT[key]-(key=='radial'))
            if 'core' in labels:
                choices=QHBoxLayout();lay.addLayout(choices)
                for name,counts in [('Coarse',(4,12,18,30)),('Medium',(6,24,36,60)),('Fine',(12,48,72,120))]:
                    self.button(choices,name,lambda counts=counts:self.ogrid_preset(counts))
            mesh.addWidget(w);self.groups.append(w)
        self.hyBox=QWidget()
        hy=QVBoxLayout(self.hyBox)
        hy.setContentsMargins(0,0,0,0)
        self.extent=QComboBox()
        for pct in (0,25,50):
            self.extent.addItem('Bend only  ·  0%' if not pct else f'Bend + {pct}% of outlet  ·  {15*pct/100:g}D',pct)
        self.extent.setCurrentIndex(1)
        self.extent.currentIndexChanged.connect(self.hint)
        hy.addWidget(self.extent)
        self.keep=QCheckBox('Keep square core throughout refined region')
        self.keep.setChecked(False)
        hy.addWidget(self.keep)
        hf=self.form(hy)
        for k,title in [('bend_h','Delaunay target h [m]'),('join_h','Interface target h [m]'),('blend','End grading length [m]'),('radial_blend','Radial grading length [m]')]:
            self.input(hf,k,title,HYBRID[k])
            self.fields[k].textChanged.connect(self.hint)
        self.keep.toggled.connect(self.hint)
        mesh.addWidget(self.hyBox)
        self.tip=self.note('');mesh.addWidget(self.tip)
        self.input(self.form(mesh),'cap','Tetrahedron limit',DEFAULT['cap'])
        self.button(mesh,'Generate mesh and preview',self.generate)
        row=QHBoxLayout();mesh.addLayout(row)
        self.button(row,'Reuse mesh…',self.reuse)
        self.button(row,'ParaView',lambda:self.paraview(False))
        self.parents=QPushButton('View hexes')
        self.parents.clicked.connect(lambda _=False:self.guard(lambda:self.paraview(False,True)))
        row.addWidget(self.parents);mesh.addStretch()
        solve=self.page('Solver');self.banner=self.note('');solve.addWidget(self.banner)
        self.engine=QComboBox()
        self.engine.addItem('PERF10 SIMPLE  •  Invariant  •  FP64 fields','perf10')
        self.engine.addItem('PERF13 SIMPLE  •  Legacy  •  FP32 fields','perf13')
        self.engine.addItem('P2/P1  •  FP32 SIMPLE  •  Optional VMS','p2p1')
        self.engine.addItem('BR/P0  •  k–τ SST  •  FGMRES + Vanka + AMG','brp0')
        self.engine.addItem('P1+BF3/P0  •  Monolithic FGMRES  •  Schur','bf3p0')
        solve.addWidget(self.engine)
        self.model=QComboBox();self.model.addItems(['Original SST','Integrated production + destruction']);self.model.setCurrentIndex(0);solve.addWidget(self.model)
        from .enayet_inlet import discover
        self.inlet=QComboBox()
        for name,key in [('1/7 power law · uniform k and τ','power'),('Pipe 400D · axial velocity only','axial'),('Pipe 400D · axial velocity + k + τ','full')]:
            self.inlet.addItem(name,key)
        solve.addWidget(self.inlet)
        self.pipeBox=QWidget();row=QHBoxLayout(self.pipeBox);row.setContentsMargins(0,0,0,0);solve.addWidget(self.pipeBox)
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
        from .enayet_bf3 import OPTIONS
        self.bfBox=QWidget();bf=QVBoxLayout(self.bfBox);bf.setContentsMargins(0,0,0,0)
        solve.addWidget(self.bfBox)
        self.bfForm=self.form(bf)
        self.samples={}
        for key,label in [('momentum','Momentum'),('omega','ω')]:
            cb=QComboBox()
            for name,value in OPTIONS:cb.addItem(name,value)
            self.samples[key]=cb
            self.bfForm.addRow(label,cb)
            self.input(self.bfForm,key+'_mm',label+' distance [mm]',round(50*VIS*1000,3))
            cb.currentIndexChanged.connect(self.sample_changed)
        for key,label,default in [('fg_rtol','FGMRES tolerance',.01),('fg_restart','Restart length',12),('fg_max','Inner iteration limit',100)]:
            self.input(self.bfForm,key,label,default)
        self.sample_changed()
        form=self.commonForm=self.form(solve)
        for key,title in dict(tau_floor_s='Minimum τ [s]',gpu='GPU index',threads='CPU threads',outer='Maximum iterations',checkpoint='Checkpoint interval',vtu='VTU interval',outer_tol='Update tolerance',global_tol='Global tolerance').items():
            self.input(form,key,title,RUN[key])
        from p2p1.settings import VMS
        self.p2_keys=['p2_'+key for key in VMS]
        for key,v in VMS.items():
            self.input(form,'p2_'+key,'P2/P1 '+('Grad-div' if key=='graddiv' else key.upper())+' coefficient',v)
        self.input(form,'p2_shift','P2/P1 predictor shift',1.2)
        self.p2_keys.append('p2_shift')
        self.input(form,'br_max','BR FGMRES limit (multiple of 6)',36)
        self.input(form,'br_refresh','BR AMG refresh interval',2)
        self.engine.currentIndexChanged.connect(self.engine_changed)
        self.engine_changed()
        if os.getenv('LITESOLVE_ENAYET_P2')=='1':
            self.engine.setCurrentIndex(self.engine.findData('p2p1'))
            self.fields['gpu'].setText('0')
        elif os.getenv('LITESOLVE_ENAYET_BR')=='1':
            self.engine.setCurrentIndex(self.engine.findData('brp0'))
            self.fields['gpu'].setText('0')
        elif os.getenv('LITESOLVE_ENAYET_BF3')=='1':
            self.engine.setCurrentIndex(self.engine.findData('bf3p0'))
            self.fields['outer'].setText('500')
            self.fields['checkpoint'].setText('25')
            self.fields['vtu'].setText('100')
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
        self.preview.showfile((APP/'nodals_gui'/'enayet_ref')/'example.png');self.chart.setText('Waiting for a saved checkpoint.')
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumBlockCount(3000)
        for w,name in [(self.preview,'Mesh'),(self.chart,'75° profile'),(self.log,'Run log')]:self.views.addTab(w,name)
        self.score=self.note('');side.addWidget(self.score)
        row=QHBoxLayout();side.addLayout(row)
        self.auto=QCheckBox('Follow checkpoints');self.auto.setChecked(True);row.addWidget(self.auto)
        self.button(row,'Refresh',lambda:self.compare(self.run_dir))
        self.button(row,'Saved run…',self.saved)
        row=QHBoxLayout();side.addLayout(row)
        self.button(row,'Open folder',lambda:self.openfile(''))
        self.button(row,'Profile CSV',lambda:self.openfile('profile75.csv'))
        self.button(row,'Markers CSV',lambda:self.openfile('markers75.csv'))
        self.button(row,'Stop',self.stop)
        self.status=self.note('Ready');main.addWidget(self.status)
        self.method.currentIndexChanged.connect(self.changed)
        for k in ['height','circ','radial','up','bend','down','ratio','layers','bulk','surface','cap','smoothing',*OGRID]:self.fields[k].textChanged.connect(self.hint)
        self.previous_method=0
        self.previous_height=None
        if os.getenv('LITESOLVE_ENAYET_OGRID')=='1':self.method.setCurrentIndex(2)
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
        for j,w in enumerate(self.groups):w.setVisible(i==j or (i==3 and j==2))
        self.hyBox.setVisible(i==3)
        self.parents.setVisible(i==2)
        if self.folder is None and not self.busy():
            if i in (2,3):
                self.preview.pic=None
                self.preview.clear()
                self.preview.setText('Generate a mesh to see the cross section and bend.')
                self.info.setText('No mesh selected.')
            elif self.previous_method in (2,3):
                self.preview.showfile(Path(__file__).with_name('enayet_ref')/'example.png')
                self.info.setText('Example • structured grid, 8,748 tets. Generate or reuse a mesh to start.')
        if i in (2,3) and self.previous_method not in (2,3):
            self.previous_height=(self.fields['height'].text(),self.yp.text())
            self.yp.setText('30')
            self.guard(self.setheight)
        elif i not in (2,3) and self.previous_method in (2,3) and self.previous_height:
            self.fields['height'].setText(self.previous_height[0])
            self.yp.setText(self.previous_height[1])
        self.previous_method=i
        self.tip.setText((
            'One wall layer plus the interior layers. Remaining heights follow a geometric series. Use multiples of 4 around the pipe and 6 through the bend.',
            'Set core h smaller to refine. Gmsh 5 inserts the wall layers and splits them into conforming tets. The mesh is unstructured.',
            'Use an even core count and a multiple of 6 through the bend. Each hex gives 6 tets. Presets keep the width, rings and target y⁺. Click Set height after changing the core count manually.',
            'Reduce h to refine the bend and selected outlet length together. End grading starts at the two joins with the structured pipe. The wall ring stays structured.'
            )[i])
        self.hint()
    def ogrid_preset(self,counts):
        for k,v in zip(('core','o_up','o_bend','o_down'),counts):
            self.fields[k].setText(str(v))
        self.setheight()
    def val(self,k):
        v=self.fields[k].text().strip()
        if k=='gpu' and v=='0':return 0
        if type(DEFAULT.get(k,RUN.get(k,OGRID.get(k))))==int:
            lo,hi={'core':(4,512),'rings':(2,80),'o_up':(2,5000),'o_bend':(6,6000),'o_down':(4,5000),'gpu':(0,63),'circ':(8,2048),'radial':(1,80),'up':(2,5000),'bend':(6,6000),'down':(4,5000),'layers':(1,30),'smoothing':(1,50),'cap':(100,10000000),'outer':(4,100000),'threads':(1,256)}.get(k,(1,100000))
            return integer(v,self.labels[k],lo,hi)
        return positive(v,self.labels[k])
    def geom(self):
        g=self.method.currentIndex()
        if g in (2,3):
            r={k:self.val(k) for k in ('height','cap',*OGRID)}
            if g==3:
                r.update({k:self.val(k) for k in HYBRID if k!='keep_box'})
                r.update(keep_box=self.keep.isChecked(),method='hybrid',downstream_pct=self.extent.currentData())
                hybrid_sizes(r)
                return r
            ogrid_layout(r)
            return dict(r,method='ogrid')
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
        if self.method.currentIndex() in (2,3):return math.cos(math.pi/(4*self.val('core')))
        return 1. if self.method.currentIndex() else math.cos(math.pi/self.val('circ'))
    def setheight(self):
        self.fields['height'].setText(str(4*VIS*positive(self.yp.text(),'Target y⁺')/self.projection()))
    def hint(self,*args):
        try:
            r=self.geom();s=f"Estimated centroid y⁺ ≈ {r['height']*self.projection()/4/VIS:.1f}"
            if r['method'] in ('ogrid','hybrid'):
                n,nr,_,_,_,count=ogrid_layout(r)
                s+=f"  •  {4*n} around the pipe"
                if r['method']=='hybrid':
                    s+=f"\n{hybrid_sizes(r):,} fixed tets + Delaunay bend and {0.15*r['downstream_pct']:g}D"
                else:s+=f"\n{count:,} hexes → {6*count:,} tets"
                if nr*r['height']>.5-r['box']/2**.5:
                    s+='\nSpacing shrinks towards the core on some lines. Reduce height or rings for wall clustering.'
            elif r['method']=='gmsh':s+=f"   •   Total layer height {r['height']*sum(r['ratio']**j for j in range(r['layers'])):.4g} m"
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
        self.launch('mesh',self.dest,str(self.path('mesher')) if r['method'] in ('gmsh','hybrid') else sys.executable)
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
        d=Path(raw).expanduser().resolve()
        if (d/'case.json').exists():d=d.parent
        if not all((d/k).is_file() for k in ['request.json','mesh.json','mesh.npz','mesh.png']):raise ValueError('Choose a mesh created by this Enayet benchmark.')
        r=read(d/'request.json')
        if r['method']=='hybrid':
            ix=self.extent.findData(r.get('downstream_pct',0))
            if ix<0:raise ValueError('Unsupported outlet extent.')
            self.extent.setCurrentIndex(ix)
        self.method.setCurrentIndex(METHODS.index(r['method']))
        for key,val in r.items():
            if key=='keep_box':self.keep.setChecked(val)
            elif key not in ('method','downstream_pct'):self.fields[key].setText(str(val-1 if key=='radial' else val))
        if r['method'] in ('ogrid','hybrid'):self.yp.setText(f"{r['height']*self.projection()/4/VIS:.8g}")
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
    def sample_changed(self,*args):
        for key,cb in self.samples.items():
            self.bfForm.setRowVisible(self.fields[key+'_mm'],cb.currentData()=='point')
    def engine_changed(self,*args):
        coupled=self.engine.currentData()=='bf3p0'
        br=self.engine.currentData()=='brp0'
        p2=self.engine.currentData()=='p2p1'
        for k in self.p2_keys:self.commonForm.setRowVisible(self.fields[k],p2)
        self.bfBox.setVisible(coupled)
        for k in ('br_max','br_refresh'):self.commonForm.setRowVisible(self.fields[k],br)
        self.banner.setText('GPU BR/P0   •   k–τ SST   •   Vanka + Schur AMG' if br else 'CUDA   •   k–ω SST   •   Vanka + global Schur PMIS AMG' if coupled else 'GPU resident SIMPLE   •   k–τ SST   •   PMIS AMG')
        for k in ('tau_floor_s','outer_tol','global_tol'):self.commonForm.setRowVisible(self.fields[k],not coupled)
        for w in (self.model,self.pipeBox,self.pipe_note):w.setVisible(not coupled and not br and not p2)
        self.inlet.setItemText(0,'1/7 power law · native k and ω' if coupled else '1/7 power law · uniform k and τ')
        invariant=self.engine.currentData()=='perf10'
        if not invariant:self.inlet.setCurrentIndex(0)
        self.inlet.setEnabled(invariant)
        if p2:
            self.banner.setText('GPU P2/P1  •  FP32 SIMPLE  •  k–τ SST')
            self.engineNote.setText('Affine tets with BF3 wall correction. Two sweeps each for momentum, k and τ. PCG tolerance 0.1. Zero disables a VMS term.')
            return
        if br:
            self.engineNote.setText('One normal bubble per face. Centroid Spalding wall law and a 1/7 power inlet. AMG refreshes every update for the first five. The first solve builds the CUDA solver.')
            return
        if coupled:
            self.engineNote.setText('All four meshes supported. Validate without CUDA. Solve uses a prebuilt BF3 executable. SUPG off for momentum, k and ω. One point per wall-normal ray or the owner tetrahedron centroid. Fixed distances are in mm. Start coarse.')
            return
        quadrature='Symmetric degree-6 wall quadrature.' if invariant else 'Legacy metric and Duffy quadrature.'
        self.engineNote.setText(quadrature+' Integrated P and D changes only the wall-adjacent k budget. Both models use centroid Spalding and the same τ equation.')
    def start_run(self,mode):
        if self.busy():raise ValueError('Wait for the current job.')
        if not self.folder:raise ValueError('Generate or reuse a mesh first.')
        saved=read(self.folder/'request.json')
        if saved.get('method')=='hybrid':saved.setdefault('downstream_pct',0)
        if self.geom()!=saved:raise ValueError('Generate the mesh for the current settings first.')
        coupled=self.engine.currentData()=='bf3p0'
        if coupled:
            s={k:self.val(k) for k in ('gpu','threads','outer','checkpoint','vtu')}
            for k,cb in self.samples.items():
                s[k]=cb.currentData()
                if s[k]=='point':s[k+'_mm']=self.val(k+'_mm')
            for k in ('fg_max','fg_restart'):
                s[k]=integer(self.fields[k].text(),self.labels[k],2,10000)
            s['fg_rtol']=self.val('fg_rtol')
            if not (s['fg_rtol']<1 and s['fg_restart']<=s['fg_max']):raise ValueError('Check FGMRES tolerance and restart length.')
        else:s={k:self.val(k) for k in RUN if k!='integrated_budget'}
        s['engine']=self.engine.currentData()
        if s['engine']=='p2p1':s.update({k:float(self.fields[k].text()) for k in self.p2_keys})
        if s['engine']=='brp0':
            s['fg_cap']=integer(self.fields['br_max'].text(),'BR FGMRES limit',6,126)
            if s['fg_cap']%6:raise ValueError('Choose a multiple of 6 for the BR FGMRES limit.')
            s['br_refresh']=integer(self.fields['br_refresh'].text(),'BR AMG refresh interval',1,1000000)
        s['inlet_kind']=self.inlet.currentData()
        if s['inlet_kind']!='power':
            if not self.pipe_hash:raise ValueError('Choose a valid Pipe43000 section first.')
            s.update(pipe_path=self.pipe.text(),pipe_hash=self.pipe_hash)
        s['integrated_budget']=s['engine'] not in ('brp0','p2p1') and not coupled and bool(self.model.currentIndex());write(self.folder/'settings.json',s)
        if mode=='solve':
            self.run_pattern='solution_brp0_fgmres_*' if s['engine']=='brp0' else 'solution_bf3p0_fgmres_*' if coupled else 'solution_'+s['engine']+'_simple_*'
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
            if info.get('interface_verified'):
                ring='Square core' if info['options']['keep_box'] else 'Full interior'
                self.info.setText(self.info.text()+f"\n{ring} + {info.get('downstream_D',0):g}D  •  {info['structured_tets']:,} structured + {info['delaunay_tets']:,} Delaunay  •  {info['interface_triangles']:,} matched faces")
            if info.get('parent_hexes'):
                low,high=info['growth_wall_to_core']
                self.info.setText(self.info.text()+f"\nO-grid  •  {info['parent_hexes']:,} hexes  •  Wall-to-core growth {low:.3f}–{high:.3f}")
            self.preview.showfile(self.folder/'mesh.png');self.views.setCurrentIndex(0)
            self.status.setText('Mesh ready. Select Solver to check or run.')
        elif job=='check' and not code:self.status.setText('Mesh and solver settings passed validation.')
        elif job=='solve':
            self.follow(True);self.status.setText('Solver exited with code '+str(code)+' • See run log and checkpoint status.')
        else:self.status.setText('Stopped or failed. See the run log.');self.views.setCurrentIndex(2)
    def stamp(self,d):
        if not d:return 0
        if (d/'states').is_dir():
            from .enayet_bf3 import latest
            return latest(d)
        ck=d/'checkpoint.npz'
        return ck.stat().st_mtime_ns if ck.is_file() else 0
    def follow(self,force=False):
        if self.post.state()!=QProcess.NotRunning or not (self.auto.isChecked() or force):return
        if self.folder and (self.stage=='solve' or force):
            dirs=sorted(self.folder.glob(self.run_pattern))
            if dirs and (self.run_dir or dirs[-1] not in getattr(self,'old',())):self.run_dir=dirs[-1]
        d=self.run_dir
        mark=self.stamp(d)
        if mark:
            stamp=(d,mark,(d/'result.json').is_file())
            if force or self.last!=stamp:self.last=stamp;self.guard(lambda:self.compare(d))
    def compare(self,d):
        if not self.stamp(d):raise ValueError('Waiting for a checkpoint. You can also open a saved run.')
        if self.post.state()!=QProcess.NotRunning:return
        self.reporting=d
        self.post.start(sys.executable,['-m','nodals_gui.enayet','report',str(d)])
    def reported(self,code,*args):
        self.output(self.post)
        if code:self.status.setText('Profile unavailable. See run log.');return
        d=self.reporting;v=read(d/'summary75.json');self.chart.showfile(d/'Enayet75.png')
        self.score.setText(f"{v['engine']}  •  {v['model']}  •  {v['status']}  •  Step {v['step']}  •  y⁺ {v['yplus']:.2f}  •  RMSE [m/s]   Enayet {v['rmse_exp']:.5f}   Commercial code public data {v['rmse_commercial']:.5f}\n{v.get('inlet','1/7')}  •  Speed at 0.6988D {v['dip_speed']:.4f}   •   Recovery {v['recovery']:+.4f} m/s (measured +0.1210)")
        if v.get('sampling'):
            self.score.setText(self.score.text()+'\n'+v['sampling']+'   •   SUPG off   •   lagged F2 y⁺')
        self.views.setCurrentIndex(1)
    def saved(self):
        if self.busy():raise ValueError('Wait for the active job to finish.')
        s=QFileDialog.getExistingDirectory(self,'Select an Enayet solver run with saved checkpoints',str(self.path('out')))
        if s:
            d=Path(s)
            if not self.stamp(d):raise ValueError('Select a solver folder with completed checkpoints.')
            if read(d/'case.json').get('benchmark_spec',{}).get('id')!='enayet_bend_90':raise ValueError('Select an Enayet result.')
            self.run_dir=d;self.last=None;self.compare(d)
    def openfile(self,file):
        p=self.run_dir or self.folder
        if not p or not (p/file).exists():raise ValueError('No output available yet.')
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p/file)))
    def paraview(self,solution,parents=False):
        if solution:
            files=sorted((self.run_dir/'vtu').glob('*.vtu')) if self.run_dir else []
            if self.run_dir and (self.run_dir/'states').is_dir():
                files=list((self.run_dir/'vtu').glob('*_flow.vtu'))+list(self.run_dir.glob('flow_sst.vtu'))
                files.sort(key=lambda p:p.stat().st_mtime_ns)
            p=files[-1] if files else None
        else:p=self.folder/('parent_hex.vtu' if parents else 'mesh.vtu') if self.folder else None
        if not p or not p.is_file():raise ValueError('No VTU available yet.')
        if shutil.which('paraview'):subprocess.Popen(['paraview',str(p)])
        else:QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))
    def stop(self):
        if self.proc.state()==QProcess.Running:
            try:os.killpg(self.proc.processId(),signal.SIGTERM)
            except ProcessLookupError:self.proc.terminate()
