# SPDX-License-Identifier: GPL-3.0-or-later
"""Guided and Expert views over the same named-mesh / unified-solver contract."""
import datetime,json,os,sys,re,shutil,subprocess
from pathlib import Path
import numpy as np
from PySide6.QtCore import QProcess,QTimer,Qt,QUrl,QSettings
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QPushButton,QLineEdit,QComboBox,QTableWidget,QTableWidgetItem,QHeaderView,QAbstractItemView,QScrollArea,QStackedWidget,QTabWidget,QSplitter,QCheckBox,QFileDialog,QMessageBox,QPlainTextEdit)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from .unified_core import DEFAULT,read,write,positive,integer,default_group,configure,group_faces,load_npz

ROOT=Path(__file__).resolve().parent.parent
SOLVER=Path.home()/'NodalS_UNIFIED_STAGE1/turbulence/nodals_lite'
NAMES=['1  Geometry','2  Physics & solver','3  Boundary patches','4  Mesh controls','5  Review & prepare','6  Solve & results']
SOLVERS=[('GPU P2/P1 • FP32 SIMPLE + optional VMS (k–τ SST)','p2p1'),('GPU BR/P0 • FGMRES + Vanka + AMG (k–τ SST)','brp0'),('GPU resident PERF13 SIMPLE • FP32 (BF3 RANS)','perf13_simple'),('GPU resident PERF10 SIMPLE (BF3 RANS)','resident_simple'),('GPU resident PERF10 FGMRES + SIMPLE (BF3 RANS)','resident_coupled'),('Assembled segregated SIMPLE','segregated'),('Assembled FGMRES + SIMPLE full','simple_full'),('Coupled FGMRES + SIMPLE lower','simple_lower'),('Coupled FGMRES + inexact PCD/SIMPLE','hybrid'),('Pure PCD full + auxiliary PCG (laminar steady)','pcd_full'),('Pure PCD lower + auxiliary PCG (laminar steady)','pcd_lower'),('Fast transient monolithic AMG','fast')]

def combo(items,current=None):
    w=QComboBox()
    for item in items:
        if isinstance(item,tuple):w.addItem(*item)
        else:w.addItem(str(item),item)
    if current is not None:
        k=w.findData(current)
        if k>=0:w.setCurrentIndex(k)
    return w

def cell(text,editable=True):
    w=QTableWidgetItem(str(text))
    if not editable:w.setFlags(w.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return w

def table(headers):
    w=QTableWidget(0,len(headers));w.setHorizontalHeaderLabels(headers);w.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents);w.horizontalHeader().setStretchLastSection(True);w.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows);w.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection);w.setWordWrap(True);w.verticalHeader().setDefaultSectionSize(49);return w

class UnifiedWorkspace(QWidget):
    def __init__(self,parent=None,expert=False):
        super().__init__(parent);self.expert=expert;self.project=None;self.meta=None;self.mesh_key=None;self.prepared_key=None;self.run_dir=None;self.active=None;self.buffer='';self.token=None;self._syncing=False;self.fields={};self.layer_cache={};self.bc_cache={};self.loaded_case=None;self.history_mtime=None;self.pipe_preset=None;self.face_run=None;self.show_face_dialog=False
        self.settings=QSettings('MathBridge','LiteSolve-A-Unified');v=QVBoxLayout(self)
        title=QLabel('Expert workspace' if expert else 'Stepwise simulation');title.setProperty('font_scale',1.3);v.addWidget(title)
        sub=QLabel('NodalS-lite  •  steady laminar/RANS  •  fast transient laminar  •  named boundaries');sub.setWordWrap(True);v.addWidget(sub)
        self.pages=QTabWidget() if expert else QStackedWidget();v.addWidget(self.pages,1)
        self.status=QLabel('Choose the geometry or use the validated pipe.');self.status.setWordWrap(True);v.addWidget(self.status)
        self.build_geometry();self.build_physics();self.build_patches();self.build_mesh();self.build_review();self.build_run()
        if not expert:
            nav=QHBoxLayout();v.addLayout(nav);self.back=self.button(nav,'← Back',lambda:self.go(self.pages.currentIndex()-1));nav.addStretch();self.counter=QLabel();nav.addWidget(self.counter);self.next=self.button(nav,'Next →',lambda:self.go(self.pages.currentIndex()+1));self.show_step(0)
        else:self.pages.currentChanged.connect(lambda *_:self.status.setText('Expert: edit pages in any order; prepare the reviewed case before Run.'))
        self.proc=QProcess(self);self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels);self.proc.readyReadStandardOutput.connect(self.receive);self.proc.finished.connect(self.finished);self.proc.errorOccurred.connect(self.process_error)
        self.timer=QTimer(self);self.timer.timeout.connect(self.poll_history);self.timer.start(700)

    def button(self,l,text,fn):
        b=QPushButton(text);b.clicked.connect(fn);b.setMinimumHeight(43);l.addWidget(b);return b
    def note(self,l,text):
        w=QLabel(text);w.setWordWrap(True);l.addWidget(w);return w
    def page(self,name,scroll=False):
        w=QWidget();l=QVBoxLayout(w);l.setSpacing(12)
        if scroll:
            a=QScrollArea();a.setWidgetResizable(True);a.setWidget(w);page=a
        else:page=w
        if self.expert:self.pages.addTab(page,name)
        else:
            title=QLabel(name);title.setProperty('font_scale',1.25);l.addWidget(title);self.pages.addWidget(page)
        return l
    def form(self,l):
        f=QFormLayout();f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows);f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow);l.addLayout(f);return f
    def line(self,f,label,val):
        x=QLineEdit(str(val));f.addRow(label,x);return x
    def path(self,f,label,val,folder=False,filter='All files (*)'):
        box=QWidget();r=QHBoxLayout(box);r.setContentsMargins(0,0,0,0);edit=QLineEdit(str(val));r.addWidget(edit,1)
        def choose():
            p=QFileDialog.getExistingDirectory(self,label,edit.text()) if folder else QFileDialog.getOpenFileName(self,label,edit.text(),filter)[0]
            if p:edit.setText(p)
        self.button(r,'Browse',choose);f.addRow(label,box);return edit
    def busy(self):return hasattr(self,'proc') and self.proc.state()!=QProcess.ProcessState.NotRunning
    def alert(self,msg):QMessageBox.warning(self,'LiteSolve-A',str(msg));self.status.setText(str(msg))
    def guard(self,fn):
        try:
            if self.busy():raise RuntimeError('A mesh or solver process is active. Stop it before starting another.')
            fn()
        except Exception as e:self.alert(e)
    def show_step(self,i):
        self.pages.setCurrentIndex(i);self.counter.setText(f'Step {i+1} of {len(NAMES)}');self.back.setEnabled(i>0);self.next.setEnabled(i<len(NAMES)-1)
    def go(self,i):
        if i<0 or i>=len(NAMES) or self.busy():return
        try:
            cur=self.pages.currentIndex()
            if i>cur:
                if cur==0:self.require_geometry()
                elif cur==1:self.get_settings()
                elif cur==2:self.get_boundaries()
                elif cur==3:self.require_mesh()
                elif cur==4:self.require_prepared()
            self.show_step(i)
        except Exception as e:self.alert(e)

    def build_geometry(self):
        l=self.page(NAMES[0],True);self.note(l,'Start with the previously verified pipe, generate a cylinder using Gmsh, import a closed STEP solid, or import a named tetrahedral mesh. All lengths are metres unless a mesh import scale is specified.')
        f=self.form(l);self.source=combo([('Validated pipe mesh (no Gmsh required)','benchmark'),('Gmsh cylinder','cylinder'),('Gmsh STEP / BREP fluid solid','cad'),('Import named MSH / NPZ mesh','import')]);f.addRow('Geometry source',self.source)
        self.benchmark=combo([('Laminar pipe, Re 20','laminar'),('RANS pipe, Re 10000','rans')]);f.addRow('Verified pipe',self.benchmark)
        self.geom_path=self.path(f,'Geometry / mesh file','',False,'Geometry / mesh (*.step *.stp *.brep *.msh *.npz);;All files (*)');self.diameter=self.line(f,'Cylinder diameter [m]',1.);self.length=self.line(f,'Cylinder length [m]',20.);self.scale=self.line(f,'Imported mesh coordinate scale to metres',1.)
        self.solver_root=self.path(f,'Unified NodalS solver folder',self.settings.value('solver_root',str(SOLVER)),True)
        default_py=Path.home()/'miniconda3/bin/python';default_py=str(default_py if default_py.exists() else Path(sys.executable));self.solver_python=self.path(f,'Solver Python',self.settings.value('solver_python',default_py))
        self.mesher_python=self.path(f,'Gmsh / mesher Python',self.settings.value('mesher_python',sys.executable));self.output_root=self.path(f,'Project parent folder',self.settings.value('output_root',str(Path.home()/'Downloads/LiteSolve-A_Unified_results')),True)
        row=QHBoxLayout();l.addLayout(row);self.button(row,'Scan geometry / load mesh',lambda:self.guard(self.scan));self.button(row,'Stop active job',self.stop);self.geometry_info=self.note(l,'No geometry loaded.');self.button(l,'New remeshable pipe from verified dimensions (Gmsh)',lambda:self.guard(self.remesh_pipe));self.note(l,'The validated mesh is fixed. Use the Gmsh pipe option to change bulk size, layer count and first height.');self.source.currentIndexChanged.connect(self.source_changed);self.source_changed();l.addStretch(1)
    def source_changed(self,*_):
        kind=self.source.currentData();self.benchmark.setEnabled(kind=='benchmark');self.geom_path.setEnabled(kind in ('cad','import'));self.diameter.setEnabled(kind=='cylinder');self.length.setEnabled(kind=='cylinder');self.scale.setEnabled(kind=='import')
        if hasattr(self,'layer_table'):self.update_mesh_controls()
    def remesh_pipe(self):
        # Start a new project; never overwrite the solved verification mesh.
        kind=self.benchmark.currentData();root=Path(self.solver_root.text()).expanduser().resolve();base=read(root/'cases_unified'/f'{kind}_pipe.case');ref=base['reference'];D=float(ref['D']);L=D*float(ref['length_D'])
        preset={b['type']:b.copy() for b in base['boundaries'].values()}
        if self.meta and self.meta.get('source')=='benchmark' and self.meta.get('benchmark')==kind:
            for b in self.current_conditions().values():
                if b['type']=='inlet':preset['velocity_inlet']=dict(speed_m_s=b['speed'],k=b['k'],omega=b['omega'])
                elif b['type']=='outlet':preset['pressure_outlet']=dict(pressure_Pa=b['pressure'])
        else:
            self.physics.setCurrentIndex(self.physics.findData(kind));self.fields['nu'].setText(str(base['nu']));self.fields['density'].setText(str(base.get('density',1.)));self.fields['outer_tol'].setText(str(base.get('outer_rtol',1e-5)))
            if kind=='rans':self.scheme.setCurrentIndex(self.scheme.findData('steady'))
        self.pipe_preset=preset;self.source.setCurrentIndex(self.source.findData('cylinder'));self.diameter.setText(str(D));self.length.setText(str(L));self.bulk_h.setText(str(D/4));self.bulk_first.setText(str(D/40));self.bulk_local.setText('0');self.bulk_layers.setText('3');self.bulk_ratio.setText('1.2');self.box_lo.setText(f'{-D/4},{-D/4},{.4*L}');self.box_hi.setText(f'{D/4},{D/4},{.6*L}');self.box_h.setText(str(D/8));self.box_enabled.setChecked(False)
        try:self.scan()
        except Exception:self.pipe_preset=None;raise
    def source_req(self):
        kind=self.source.currentData();path=self.geom_path.text().strip();root=Path(self.solver_root.text()).expanduser().resolve()
        if kind=='benchmark' and not (root/'run_unified.py').is_file():raise ValueError('Unified solver directory missing run_unified.py: '+str(root))
        r=dict(source=kind,solver_root=str(root),cap=int(self.cap.text()) if hasattr(self,'cap') else 500000)
        if kind=='benchmark':r['benchmark']=self.benchmark.currentData()
        elif kind in ('cylinder','sudo90','choi180'):r.update(diameter=positive(self.diameter.text(),'Diameter'),length=positive(self.length.text(),'Length'))
        else:
            p=Path(path).expanduser().resolve()
            if not p.is_file():raise ValueError('Choose an existing geometry/mesh file')
            if kind=='import' and p.suffix.lower() not in ('.msh','.npz'):raise ValueError('Import named .msh or .npz')
            if kind=='cad' and p.suffix.lower() not in ('.step','.stp','.brep'):raise ValueError('Choose STEP or BREP fluid solid')
            r['path']=str(p)
            if kind=='import':r['scale']=positive(self.scale.text(),'Scale')
        return r
    def geom_signature(self,r):return {k:v for k,v in r.items() if k!='cap'}
    def scan(self):
        req=self.source_req();parent=Path(self.output_root.text()).expanduser().resolve();parent.mkdir(parents=True,exist_ok=True);self.project=parent/('project_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));self.project.mkdir();self.meta=None;self.mesh_key=None;self.prepared_key=None;self.run_dir=None;self.layer_cache={};self.bc_cache={};self.geometry_info.setText('Scanning '+str(self.project));self.edit_case.clear();self.face_table.setRowCount(0);self.bc_table.setRowCount(0);self.layer_table.setRowCount(0);self.results.clear();self.log.clear();self.scan_req=req;write(self.project/'geometry_request.json',req)
        for k,w in [('solver_root',self.solver_root),('solver_python',self.solver_python),('mesher_python',self.mesher_python),('output_root',self.output_root)]:self.settings.setValue(k,w.text())
        py=self.solver_python.text() if req['source']=='benchmark' or req.get('structured') or req.get('ahmed_archive') else self.mesher_python.text();self.launch('scan',[py,'-u','-m','nodals_gui.unified_mesh','scan',str(self.project/'geometry_request.json')])
    def require_geometry(self):
        if not self.meta or not self.project:raise ValueError('Scan the geometry first')
        if self.geom_signature(self.source_req())!=self.geom_signature(self.scan_req):raise ValueError('Geometry or solver folder changed: scan again')
    def scan_complete(self):
        self.meta=read(self.project/'geometry.json');m=self.meta;self.geometry_info.setText(f"Loaded {len(m['faces'])} individual faces. " + (f"{m['audit']['nodes']:,} nodes, {m['audit']['tets']:,} tetrahedra. " if 'audit' in m else 'Structured sweep. ' if m.get('structured') else f"Gmsh {m['gmsh_version']}. ")+str(self.project))
        if m['source']=='benchmark':
            base=read(Path(self.scan_req['solver_root'])/'cases_unified'/f"{m['benchmark']}_pipe.case")
            self.physics.setCurrentIndex(self.physics.findData(m['benchmark']));self.fields['nu'].setText(str(base['nu']));self.fields['density'].setText(str(base.get('density',1.)));self.fields['outer_tol'].setText(str(base.get('outer_rtol',1e-5)))
            if m['benchmark']=='rans':self.scheme.setCurrentIndex(self.scheme.findData('steady'))
        self._syncing=True;self.face_table.setRowCount(len(m['faces']))
        for r,f in enumerate(m['faces']):
            group,typ=default_group(f['label']);typ=f.get('suggested',typ)
            for j,v in enumerate((f['id'],f['label'],f"{f['area']:.7g}",group)):self.face_table.setItem(r,j,cell(v,j==3))
            preset=self.pipe_preset or {};typkey={'inlet':'velocity_inlet','outlet':'pressure_outlet','wall':'wall_function','slip':'slip'}[typ];self.bc_cache[group]=self.default_bc(typ,f.get('bc',preset.get(typkey,{})))
        remesh=self.pipe_preset is not None;self.pipe_preset=None
        self._syncing=False;self.sync_groups();self.sync_layers();self.update_mesh_controls();self.mesh_info.setText('Fixed mesh ready. To change it, use Remesh verified pipe with Gmsh or import a different mesh.' if 'audit' in m else 'CAD scanned. Select wall faces and edit local h / layers, then generate the mesh.')
        if 'audit' in m:self.mesh_key='imported'
        try:self.preview.load(self.project/'preview.npz')
        except Exception as e:self.preview_note.setText('3D preview unavailable: '+str(e)+'. Face table remains usable.')
        self.status.setText('Geometry ready. Continue to physics and patch assignment.')
        if remesh:
            if self.expert:self.pages.setCurrentIndex(2)
            else:self.show_step(2)

    def build_physics(self):
        l=self.page(NAMES[1],True);self.note(l,'P2/P1 uses two sweeps per equation and pressure PCG to 0.1 with AMG. Set a VMS coefficient to zero to disable that term. BR/P0 includes its own GPU solver and accepts separate inlet k and ω and independent outlet pressures. PERF13 SIMPLE uses FP32. PERF10 has FP64 global matrices and optional FGMRES. Both require steady GPU BF3 RANS, zero outlet traction and common inlet k/ω. Assembled modes are retained for DCC, independent outlet pressures and all other validated physics.')
        f=self.form(l);self.physics=combo([('Laminar','laminar'),('RANS k–τ SST','rans')]);f.addRow('Physics',self.physics);self.scheme=combo([('Steady','steady'),('Transient BDF1','bdf1'),('Transient BDF2 (BDF1 startup)','bdf2')]);f.addRow('Time scheme',self.scheme);self.mode=combo(SOLVERS,'simple_full');f.addRow('NSE solver',self.mode);self.wall=combo([('DCC','dcc'),('BF3','bf3')]);f.addRow('RANS wall correction',self.wall);self.backend=combo([('NVIDIA GPU','gpu'),('OpenMP CPU','cpu')]);f.addRow('Backend',self.backend)
        for k,label in [('gpu','GPU index'),('threads','OpenMP threads'),('density','Density [kg/m³]'),('nu','Kinematic viscosity [m²/s]')]:self.fields[k]=self.line(f,label,DEFAULT[k])
        self.fields['tau_floor_s']=self.line(f,'Minimum τ [s]',DEFAULT['tau_floor_s'])
        self.fields['tau_floor_s'].setToolTip('Lower bound for τ = 1/ω during SST updates and integration. Default 1e-12 s. Use 1e-8 s for the earlier pipe setting.')
        self.tau_floor_label=f.labelForField(self.fields['tau_floor_s'])
        self.smoother=combo([('L1 Jacobi','l1jacobi'),('Symmetric MCGS','mcgs')]);f.addRow('Scalar / Schur AMG smoother',self.smoother);self.fast_smoother=combo([('Point Jacobi','point'),('4×4 nodal block Jacobi','block'),('Cell additive Schwarz','asm')]);f.addRow('Monolithic AMG smoother',self.fast_smoother)
        for k,label in [('outer','Max steady outer iterations'),('outer_tol','Steady outer change tolerance'),('global_tol','Global residual tolerance'),('relax','Steady relaxation'),('fg_tol','FGMRES relative tolerance'),('fg_cap','FGMRES max iterations'),('restart','FGMRES restart length'),('pcd_tol','Pure PCD auxiliary PCG tolerance'),('dt','Time step [s]'),('end','End time [s]'),('picard_tol','Picard relative tolerance per time step'),('picard_cap','Max Picard iterations per step'),('report','Steady residual report interval'),('vtu','VTU/checkpoint output interval')]:self.fields[k]=self.line(f,label,DEFAULT[k])
        pipe=getattr(self,'benchmark_id',None) in ('smooth_pipe_50D','turbulent_pipe_500D')
        self.fields['br_refresh']=self.line(f,'BR AMG refresh interval',40 if pipe else 5)
        self.fields['br_refresh'].setToolTip('Multiple inlets or outlets use fresh AMG coefficients for the first five updates. Reduce this interval if inner solves miss tolerance.')
        from p2p1.settings import VMS
        self.p2_form=f
        self.p2_fields={}
        for key,value in VMS.items():
            label='Grad-div' if key=='graddiv' else key.upper()
            self.p2_fields[key]=self.line(f,'P2/P1 '+label+' coefficient',value)
        self.br_refresh_label=f.labelForField(self.fields['br_refresh'])
        self.physics.currentIndexChanged.connect(self.physics_changed);self.scheme.currentIndexChanged.connect(self.physics_changed);self.mode.currentIndexChanged.connect(self.physics_changed);self.backend.currentIndexChanged.connect(self.physics_changed);self.physics_changed();l.addStretch(1)
    def physics_changed(self,*_):
        rans=self.physics.currentData()=='rans';trans=self.scheme.currentData()!='steady';fast=self.mode.currentData()=='fast'
        br=self.mode.currentData()=='brp0'
        p2=self.mode.currentData()=='p2p1'
        for widget in self.p2_fields.values(): self.p2_form.setRowVisible(widget,p2)
        if not p2 and hasattr(self,'before_p2'):
            self.fields['relax'].setText(self.before_p2)
            del self.before_p2
        if br != hasattr(self,'before_br'):
            if br:
                from brp0.settings import DEFAULTS
                self.before_br={k:self.fields[k].text() for k in DEFAULTS}
                for k,value in DEFAULTS.items():self.fields[k].setText(str(value))
                for w,key in [(self.physics,'rans'),(self.scheme,'steady'),(self.backend,'gpu')]:
                    w.setCurrentIndex(w.findData(key))
                rans=True;trans=False
            else:
                for k,value in self.before_br.items():self.fields[k].setText(value)
                del self.before_br
        if p2 and not hasattr(self,'before_p2'):
            self.before_p2=self.fields['relax'].text()
            from .unified_step import STEP_IDS
            if getattr(self,'benchmark_id',None) not in STEP_IDS:self.fields['relax'].setText('0.8')
            for w,key in [(self.physics,'rans'),(self.scheme,'steady'),(self.backend,'gpu')]:
                w.setCurrentIndex(w.findData(key))
            rans=True;trans=False
        for w in (self.physics,self.scheme,self.backend):
            if br or p2:
                if w.isEnabled():w.setProperty('br_restore',True);w.setEnabled(False)
            elif w.property('br_restore'):
                w.setProperty('br_restore',False);w.setEnabled(True)
        self.wall.setItemText(self.wall.findData('bf3'),'BR normal bubble' if br else 'BF3')
        self.fields['pcd_tol'].setEnabled(not br and not p2)
        for key in ('fg_tol','fg_cap','restart'):self.fields[key].setEnabled(not p2)
        for w in (self.fields['br_refresh'],self.br_refresh_label):w.setVisible(br)
        if br:self.smoother.setCurrentIndex(self.smoother.findData('l1jacobi'))
        if p2:self.smoother.setCurrentIndex(self.smoother.findData('l1jacobi'))
        self.smoother.setItemText(self.smoother.findData('l1jacobi'),'BR weighted Jacobi • ω = 0.32' if br else 'P2/P1 • L1 Jacobi' if p2 else 'L1 Jacobi')
        resident=br or p2 or self.mode.currentData() in ('resident_simple','resident_coupled','perf13_simple')
        for widget in (self.fields['tau_floor_s'],self.tau_floor_label):
            widget.setVisible(rans and resident and not trans)
        if resident:self.wall.setCurrentIndex(self.wall.findData('bf3'))
        self.wall.setEnabled(rans and not resident);self.fast_smoother.setEnabled(fast);self.smoother.setEnabled(not fast and not br and not p2);self.fields['gpu'].setEnabled(self.backend.currentData()=='gpu')
        for k in ('dt','end','picard_tol','picard_cap'):self.fields[k].setEnabled(trans)
        for k in ('outer','outer_tol','global_tol','relax'):self.fields[k].setEnabled(not trans)
        if hasattr(self,'bc_table'):self.bc_table.setColumnHidden(3,not rans);self.bc_table.setColumnHidden(4,not rans)
    def get_settings(self):
        s={k:w.text().strip() for k,w in self.fields.items()};s.update(physics=self.physics.currentData(),scheme=self.scheme.currentData(),mode=self.mode.currentData(),wall=self.wall.currentData(),backend=self.backend.currentData(),smoother=self.smoother.currentData(),fast_smoother=self.fast_smoother.currentData())
        if s['mode']!='brp0':s.pop('br_refresh',None)
        if s['mode']=='p2p1':
            s.update({'p2_'+k:w.text().strip() for k,w in self.p2_fields.items()})
            for key in ('fg_tol','fg_cap','restart','pcd_tol'):s[key]=str(DEFAULT[key])
        if s['mode']=='mpi_simple':
            s.update(threads=str(self.mpi_cores.value()),gpu=0,mpi_controls=self.mpi_panel.options())
            for key in ('fg_tol','fg_cap','restart','pcd_tol'):
                s[key]=str(DEFAULT[key])
        else:s['gpu']=int(s['gpu'])
        if not 0<=s['gpu']<=64:raise ValueError('GPU index must be 0–64')
        # Validate controls before boundary preparation, using harmless dummy inlet values.
        configure({},s,{'inlet':dict(type='velocity_inlet',speed_m_s=1.,k=.01,omega=1.),'outlet':dict(type='pressure_outlet',pressure_Pa=0.)},'mesh.npz','run')
        return s
    def build_patches(self):
        l=self.page(NAMES[2]);self.patch_note=self.note(l,'Select one or several faces (Ctrl/Shift or click in the 3D view). Assign a patch name, then edit the boundary type and values once per patch. A patch may include disconnected faces; inlet direction is local inward normal.')
        split=QSplitter(Qt.Orientation.Horizontal);l.addWidget(split,2);w=QWidget();ll=QVBoxLayout(w);self.face_table=table(['Face ID','Original surface','Area [m²]','BC group']);ll.addWidget(self.face_table,1);r=QHBoxLayout();ll.addLayout(r);self.group=QLineEdit('wall_1');r.addWidget(self.group,1);self.assign_button=self.button(r,'Assign selected',self.assign_selected);self.button(ll,'Select all wall faces',self.select_walls);split.addWidget(w)
        from .geometry import FaceView
        w=QWidget();vv=QVBoxLayout(w);self.preview_note=self.note(vv,'Original face IDs are preserved after grouping.');self.preview=FaceView(self.select_preview);vv.addWidget(self.preview,1);split.addWidget(w);split.setSizes([650,500]);self.face_table.itemSelectionChanged.connect(self.highlight);self.face_table.itemChanged.connect(self.group_changed)
        self.bc_table=table(['Patch name','Type','Normal speed [m/s]','k [m²/s²]','ω [1/s]','Outlet traction [Pa]','Faces']);l.addWidget(self.bc_table,1);r=QHBoxLayout();l.addLayout(r);self.button(r,'Refresh boundary groups',self.sync_groups);self.button(r,'Check patch assignment',lambda:self.guard(lambda:(self.get_boundaries(),self.status.setText('Boundary assignment is valid.'))));self.physics_changed()
    def default_bc(self,typ,b=None):
        b=b or {};return dict(type=typ,speed=str(b.get('speed_m_s',.2)),k=str(b.get('k',.001)),omega=str(b.get('omega',1.)),pressure=str(b.get('pressure_Pa',0.)))
    def assignments(self):
        return {self.face_table.item(i,0).text():self.face_table.item(i,3).text().strip() for i in range(self.face_table.rowCount())}
    def current_conditions(self):
        d={}
        for i in range(self.bc_table.rowCount()):
            n=self.bc_table.item(i,0).text();d[n]=dict(type=self.bc_table.cellWidget(i,1).currentData(),**{k:self.bc_table.item(i,j).text() for k,j in [('speed',2),('k',3),('omega',4),('pressure',5)]})
        return d
    def sync_groups(self,*_):
        if self._syncing or not hasattr(self,'bc_table'):return
        self.bc_cache.update(self.current_conditions());groups={}
        for _,n in self.assignments().items():groups[n]=groups.get(n,0)+1
        self._syncing=True;self.bc_table.setRowCount(len(groups))
        for r,(n,count) in enumerate(groups.items()):
            typ=default_group(n)[1];b=self.bc_cache.get(n,self.default_bc(typ));self.bc_table.setItem(r,0,cell(n,False));cb=combo([('Velocity inlet','inlet'),('Pressure outlet','outlet'),('Wall','wall')]+([('Slip','slip')] if getattr(self,'allow_slip',False) else []),b['type']);self.bc_table.setCellWidget(r,1,cb);cb.currentIndexChanged.connect(self.sync_layers)
            for k,j in [('speed',2),('k',3),('omega',4),('pressure',5)]:self.bc_table.setItem(r,j,cell(b[k]))
            self.bc_table.setItem(r,6,cell(count,False))
        self._syncing=False;self.sync_layers();self.physics_changed()
    def group_changed(self,item):
        if not self._syncing and item.column()==3:self.sync_groups()
    def assign_selected(self):
        n=self.group.text().strip()
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,79}',n):self.alert('Choose a patch name such as wall_1');return
        rows={i.row() for i in self.face_table.selectedIndexes()}
        if not rows:self.alert('Select one or more faces first');return
        self._syncing=True
        for r in rows:self.face_table.item(r,3).setText(n)
        self._syncing=False;self.sync_groups()
    def select_walls(self):
        from PySide6.QtCore import QItemSelectionModel
        self.face_table.clearSelection();d=self.current_conditions();sel=self.face_table.selectionModel()
        for r in range(self.face_table.rowCount()):
            if d.get(self.face_table.item(r,3).text(),{}).get('type')=='wall':sel.select(self.face_table.model().index(r,0),QItemSelectionModel.SelectionFlag.Select|QItemSelectionModel.SelectionFlag.Rows)
    def select_preview(self,tag):
        if not self.meta:return
        name=self.meta['preview_ids'].get(str(tag));
        for r in range(self.face_table.rowCount()):
            if self.face_table.item(r,0).text()==name:self.face_table.selectRow(r);self.face_table.scrollToItem(self.face_table.item(r,0));break
    def highlight(self):
        if not self.meta:return
        selected={self.face_table.item(i.row(),0).text() for i in self.face_table.selectedIndexes()};tags={int(k) for k,v in self.meta['preview_ids'].items() if v in selected};self.preview.highlight(tags)
    def get_boundaries(self):
        self.require_geometry();assign=self.assignments();cond=self.current_conditions()
        # Dry validation without loading the full raw mesh on the UI thread.
        dummy={k:np.zeros((1,3),np.int32) for k in assign};group_faces(dummy,assign,cond,self.physics.currentData());return assign,cond

    def build_mesh(self):
        l=self.page(NAMES[3],True);self.mesh_mode_note=self.note(l,'Scan a Gmsh geometry to enable mesh controls.');self.remesh_button=self.button(l,'Remesh verified pipe with Gmsh (new project)',lambda:self.guard(self.remesh_pipe));self.cad_options=QWidget();l.addWidget(self.cad_options)
        outer=l
        l=QVBoxLayout(self.cad_options)
        l.setContentsMargins(0,0,0,0)
        self.mesh_help=self.note(l,'Surface h sets the tangential mesh size. First layer thickness is measured NORMAL to the wall, not from wall to tet centroid. Select a wall and edit its row or use the batch layer inputs below, then Apply layer settings. The row is authoritative; checking Layer on uses its existing values. Generate again to apply changes.')
        f=self.mesh_form=self.form(l);self.bulk_h=self.line(f,'Bulk tetra size [m]',.25);self.cap=self.line(self.form(outer),'Maximum tetrahedra',500000);self.mesh_threads=self.line(f,'Gmsh threads',4);self.layer_smoothing=self.line(f,'Layer smoothing rings (Gmsh)',6)
        self.box_enabled=QCheckBox('Refine an internal box');f.addRow(self.box_enabled);self.box_lo=self.line(f,'Box min x,y,z [m]','-0.25,-0.25,8');self.box_hi=self.line(f,'Box max x,y,z [m]','0.25,0.25,12');self.box_h=self.line(f,'Box tetra size [m]',.12)
        self.layer_table=table(['Face ID','BC group','Local surface h [m], 0=bulk','Layer on','First normal thickness [m]','Layers','Growth']);self.layer_table.setMinimumHeight(280);self.layer_table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked|QAbstractItemView.EditTrigger.SelectedClicked|QAbstractItemView.EditTrigger.EditKeyPressed);l.addWidget(self.layer_table,1);r=QHBoxLayout();l.addLayout(r);self.select_layers_button=self.button(r,'Select all walls',self.select_layer_walls);self.apply_layers_button=self.button(r,'Apply layer settings to selection',lambda:self.guard(self.apply_layer_selection));self.disable_layers_button=self.button(r,'Disable selected layers',self.disable_layers)
        r=QHBoxLayout();l.addLayout(r);self.apply_local_button=self.button(r,'Apply local size to selected faces',lambda:self.guard(self.apply_local_selection))
        f=self.form(l);self.bulk_local=self.line(f,'Selected faces: local surface h [m]',0.);self.bulk_first=self.line(f,'Selected walls: first layer thickness normal to wall [m]',.025);self.bulk_layers=self.line(f,'Selected faces: layer count',2);self.bulk_ratio=self.line(f,'Selected faces: growth ratio',1.25);self.layer_total=self.note(l,'');self.note(l,'The batch layer inputs are copied to selected wall rows only when you click Apply layer settings. They do not change local surface h. Gmsh may compress the stack; actual thickness and layer count will be reported after meshing.');
        for w in (self.bulk_first,self.bulk_layers,self.bulk_ratio):w.textChanged.connect(self.update_layer_total)
        self.update_layer_total()
        l=outer
        r=QHBoxLayout();l.addLayout(r);self.generate_button=self.button(r,'Generate / regenerate mesh',lambda:self.guard(self.generate_mesh));self.button(r,'Stop mesh job',self.stop);self.mesh_info=self.note(l,'Awaiting geometry.');r=QHBoxLayout();l.addLayout(r);self.button(r,'Open prepared mesh in ParaView',lambda:self.guard(self.open_mesh));self.button(r,'Open mesh report',lambda:self.guard(self.open_mesh_report));self.button(l,'Open detailed mesh log',lambda:self.guard(self.open_mesh_log));self.update_mesh_controls()
    def update_mesh_controls(self):
        cad=bool(self.meta and self.meta.get('source') in ('cad','cylinder','sudo90','ahmed25','ve_step') and self.meta.get('source')==self.source.currentData())
        for w in (self.bulk_h,self.mesh_threads,self.layer_smoothing,self.box_enabled,self.box_lo,self.box_hi,self.box_h,self.bulk_local,self.bulk_first,self.bulk_layers,self.bulk_ratio,self.layer_table,self.select_layers_button,self.apply_layers_button,self.disable_layers_button,self.apply_local_button):w.setEnabled(cad)
        self.mesh_mode_note.setText('Gmsh geometry: all mesh controls are editable. Generate again after changes.' if cad else 'FIXED MESH: sizing and layer controls are unavailable. Click Remesh verified pipe with Gmsh above, or scan a CAD geometry. Imported meshes must be remeshed externally.')
    def update_layer_total(self,*_):
        try:
            h=positive(self.bulk_first.text(),'First layer thickness');n=integer(self.bulk_layers.text(),'Layers',1,50);r=positive(self.bulk_ratio.text(),'Growth ratio')
            if not 1<=r<=3:raise ValueError('Growth must be 1–3')
            self.layer_total.setText(f'Batch request: first thickness {h:g} m; last {h*r**(n-1):g} m; total {h*sum(r**j for j in range(n)):g} m. Apply to selected walls to use.')
        except (ValueError,OverflowError):self.layer_total.setText('Enter a valid positive first thickness, layer count (1–50) and growth (1–3).')
    def apply_local_selection(self):
        rows={i.row() for i in self.layer_table.selectedIndexes()}
        if not rows or not self.layer_table.isEnabled():raise ValueError('Select editable CAD faces first')
        h=float(self.bulk_local.text())
        if not np.isfinite(h) or h<0:raise ValueError('Local size must be nonnegative; 0 means bulk size')
        for r in rows:self.layer_table.item(r,2).setText(str(h))
        self.mesh_info.setText(f'Local size {h:g} m applied to {len(rows)} faces. Generate mesh to use it.')
    def current_layers(self):
        d={}
        for r in range(self.layer_table.rowCount()):
            d[self.layer_table.item(r,0).text()]=dict(h=self.layer_table.item(r,2).text(),enabled=self.layer_table.cellWidget(r,3).isChecked(),first=self.layer_table.item(r,4).text(),layers=self.layer_table.item(r,5).text(),ratio=self.layer_table.item(r,6).text())
        return d
    def sync_layers(self,*_):
        if not hasattr(self,'layer_table') or self._syncing:return
        self.layer_cache.update(self.current_layers());a=self.assignments();d=self.current_conditions();self.layer_table.setRowCount(len(a))
        for r,(n,group) in enumerate(a.items()):
            b=self.layer_cache.get(n,dict(h='0',enabled=False,first=self.bulk_first.text(),layers=self.bulk_layers.text(),ratio=self.bulk_ratio.text()));wall=d.get(group,{}).get('type')=='wall';cad=self.meta and self.meta.get('source') in ('cad','cylinder','sudo90','ahmed25','ve_step')
            for j,v in [(0,n),(1,group),(2,b['h']),(4,b['first']),(5,b['layers']),(6,b['ratio'])]:self.layer_table.setItem(r,j,cell(v,bool(cad) and (j==2 or (wall and j>=4))))
            check=QCheckBox();check.setChecked(bool(b['enabled'] and wall and cad));check.setEnabled(bool(wall and cad));self.layer_table.setCellWidget(r,3,check)
    def select_layer_walls(self):
        from PySide6.QtCore import QItemSelectionModel
        self.layer_table.clearSelection();sel=self.layer_table.selectionModel();d=self.current_conditions()
        for r in range(self.layer_table.rowCount()):
            if d.get(self.layer_table.item(r,1).text(),{}).get('type')=='wall':sel.select(self.layer_table.model().index(r,0),QItemSelectionModel.SelectionFlag.Select|QItemSelectionModel.SelectionFlag.Rows)
    def apply_layer_selection(self):
        rows={i.row() for i in self.layer_table.selectedIndexes()}
        if not rows:raise ValueError('Select wall faces in the layer table')
        if any(not self.layer_table.cellWidget(r,3).isEnabled() for r in rows):raise ValueError('Layers apply only to CAD faces assigned to a wall')
        first=positive(self.bulk_first.text(),'First layer height');count=integer(self.bulk_layers.text(),'Layer count',1,50);ratio=positive(self.bulk_ratio.text(),'Growth ratio')
        if not 1<=ratio<=3:raise ValueError('Growth must be 1–3')
        for r in rows:
            for j,w in [(4,self.bulk_first),(5,self.bulk_layers),(6,self.bulk_ratio)]:self.layer_table.item(r,j).setText(w.text())
            self.layer_table.cellWidget(r,3).setChecked(True)
        self.mesh_info.setText(f'{count} requested layers, first normal thickness {first:g} m, total {first*sum(ratio**j for j in range(count)):g} m, growth {ratio:g} on {len(rows)} faces. Surface h unchanged. Generate mesh to use these settings.')
    def disable_layers(self):
        for r in {i.row() for i in self.layer_table.selectedIndexes()}:self.layer_table.cellWidget(r,3).setChecked(False)
    def mesh_request(self):
        self.require_geometry();assign,cond=self.get_boundaries();req=dict(self.scan_req);req.update(h=positive(self.bulk_h.text(),'Bulk h'),cap=integer(self.cap.text(),'Cell cap',1,10000000),mesh_threads=integer(self.mesh_threads.text(),'Mesh threads',1,64),layer_smoothing=integer(self.layer_smoothing.text(),'Layer smoothing rings',1,50));layers=self.current_layers();req['local']={k:float(v['h']) for k,v in layers.items()};req['layers']={k:{p:v[p] for p in ('enabled','first','layers','ratio')} for k,v in layers.items()}
        if any(v['enabled'] and cond[assign[k]]['type']!='wall' for k,v in layers.items()):raise ValueError('A boundary layer may only be attached to a wall')
        for k,v in req['layers'].items():
            if v['enabled']:
                v['first']=positive(v['first'],f'First normal thickness on {k}');v['layers']=integer(v['layers'],f'Layer count on {k}',1,50);v['ratio']=positive(v['ratio'],f'Growth on {k}')
                if not 1<=v['ratio']<=3:raise ValueError(f'Growth on {k} must be 1–3')
        req['box']=dict(lo=[float(v) for v in self.box_lo.text().split(',')],hi=[float(v) for v in self.box_hi.text().split(',')],h=positive(self.box_h.text(),'Box h')) if self.box_enabled.isChecked() else None
        return req
    def generate_mesh(self):
        self.require_geometry();self.get_boundaries()
        if self.meta['source'] in ('benchmark','import'):
            self.mesh_key='imported';self.mesh_info.setText('Fixed mesh is ready. To change sizes or layers, first create a Gmsh geometry.');return
        req=self.mesh_request();self.mesh_key=None;self.prepared_key=None;self.pending_mesh_key=json.dumps(req,sort_keys=True);write(self.project/'mesh_request.json',req);self.mesh_info.setText('Generating bulk mesh and selected wall layers...');self.launch('mesh',[self.solver_python.text() if req.get('structured') else self.mesher_python.text(),'-u','-m','nodals_gui.unified_mesh','mesh',str(self.project/'mesh_request.json')])
    def require_mesh(self):
        self.require_geometry()
        if not (self.project/'raw.npz').is_file() or self.mesh_key is None:raise ValueError('Generate/verify the mesh first')
        if self.mesh_key!='imported' and json.dumps(self.mesh_request(),sort_keys=True)!=self.mesh_key:raise ValueError('Mesh controls changed: regenerate the mesh')
    def mesh_complete(self):
        audit=read(self.project/'mesh_report.json');self.mesh_key=self.pending_mesh_key
        lines=[f"Mesh accepted: {audit['nodes']:,} nodes, {audit['tets']:,} tets; {audit.get('layer_child_tets',0):,} layer child tets; minimum mean-ratio quality {audit['min_quality']:.4g}."]
        def fmt(v):return ' / '.join(f'{x:.5g}' for x in v) if v is not None else 'not traceable'
        for tag,r in audit['faces'].items():
            if 'requested_first_height_m' not in r:continue
            lines.append(f"Face {tag}: requested {r['requested_layers']} layers, first {r['requested_first_height_m']:.5g} m; total {r['requested_total_thickness_m']:.5g} m.")
            lines.append('Measured layer count min/median/max: '+fmt(r.get('actual_layer_count_min_median_max'))+'; first normal thickness [m]: '+fmt(r.get('actual_first_height_m_min_median_max'))+'; total thickness [m]: '+fmt(r.get('actual_total_thickness_m_min_median_max'))+'.')
            lines.append('Adjacent tetrahedron centroid distance [m] min/median/max: '+fmt(r.get('centroid_distance_m'))+'.')
            lines.extend('WARNING: '+w for w in r.get('warnings',[]))
        lines.append('See mesh_report.json for each face.');self.mesh_info.setText('\n'.join(lines));self.status.setText('Mesh ready. Prepare the editable case.')
    def open_mesh_log(self):
        if not self.project or not (self.project/'mesh.log').is_file():raise ValueError('No mesh log yet')
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.project/'mesh.log')))
    def open_mesh_report(self):
        self.require_mesh();QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.project/'mesh_report.json')))
    def open_mesh(self):
        self.require_mesh();path=self.project/'mesh.vtu'
        if not path.is_file():raise ValueError('Mesh preview is not written; inspect meshing log')
        self.open_paraview(path)

    def build_review(self):
        l=self.page(NAMES[4]);self.note(l,'Prepare writes an independent named-mesh NPZ and editable model.case using the frozen solver templates. Review the complete JSON. Advanced numerical controls can be edited here; geometry, physical BCs and solver-family changes must be made on their own pages.')
        r=QHBoxLayout();l.addLayout(r);self.button(r,'Prepare editable case',lambda:self.guard(self.prepare));self.button(r,'Save case edits',lambda:self.guard(self.save_edits));self.button(r,'Open project folder',lambda:self.guard(self.open_project));self.edit_case=QPlainTextEdit();l.addWidget(self.edit_case,1);self.review_info=self.note(l,'Prepare after all geometry, physics, BC and mesh controls are set.')
    def prepare_data(self):
        self.require_mesh();s=self.get_settings();a,b=self.get_boundaries();return dict(settings=s,assignments=a,conditions=b)
    def prepare(self):
        req=self.prepare_data();self.prepared_key=None;self.pending_prepare_key=json.dumps(req,sort_keys=True);write(self.project/'prepare.json',req);self.launch('prepare',[self.solver_python.text(),'-u','-m','nodals_gui.unified_bridge',self.scan_req['solver_root'],str(self.project)])
    def prepare_complete(self):
        self.prepared_key=self.pending_prepare_key;self.prepared_cfg=read(self.project/'model.case');self.edit_case.setPlainText((self.project/'model.case').read_text());self.review_info.setText('Prepared: '+str(self.project/'model.case'));self.status.setText('Case ready. You may run the simulation.')
    def require_prepared(self):
        req=self.prepare_data()
        if self.prepared_key is None or self.prepared_key!=json.dumps(req,sort_keys=True):raise ValueError('Geometry/physics/patch controls changed or case not prepared. Prepare again.')
    def save_edits(self):
        self.require_prepared();cfg=json.loads(self.edit_case.toPlainText());base=self.prepared_cfg
        protected=('tau_floor_s','mesh','output','benchmark_spec','boundaries','flow_model','time_scheme','flow_solver','schur','factorization','pcd_cleanup','wall_normal','wall_sampling','bf3','backend','transient_backend','cpu_threads','ranks','density','nu','resident_engine','resident_linear')
        if any(cfg.get(k)!=base.get(k) for k in protected):raise ValueError('Protected mesh/BC/physics/solver selection changed. Use the corresponding pages and prepare again.')
        if cfg.get('allow_linear_miss') or cfg.get('fixed_iterations'):raise ValueError('This GUI requires converged solves; diagnostic overrides are not enabled.')
        write(self.project/'model.case',cfg);self.review_info.setText('Saved editable case.');return cfg

    def build_run(self):
        l=self.page(NAMES[5]);r=QHBoxLayout();l.addLayout(r);self.button(r,'Start solve',lambda:self.guard(self.run));self.button(r,'Stop solve',self.stop);self.button(r,'Open latest in ParaView',lambda:self.guard(self.open_solution));self.button(r,'Open result folder',lambda:self.guard(self.open_result));self.run_status=self.note(l,'No simulation yet.')
        r=QHBoxLayout();l.addLayout(r);self.button(r,'Integrate faces / patches',lambda:self.guard(self.current_face_results));self.button(r,'Integrate saved run…',lambda:self.guard(self.saved_face_results));self.auto_faces=QCheckBox('Integrate after convergence');self.auto_faces.setChecked(True);r.addWidget(self.auto_faces);r.addStretch(1)
        split=QSplitter(Qt.Orientation.Vertical);l.addWidget(split,1);self.fig=Figure(figsize=(8,4),layout='constrained');self.ax=self.fig.add_subplot(111);self.canvas=FigureCanvasQTAgg(self.fig);self.canvas.setMinimumHeight(260);split.addWidget(self.canvas);self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.document().setMaximumBlockCount(5000);split.addWidget(self.log);self.results=QPlainTextEdit();self.results.setReadOnly(True);split.addWidget(self.results);split.setSizes([320,160,190]);self.plot([])
    def solver_command(self,cfg):
        if cfg.get('resident_engine')=='p2p1':return ['-m','p2p1.runner']
        if cfg.get('resident_engine')=='brp0':return ['-m','brp0.runner']
        if cfg.get('resident_engine')=='mpi':return ['-m','cpu_mpi.runner']
        if cfg.get('resident_engine')=='perf13':
            return ['-m','perf13.runner','--solver-root',self.scan_req['solver_root']]
        if cfg.get('resident_engine')=='perf10':
            return [str(ROOT.parent/'installers/resident/resident/run_resident.py'),'--solver-root',self.scan_req['solver_root']]
        script='run_unified.py'
        return [str(Path(self.scan_req['solver_root'])/script)]
    def run(self):
        cfg=self.save_edits();self.run_dir=None;self.history_mtime=None;self.log.clear();self.results.clear();self.plot([]);self.run_status.setText('Starting '+cfg['flow_model']+' / '+cfg['time_scheme'])
        args=(['--cores',str(cfg['ranks'])] if cfg.get('resident_engine')=='mpi' else
              ['--gpu',self.fields['gpu'].text(),'--threads',self.fields['threads'].text()])
        self.launch('solve',[self.solver_python.text(),'-u',*self.solver_command(cfg),str(self.project/'model.case'),*args])
    def launch(self,stage,cmd):
        if self.busy():raise RuntimeError('Another job is active')
        self.active=stage;self.buffer='';self.job_dir=self.face_run if stage=='faces' else self.project
        if stage=='mesh':
            path=self.job_dir/'mesh.log'
            if path.exists():path.replace(path.with_name('mesh_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.log'))
        self.token=self.job_dir/f'stop_{stage}_{datetime.datetime.now().strftime("%H%M%S_%f")}';self.proc.setWorkingDirectory(str(ROOT));self.proc.setProgram(sys.executable);self.proc.setArguments(['-u','-m','nodals_gui.managed_run',str(self.token),*map(str,cmd)]);self.status.setText(stage.capitalize()+' in progress. Detailed log is in Solve & results.');self.proc.start()
    def receive(self):
        text=bytes(self.proc.readAllStandardOutput()).decode(errors='replace');self.buffer+=text;lines=self.buffer.split('\n');self.buffer=lines.pop()
        for line in lines:
            if line.startswith('OUTPUT ') and self.active=='solve':self.run_dir=Path(line[7:].strip());self.run_status.setText(str(self.run_dir))
            self.log.appendPlainText(line)
            if self.active and self.active!='solve':
                with (self.job_dir/f'{self.active}.log').open('a') as f:f.write(line+'\n')
        if self.active=='solve':self.poll_history()
    def process_error(self,e):
        if self.proc.state()==QProcess.ProcessState.NotRunning:self.status.setText('Could not start process: '+self.proc.errorString());self.active=None
    def finished(self,code,*_):
        self.receive();stage=self.active;self.active=None
        if self.buffer:
            self.log.appendPlainText(self.buffer)
            if stage and stage!='solve':
                with (self.job_dir/f'{stage}.log').open('a') as f:f.write(self.buffer+'\n')
            self.buffer=''
        if code!=0:
            self.status.setText(f'{stage} stopped or failed (exit {code}). Inspect log; incomplete runs are not marked passed.')
            if stage=='solve':self.finish_result(code)
            else:
                if stage=='scan':self.pipe_preset=None
                if stage=='mesh':
                    path=self.job_dir/'mesh.log'
                    tail='\n'.join(path.read_text(errors='replace').splitlines()[-16:]) if path.is_file() else '(No worker output)'
                    self.mesh_info.setText('Mesh failed (exit '+str(code)+'). No mesh accepted.\n'+tail+'\nFull log: '+str(path))
                    self.alert('Mesh failed (exit '+str(code)+').\n'+tail[-1600:]+'\nFull log: '+str(path))
                else:self.alert(f'{stage} failed. See {self.job_dir}/{stage}.log and Solve & results.')
            return
        try:
            if stage=='scan':self.scan_complete()
            elif stage=='mesh':self.mesh_complete()
            elif stage=='prepare':self.prepare_complete()
            elif stage=='solve':self.finish_result(code)
            elif stage=='faces':self.faces_complete()
        except Exception as e:self.alert(e)
    def stop(self):
        if self.busy() and self.token:self.token.touch();self.status.setText('Stop requested. Already-written output will be retained.')
    def poll_history(self):
        if not self.run_dir:return
        try:
            path=self.run_dir/'history.json';stamp=path.stat().st_mtime_ns
            if stamp!=self.history_mtime:
                h=read(path);self.plot(h);self.history_mtime=stamp
        except (OSError,ValueError,TypeError):pass
    def plot(self,h):
        self.ax.clear();self.ax.set_yscale('log');trans=bool(h and 'time' in h[-1]);self.ax.set_xlabel('Time [s]' if trans else 'Outer iteration',fontsize=15);self.ax.set_ylabel('Residual',fontsize=15);self.ax.tick_params(labelsize=13);self.ax.grid(True,alpha=.3)
        for key,label in [('nonlinear_mom','Momentum'),('nonlinear_cont','Continuity'),('p2_k','k'),('p2_tau','τ'),('br_k','k'),('br_tau','τ'),('step_rel','Picard relative')]:
            x=[];y=[]
            for i,r in enumerate(h):
                try:v=float(r[key]);t=float(r.get('time',r.get('it',i+1)))
                except (KeyError,ValueError,TypeError):continue
                if np.isfinite(v) and v>=0:x.append(t);y.append(max(v,1e-30))
            if x:self.ax.plot(x,y,lw=2.8,label=label,marker='.' if len(x)<25 else None)
        if self.ax.lines:self.ax.legend(fontsize=13)
        self.canvas.draw_idle()
    def finish_result(self,code):
        self.poll_history();d={}
        if self.run_dir:
            try:d=read(self.run_dir/'result.json')
            except Exception:
                try:d=read(self.run_dir/'failure.json')
                except Exception:pass
        ok=code==0 and bool(d.get('converged',False));label='CONVERGED' if ok else 'STOPPED / NOT CONVERGED';self.status.setText(label);self.run_status.setText(label+' • '+str(self.run_dir or self.project));summary={k:v for k,v in d.items() if k in ('converged','steps','nodes','tets','dp','seconds','outlet_flux_error_pct','final_mom_rtol','final_cont_rtol','total_fgmres','resident_engine','resident_linear','field_precision','residual_audit_ok','bootstrap_simple_steps','dp_Pa','total_picard','max_abs_vertex_un','yp','ports','wall_patches','error','accepted_steps','last_accepted_time','ranks','mean_ms','miups','pressure_misses','total_pcg','mean_pcg','max_pressure_rtol','P2_nodes','device','buffer_MiB','k_change','tau_change','worker_mib','pressure_true_abs','pressure_true_rtol','pressure_target_abs','amg_effective_sweeps','linear_misses','flux','bytes_per_tet')};self.results.setPlainText(label+'\n'+json.dumps(summary,indent=2,default=str))
        if ok and self.auto_faces.isChecked() and self.run_dir and (self.run_dir/'checkpoint.npz').is_file():
            run=self.run_dir;QTimer.singleShot(0,lambda:self.auto_integrate(run))
    def auto_integrate(self,run):
        if not self.busy() and self.run_dir==run:self.guard(lambda:self.integrate_run(run,False))
    def current_face_results(self):
        if not self.run_dir:raise ValueError('No current run. Use Integrate saved run to open an earlier result.')
        self.integrate_run(self.run_dir,True)
    def saved_face_results(self):
        folder=QFileDialog.getExistingDirectory(self,'Select a run folder containing case.json and checkpoint.npz',str(self.run_dir or self.project or Path.home()/'Downloads'))
        if folder:self.integrate_run(Path(folder),True)
    def integrate_run(self,run,show):
        run=Path(run).resolve()
        for name in ('case.json','checkpoint.npz'):
            if not (run/name).is_file():raise ValueError('Select a run with '+name)
        self.face_run=run;self.show_face_dialog=show;report=run/'surface_integrals.json'
        if report.is_file() and report.stat().st_mtime_ns>=(run/'checkpoint.npz').stat().st_mtime_ns:
            self.faces_complete();return
        self.launch('faces',[self.solver_python.text(),'-u','-m','nodals_gui.unified_surface',str(run)])
    def faces_complete(self):
        path=self.face_run/'surface_integrals.json';d=read(path);self.status.setText('Surface integration ready: '+str(path))
        if self.face_run==self.run_dir:self.results.appendPlainText('\nSurface integrals ready. Use Integrate faces / patches to view pressure and traction.\n'+str(path))
        if self.show_face_dialog:
            from .unified_face_results import FaceResults
            FaceResults(self,d).exec()
    def open_project(self):
        if not self.project:raise ValueError('No project yet')
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.project)))
    def open_result(self):
        if not self.run_dir:raise ValueError('No run yet')
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.run_dir)))
    def open_paraview(self,path):
        exe=shutil.which('paraview')
        if not exe:raise ValueError('ParaView executable is not on PATH')
        subprocess.Popen([exe,'--data='+str(path)],start_new_session=True)
    def open_solution(self):
        if not self.run_dir:raise ValueError('No run yet')
        p=self.run_dir/'flow.pvd'
        if not p.is_file():
            opts=sorted(self.run_dir.rglob('*.vtu'))
            if not opts:raise ValueError('No VTU/PVD output yet')
            p=opts[-1]
        self.open_paraview(p)
