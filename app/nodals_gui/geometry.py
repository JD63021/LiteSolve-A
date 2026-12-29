"""L4/L5 single-fluid-solid STEP workspace; all meshing runs in a child process."""
import json,sys,tempfile,datetime
from pathlib import Path
import numpy as np
from PySide6.QtCore import QProcess,Qt
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QSplitter,QLabel,QPushButton,QLineEdit,QFileDialog,QTableWidget,QTableWidgetItem,QComboBox,QPlainTextEdit,QMessageBox,QHeaderView,QAbstractItemView,QCheckBox,QScrollArea,QTabWidget,QGridLayout)
from . import core,preprocess


class FaceView(QWidget):
    def __init__(self,select):
        super().__init__();self.select=select;self.actors={};self.view=None;self.layout_=QVBoxLayout(self);hint=QLabel('Click a face or select its row. Yellow = selected.');hint.setWordWrap(True);self.layout_.addWidget(hint)
    def initialize(self):
        if self.view:return
        import vtkmodules.vtkRenderingOpenGL2, vtkmodules.vtkInteractionStyle
        import vtkmodules.qt
        vtkmodules.qt.PyQtImpl="PySide6"
        from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
        from vtkmodules.vtkRenderingCore import vtkRenderer,vtkCellPicker
        self.view=QVTKRenderWindowInteractor(self);self.layout_.addWidget(self.view,1);self.renderer=vtkRenderer();self.renderer.SetBackground(.12,.15,.20);self.view.GetRenderWindow().AddRenderer(self.renderer);self.view.Initialize()
        self.picker=vtkCellPicker();self.picker.SetTolerance(.005)
        self.view.GetRenderWindow().GetInteractor().AddObserver('LeftButtonPressEvent',self.pick)
    def pick(self,caller,event):
        x,y=caller.GetEventPosition();self.picker.Pick(x,y,0,self.renderer);a=self.picker.GetActor()
        if a:
            for tag,actor in self.actors.items():
                if actor==a:self.select(tag);break
    def load(self,path):
        # VTK builds using X11 may abort the process before raising an exception.
        from PySide6.QtGui import QGuiApplication
        if QGuiApplication.platformName() in ('offscreen','minimal'):
            raise RuntimeError('The interactive VTK view requires a desktop display')
        self.initialize();self.renderer.RemoveAllViewProps();self.actors={}
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkPolyData,vtkCellArray
        from vtkmodules.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
        from vtkmodules.vtkRenderingCore import vtkPolyDataMapper,vtkActor
        with np.load(path,allow_pickle=False) as m:
            X=m['X'];pts=vtkPoints();pts.SetData(numpy_to_vtk(np.ascontiguousarray(X),deep=True))
            for key in m.files:
                if not key.startswith('face_'):continue
                tag=int(key[5:]);tri=m[key];cells=vtkCellArray();cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0,3*(len(tri)+1),3,dtype=np.int64),deep=True),numpy_to_vtkIdTypeArray(np.ascontiguousarray(tri,dtype=np.int64).ravel(),deep=True))
                poly=vtkPolyData();poly.SetPoints(pts);poly.SetPolys(cells);mapper=vtkPolyDataMapper();mapper.SetInputData(poly);actor=vtkActor();actor.SetMapper(mapper);actor.GetProperty().SetEdgeVisibility(True);actor.GetProperty().SetEdgeColor(.19,.24,.3);self.actors[tag]=actor;self.renderer.AddActor(actor)
        self.highlight(set());self.renderer.ResetCamera();self.view.GetRenderWindow().Render()
    def highlight(self,tags):
        for tag,actor in self.actors.items():actor.GetProperty().SetColor(*((1.,.78,.15) if tag in tags else (.47,.71,.86)))
        if self.view:self.view.GetRenderWindow().Render()


class Geometry(QWidget):
    def __init__(self,workspace):
        super().__init__();self.workspace=workspace;self.metadata=None;self.scan_step=None;self.scan_dir=tempfile.TemporaryDirectory(prefix='nodals-cad-');self.project=None;self.mode=None
        layout=QVBoxLayout(self);form=QFormLayout();form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows);layout.addLayout(form)
        self.step=self.path_row(form,'Fluid STEP',False,'');self.dest=self.path_row(form,'Project parent',True,str(Path.home()/'NodalS_projects'))
        self.step.textChanged.connect(self.invalidate)
        bar=QHBoxLayout();layout.addLayout(bar);self.scan_btn=QPushButton('1. Scan STEP');self.scan_btn.clicked.connect(self.scan);bar.addWidget(self.scan_btn);self.demo_btn=QPushButton('Use demo duct');self.demo_btn.clicked.connect(self.demo);bar.addWidget(self.demo_btn);b=QPushButton('Assign demo ports');b.clicked.connect(self.demo_ports);bar.addWidget(b)
        self.note=QLabel('One closed fluid solid. STEP units are converted to metres by Gmsh.');self.note.setWordWrap(True);layout.addWidget(self.note)
        vertical=QSplitter(Qt.Orientation.Vertical);layout.addWidget(vertical,1);splitter=QSplitter(Qt.Orientation.Horizontal);vertical.addWidget(splitter)
        left=QWidget();ll=QVBoxLayout(left);self.faces=QTableWidget(0,4);self.faces.setHorizontalHeaderLabels(['Surface ID','Type','Area [m²] / centre [m]','Patch name']);self.faces.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents);self.faces.horizontalHeader().setStretchLastSection(True);self.faces.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows);self.faces.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection);self.faces.itemSelectionChanged.connect(self.highlight);ll.addWidget(self.faces)
        row=QHBoxLayout();self.group=QLineEdit('wall');row.addWidget(self.group);b=QPushButton('Assign selected faces');b.clicked.connect(self.assign);row.addWidget(b);ll.addLayout(row);splitter.addWidget(left)
        self.preview=FaceView(self.select_face);splitter.addWidget(self.preview);splitter.setSizes([620,480])
        details=QTabWidget();vertical.addWidget(details);vertical.setSizes([420,300]);vertical.setStretchFactor(0,3);vertical.setStretchFactor(1,2)
        boundary=QWidget();bl=QVBoxLayout(boundary);details.addTab(boundary,'Boundary conditions')
        bar=QHBoxLayout();bl.addLayout(bar);self.model=QComboBox();self.model.addItems(['laminar','ktau_sst']);self.model.currentTextChanged.connect(self.sync_patches);bar.addWidget(QLabel('Physics'));bar.addWidget(self.model);b=QPushButton('2. Update patch table');b.clicked.connect(self.sync_patches);bar.addWidget(b)
        self.patches=QTableWidget(0,9);self.patches.setHorizontalHeaderLabels(['Name','Type','Ux, Uy, Uz [m/s]','k [m²/s²]','omega [1/s]','p [Pa]','Monitor force','Local h [m]','Faces']);self.patches.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents);bl.addWidget(self.patches,1)
        settings=QWidget();sf=QFormLayout(settings);sf.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows);self.fields={}
        for key,label,val in [('h','Global tetra size [m]','0.005'),('density','Density [kg/m³]','1.0'),('nu','Kinematic viscosity [m²/s]','1e-5'),('threads','OpenMP threads','32'),('iterations','Max SIMPLE iterations','1200'),('outer_rtol','Outer change tolerance','1e-5'),('global_rtol','Global residual tolerance','0.01'),('low','Spalding lower y+','30'),('high','Spalding upper y+','100'),('tau','Turbulence target y+','100'),('ray_max','Max wall ray [m]','0.05')]:
            w=QLineEdit(val);self.fields[key]=w;sf.addRow(label,w)
        self.sampling=QComboBox();self.sampling.addItems(['adaptive','centroid']);sf.addRow('RANS sampling',self.sampling)
        self.preset=QComboBox();self.preset.addItems(['Narrow 30–100 / 100','Wide 30–300 / 300','Custom']);self.preset.currentIndexChanged.connect(self.apply_preset);sf.addRow('RANS preset',self.preset)
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(settings);details.addTab(scroll,'Physics & mesh settings')
        actions=QVBoxLayout();layout.addLayout(actions);self.mesh_btn=QPushButton('3. Generate tetrahedral mesh and editable case');self.mesh_btn.clicked.connect(self.generate);actions.addWidget(self.mesh_btn)
        b=QPushButton('View generated mesh');b.clicked.connect(self.view_mesh);actions.addWidget(b)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumBlockCount(3000);details.addTab(self.log,'Mesh log')
        self.proc=QProcess(self);self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels);self.proc.readyReadStandardOutput.connect(self.read_output);self.proc.finished.connect(self.finished);self.proc.errorOccurred.connect(self.error)
    def path_row(self,form,label,folder,default):
        box=QWidget();row=QHBoxLayout(box);row.setContentsMargins(0,0,0,0);edit=QLineEdit(default);row.addWidget(edit,1);b=QPushButton('Browse');row.addWidget(b)
        def choose():
            p=QFileDialog.getExistingDirectory(self,label,edit.text()) if folder else QFileDialog.getOpenFileName(self,label,edit.text(),'STEP (*.step *.stp *.STEP *.STP)')[0]
            if p:edit.setText(p)
        b.clicked.connect(choose);form.addRow(label,box);return edit
    def busy(self):return self.proc.state()!=QProcess.ProcessState.NotRunning
    def invalidate(self,*_):
        self.metadata=None;self.scan_step=None;self.faces.setRowCount(0);self.patches.setRowCount(0);self.note.setText('STEP changed — scan again before meshing.')
    def demo(self):
        p=Path(__file__).resolve().parent/'examples'/'duct_200x40x40mm.step';self.step.setText(str(p));self.model.setCurrentText('laminar');self.fields['h'].setText('.006');self.fields['nu'].setText('1e-5');self.note.setText('Demo duct along +X; scan, then select the x=0 and x=0.2 m end faces.')
    def demo_ports(self):
        try:
            if not self.metadata or self.scan_step.name!='duct_200x40x40mm.step':raise ValueError('Scan the supplied demo STEP first.')
            found=[]
            for i,s in enumerate(self.metadata['surfaces']):
                x=s['center'][0]
                if abs(x)<1e-8:name='inlet';found.append(name)
                elif abs(x-.2)<1e-8:name='outlet';found.append(name)
                else:name='wall'
                self.faces.item(i,3).setText(name)
            if sorted(found)!=['inlet','outlet']:raise ValueError('Demo STEP dimensions unexpected. Assign faces manually.')
            self.sync_patches()
        except Exception as e:QMessageBox.critical(self,'Demo ports',str(e))
    def view_mesh(self):
        if not self.project or not (self.project/'mesh.vtu').is_file():
            self.note.setText('Generate a mesh first.');return
        self.workspace.results.load(self.project/'mesh.vtu',float(core.read_json(self.project/'model.case')['density']));self.workspace.results.edges.setChecked(True);self.workspace.tabs.setCurrentWidget(self.workspace.results)
    def apply_preset(self,i):
        if i<2:
            self.fields['low'].setText('30');self.fields['high'].setText('100' if i==0 else '300');self.fields['tau'].setText('100' if i==0 else '300')
    def start_worker(self,mode,args):
        self.mode=mode;self.log.clear();self.setEnabled(False);self.proc.setProgram(sys.executable);self.proc.setArguments(['-u','-m','nodals_gui.mesh_worker',*args]);self.proc.setWorkingDirectory(str(Path(__file__).resolve().parent.parent));self.workspace.set_running(True);self.proc.start()
    def scan(self):
        try:
            if self.workspace.busy():raise ValueError('Allow current calculation to finish.')
            p=Path(self.step.text()).expanduser().resolve()
            if not p.is_file():raise ValueError('Select a STEP file.')
            self.scan_step=p;self.metadata=None;self.start_worker('scan',['scan',str(p),'--out',self.scan_dir.name])
        except Exception as e:QMessageBox.critical(self,'CAD error',str(e))
    def read_output(self):self.log.appendPlainText(bytes(self.proc.readAllStandardOutput()).decode('utf-8',errors='replace'))
    def error(self,*_):
        if not self.busy():self.workspace.set_running(False)
        self.note.setText('Meshing process error: '+self.proc.errorString())
    def finished(self,code,status):
        self.read_output();self.workspace.set_running(False)
        if code!=0 or status!=QProcess.ExitStatus.NormalExit:self.note.setText('Meshing failed. See log below. No new case selected.');return
        try:
            if self.mode=='scan':
                d=Path(self.scan_dir.name);self.metadata=core.read_json(d/'cad.json');self.populate();self.preview.load(d/'preview.npz');b=self.metadata['bounds'];self.note.setText(f"{len(self.metadata['surfaces'])} CAD surfaces | volume {self.metadata['volume_m3']:.5g} m³ | extents {[round(b[i+3]-b[i],6) for i in range(3)]} m. Assign inlet/outlet and named walls.")
            else:
                report=core.read_json(self.project/'mesh_report.json');case=self.project/'model.case';core.validate(self.workspace.root.text(),case);self.workspace.case.setText(str(case));self.workspace.load_case();self.workspace.status.setText(f"Mesh ready: {report['nodes']:,} nodes, {report['tets']:,} tets. Review JSON then Run case.");self.note.setText(f"Mesh ready: min mean-ratio quality {report['quality_mean_ratio_min']:.3g}. See mesh_report.json.");self.log.appendPlainText(str(self.project))
        except Exception as e:QMessageBox.critical(self,'Preprocessing error',str(e))
    def populate(self):
        self.faces.setRowCount(0)
        for i,s in enumerate(self.metadata['surfaces']):
            self.faces.insertRow(i)
            for j,value in enumerate([str(s['tag']),s['type'],f"{s['area']:.5g} / "+', '.join(f'{x:.5g}' for x in s['center']),'wall']):
                item=QTableWidgetItem(value)
                if j<3:item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.faces.setItem(i,j,item)
        self.sync_patches()
    def select_face(self,tag):
        for i in range(self.faces.rowCount()):
            if int(self.faces.item(i,0).text())==tag:self.faces.selectRow(i);self.faces.scrollToItem(self.faces.item(i,0));break
    def highlight(self):
        tags={int(self.faces.item(i.row(),0).text()) for i in self.faces.selectionModel().selectedRows() if self.faces.item(i.row(),0)};self.preview.highlight(tags)
    def assign(self):
        for i in self.faces.selectionModel().selectedRows():self.faces.item(i.row(),3).setText(self.group.text().strip())
        self.sync_patches()
    def assignments(self):return {self.faces.item(i,0).text():self.faces.item(i,3).text().strip() for i in range(self.faces.rowCount())}
    def read_patches(self):
        d={}
        for i in range(self.patches.rowCount()):
            name=self.patches.item(i,0).text();item=lambda j:self.patches.item(i,j).text().strip();d[name]=dict(type=self.patches.cellWidget(i,1).currentText(),velocity=[s.strip() for s in item(2).split(',')],k=item(3),omega=item(4),pressure_Pa=item(5),monitor_traction=self.patches.cellWidget(i,6).isChecked(),size_m=item(7))
        return d
    def sync_patches(self,*_):
        if not hasattr(self,'patches'):return
        old=self.read_patches();assign=self.assignments();names=sorted(set(assign.values()));self.patches.setRowCount(0);model=self.model.currentData() or self.model.currentText();types=['velocity_inlet','pressure_outlet','no_slip'] if model=='laminar' else ['velocity_inlet','pressure_outlet','wall_function','slip']
        for i,name in enumerate(names):
            self.patches.insertRow(i);p=old.get(name,{});typ=p.get('type', 'velocity_inlet' if name.lower().startswith('inlet') else 'pressure_outlet' if name.lower().startswith('outlet') else types[2]);typ=typ if typ in types else types[2]
            vals={0:name,2:', '.join(map(str,p.get('velocity',['0.025','0','0']))),3:p.get('k','0.001'),4:p.get('omega','10'),5:p.get('pressure_Pa','0'),7:p.get('size_m','0'),8:str(list(assign.values()).count(name))}
            for j,val in vals.items():
                it=QTableWidgetItem(str(val))
                if j in (0,8):it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.patches.setItem(i,j,it)
            c=QComboBox();c.addItems(types);c.setCurrentText(typ);self.patches.setCellWidget(i,1,c);b=QCheckBox();b.setChecked(p.get('monitor_traction',True));self.patches.setCellWidget(i,6,b)
    def generate(self):
        try:
            if self.workspace.busy():raise ValueError('Allow current calculation to finish.')
            if not self.metadata or not self.scan_step:raise ValueError('Scan the STEP file first.')
            root=Path(self.workspace.root.text()).expanduser().resolve();solver_python=self.workspace.python.text().strip()
            if not (root/'generalized_cpu/named_mesh.py').is_file() or not solver_python:raise ValueError('Set NodalS root and solver Python in workspace header.')
            settings={k:v.text() for k,v in self.fields.items()};settings.update(model=self.model.currentText(),sampling=self.sampling.currentText())
            assign=self.assignments();patches=self.read_patches();groups,bcs,sizes=preprocess.patch_specs(self.metadata,assign,patches,settings['model'],preprocess.positive(settings['h'],'Mesh size'))
            parent=Path(self.dest.text()).expanduser().resolve();parent.mkdir(parents=True,exist_ok=True);self.project=parent/('nodals_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));preprocess.make_case({},settings,bcs,self.project)
            self.project.mkdir();req=dict(step=str(self.scan_step),metadata=self.metadata,settings=settings,assignments=assign,patches=patches,solver_root=str(root),solver_python=solver_python)
            path=self.project/'mesh_request.json';path.write_text(json.dumps(req,indent=2));self.start_worker('mesh',['mesh',str(path)])
        except Exception as e:QMessageBox.critical(self,'Mesh setup error',str(e))
