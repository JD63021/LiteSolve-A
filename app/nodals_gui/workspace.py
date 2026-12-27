"""NodalS workspace: nonblocking execution, history plots, embedded VTK."""
import codecs
import json
import sys
import shutil
from pathlib import Path
from PySide6.QtCore import QProcess, QSettings, QTimer, Qt
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLineEdit,
    QPushButton,QFileDialog,QLabel,QPlainTextEdit,QTabWidget,QComboBox,QCheckBox,
    QMessageBox,QDoubleSpinBox,QApplication,QGridLayout,QScrollArea,QSizePolicy,QStackedWidget,QDialog)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT
from . import core
from .readability import scroll_plot


class Results(QWidget):
    def __init__(self,cht=False,controls='full'):
        super().__init__();self.cht=cht;self.grid=None;self.view=None;self.run=None;self.density=1.;self.loaded_path=None;self._surface_cache={};self._camera_pending=False;self._refresh_pending=False;self.pv_panel=None;self.desktop_panel=None;self.expanded=None;self.loaded_density=None
        layout=QVBoxLayout(self);bar=QGridLayout();layout.addLayout(bar)
        for i,(name,callback) in enumerate( [('Open VTU',self.open),('Latest VTU',self.latest),('Reset camera',self.reset),('Open in ParaView',self.paraview)]):
            if controls!='full' and name!='Reset camera':continue
            b=QPushButton(name);b.clicked.connect(callback);bar.addWidget(b,i//2,i%2)
        self.engine_bar=QWidget();eng=QHBoxLayout(self.engine_bar);eng.setContentsMargins(0,0,0,0);layout.addWidget(self.engine_bar)
        self.engine=QComboBox();self.engine.addItems(['LiteSolve Viewer','ParaView (Trame)','ParaView Desktop (X11, experimental)']);eng.addWidget(QLabel('Visualization engine'));eng.addWidget(self.engine,1);self.engine.currentIndexChanged.connect(self.change_engine)
        self.expand_btn=QPushButton('Expand viewer');self.expand_btn.clicked.connect(self.expand_viewer);eng.addWidget(self.expand_btn);self.expand_btn.hide()
        if controls=='mesh':self.engine_bar.hide()
        self.native_controls=QWidget();native_layout=QVBoxLayout(self.native_controls);native_layout.setContentsMargins(0,0,0,0);layout.addWidget(self.native_controls)
        bar=QHBoxLayout();native_layout.addLayout(bar)
        self.field=QComboBox();self.field.currentTextChanged.connect(self.render);bar.addWidget(self.field)
        self.edges=QCheckBox('Mesh edges');self.edges.toggled.connect(self.render);bar.addWidget(self.edges)
        self.cut=QCheckBox('Slice');self.cut.toggled.connect(self.render);bar.addWidget(self.cut)
        self.axis=QComboBox();self.axis.addItems(['X','Y','Z']);self.axis.setCurrentIndex(2);self.axis.currentIndexChanged.connect(self.render);bar.addWidget(self.axis)
        self.fraction=QDoubleSpinBox();self.fraction.setRange(0,1);self.fraction.setSingleStep(.05);self.fraction.setValue(.5);self.fraction.valueChanged.connect(self.render);bar.addWidget(self.fraction)
        bar=QHBoxLayout();native_layout.addLayout(bar)
        if controls=='mesh':
            self.field.hide();self.cut.hide();self.axis.hide();self.fraction.hide()
        self.region=QComboBox();self.region.addItems(['All regions','Hot fluid','Cold fluid','Solid']);self.region.currentIndexChanged.connect(self.render);self.region.setVisible(cht);bar.addWidget(self.region)
        b=QPushButton('Save PNG');b.clicked.connect(self.save_png);bar.addWidget(b)
        self.note=QLabel('Open a completed VTU or select Latest VTU.' if controls=='full' else '');self.note.setWordWrap(True);layout.addWidget(self.note);self.layout_=layout
        self.view_stack=QStackedWidget();self.placeholder=QWidget();self.view_stack.addWidget(self.placeholder);layout.addWidget(self.view_stack,1)
    def change_engine(self,index):
        if self.pv_panel:self.pv_panel.stop()
        if self.desktop_panel:self.desktop_panel.stop()
        if index==0:
            self.expand_btn.hide();self.native_controls.show();self.view_stack.setCurrentWidget(self.view if self.view is not None else self.placeholder);self.schedule_refresh();return
        try:
            if not self.loaded_path or not Path(self.loaded_path).is_file():raise ValueError("Load a saved VTU first.")
            if index==1:
                from .pv_panel import ParaViewPanel,configure
                config=configure(self)
                if config is None:raise ValueError("ParaView setup cancelled.")
                if self.pv_panel is None:self.pv_panel=ParaViewPanel(self);self.view_stack.addWidget(self.pv_panel)
                panel=self.pv_panel
                self.native_controls.hide();self.view_stack.setCurrentWidget(panel)
                panel.start(self.loaded_path,self.loaded_density,config)
            else:
                from .pv_desktop import DesktopPanel,configure
                exe=configure(self)
                if exe is None:raise ValueError("ParaView setup cancelled.")
                if self.desktop_panel is None:self.desktop_panel=DesktopPanel(self);self.view_stack.addWidget(self.desktop_panel)
                panel=self.desktop_panel
                self.native_controls.hide();self.view_stack.setCurrentWidget(panel)
                # Open in the large host before adopting the foreign window.
                self.expand_viewer()
                panel.start(self.loaded_path,exe)
            self.expand_btn.show()
        except Exception as e:
            if self.expanded is not None:self.expanded.reject()
            QMessageBox.warning(self,"ParaView",str(e));self.engine.setCurrentIndex(0)
    def expand_viewer(self):
        if self.expanded is not None or self.engine.currentIndex()==0:return
        panel=self.pv_panel if self.engine.currentIndex()==1 else self.desktop_panel
        if panel is None:return
        dialog=QDialog(self.window());dialog.setWindowTitle('LiteSolve — '+self.engine.currentText())
        dialog.setWindowFlags(dialog.windowFlags()|Qt.WindowType.WindowMaximizeButtonHint|Qt.WindowType.WindowMinimizeButtonHint)
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        v=QVBoxLayout(dialog);bar=QHBoxLayout();v.addLayout(bar)
        info=QLabel('Expanded visualization • return to Results without rerunning CFD.');info.setWordWrap(True);bar.addWidget(info,1)
        restore=QPushButton('Return to Results');restore.clicked.connect(dialog.accept);bar.addWidget(restore)
        self.view_stack.removeWidget(panel);v.addWidget(panel,1);panel.show();self.expanded=dialog
        def put_back(*_):
            v.removeWidget(panel);panel.setParent(self.view_stack);self.view_stack.addWidget(panel);self.view_stack.setCurrentWidget(panel);panel.show();self.expanded=None;dialog.deleteLater()
        dialog.finished.connect(put_back);dialog.showMaximized()
    def initialize(self):
        if self.view is not None:return
        import vtkmodules.vtkRenderingOpenGL2  # register renderer
        import vtkmodules.vtkInteractionStyle
        import vtkmodules.qt
        vtkmodules.qt.PyQtImpl='PySide6'
        from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
        from vtkmodules.vtkRenderingCore import vtkRenderer,vtkDataSetMapper,vtkActor
        from vtkmodules.vtkRenderingAnnotation import vtkScalarBarActor
        self.view=QVTKRenderWindowInteractor(self);self.view_stack.addWidget(self.view);self.view_stack.setCurrentWidget(self.view)
        self.renderer=vtkRenderer();self.renderer.SetBackground(.12,.15,.20);self.view.GetRenderWindow().AddRenderer(self.renderer)
        self.mapper=vtkDataSetMapper();self.actor=vtkActor();self.actor.SetMapper(self.mapper);self.renderer.AddActor(self.actor)
        self.legend=vtkScalarBarActor();self.legend.SetLookupTable(self.mapper.GetLookupTable());self.renderer.AddActor2D(self.legend)
        self.view.Initialize()
        if self.cht:self.view.GetRenderWindow().GetInteractor().SetInteractorStyle(self._trackball())
    @staticmethod
    def _trackball():
        from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
        return vtkInteractorStyleTrackballCamera()
    def showEvent(self,event):
        super().showEvent(event)
        if self.grid is not None and self.engine.currentIndex()==0:self.schedule_refresh()
    def schedule_refresh(self):
        if not self._refresh_pending:
            self._refresh_pending=True
            QTimer.singleShot(100,self.refresh_visible)
    def refresh_visible(self):
        self._refresh_pending=False
        if self.view is None or self.grid is None or not self.isVisible() or self.engine.currentIndex()!=0:return
        # Native Qt window must be mapped before its first OpenGL render.
        self.view.show()
        self.render()
    def open(self):
        p,_=QFileDialog.getOpenFileName(self,'Open NodalS VTU',str(self.run or Path.home()),'VTU (*.vtu)')
        if p:self.load(Path(p))
    def latest(self):
        from .vtk_data import preview_file
        p=preview_file(self.run,self.loaded_path if self.cht else None,self.cht)
        if p:self.load(p)
        else:self.note.setText('No file selected. Use CHT setup to open a saved mesh or result.' if self.cht else 'No VTU output yet. Check vtu_every in the case.')
    def load(self,path,density_override=None):
        try:
            from .vtk_data import read_grid,scalar_names
            path=Path(path).expanduser().resolve()
            density=self.density
            # Use the file's own run metadata when opening a historical VTU.
            case=path.parent.parent/'case.json'
            if self.cht:density=None
            elif density_override is not None:density=float(density_override)
            elif case.is_file():density=float(core.read_json(case).get('density',1.))
            elif not self.run or path.parent.parent.resolve()!=Path(self.run).resolve():
                density,ok=self.ask_density()
                if not ok:return
            self.engine.setCurrentIndex(0);self.grid=read_grid(path,density);self.loaded_path=path;self.loaded_density=density;self._surface_cache.clear();self.initialize();self.region.blockSignals(True);self.region.setCurrentIndex(0);self.region.blockSignals(False)
            if self.cht:
                self.cut.blockSignals(True);self.cut.setChecked(False);self.cut.blockSignals(False);self._camera_pending=True
            old=self.field.currentText();self.field.blockSignals(True);self.field.clear();self.field.addItems(scalar_names(self.grid)+(['material_id'] if self.grid.GetCellData().GetArray('material_id') is not None else []))
            if old in [self.field.itemText(i) for i in range(self.field.count())]:self.field.setCurrentText(old)
            self.field.blockSignals(False)
            if self.cht:self.schedule_refresh()
            else:self.render();self.reset()
            self.note.setText(f'{path.name} | {self.grid.GetNumberOfPoints():,} nodes | {self.grid.GetNumberOfCells():,} cells | '+('T [K]; solid flow values are placeholders' if self.cht and self.grid.GetPointData().GetArray('T') is not None else 'P1 vertex fields'))
        except Exception as e:QMessageBox.critical(self,'VTU error',str(e))
    def paraview(self):
        from .vtk_data import preview_file
        path=preview_file(self.run,self.loaded_path,self.cht)
        if not path:
            self.note.setText('Load a VTU first.');return
        settings=QSettings('MathBridge','LiteSolve-NodalS');exe=settings.value('paraview',shutil.which('paraview') or '')
        from PySide6.QtWidgets import QInputDialog
        exe,ok=QInputDialog.getText(self,'External ParaView','ParaView executable (full path or paraview):',text=str(exe))
        if not ok:return
        exe=shutil.which(exe) or exe
        if not Path(exe).is_file():
            exe,_=QFileDialog.getOpenFileName(self,'Select ParaView executable',str(Path.home()))
        if not exe:return
        settings.setValue('paraview',exe)
        ok,_=QProcess.startDetached(exe,['--data='+str(Path(path).resolve())])
        if not ok:QMessageBox.critical(self,'ParaView','Could not start '+exe)
        else:self.note.setText('Opened raw VTU in ParaView. p_kinematic/p is kinematic; use each fluid density for Pa.')
    def ask_density(self):
        from PySide6.QtWidgets import QInputDialog
        return QInputDialog.getDouble(self,'Density','Density [kg/m³] for kinematic pressure conversion',self.density,.000001,1e7,6)
    def render(self,*_):
        if self.grid is None or self.view is None or self.engine.currentIndex()!=0:return
        if self.cht and not self.isVisible():return
        field=self.field.currentText();source=self.grid
        region=self.region.currentIndex()
        if self.cht and not self.cut.isChecked() and region in self._surface_cache:
            source=self._surface_cache[region]
        elif self.cht and region>0:
            from .vtk_data import select_region
            source=select_region(source,region-1)
        if self.cht and not self.cut.isChecked() and region not in self._surface_cache:
            from .vtk_data import surface_grid
            source=surface_grid(source);self._surface_cache[region]=source
        if self.cut.isChecked():
            from vtkmodules.vtkCommonDataModel import vtkPlane
            from vtkmodules.vtkFiltersCore import vtkCutter
            bounds=self.grid.GetBounds();axis=self.axis.currentIndex();origin=[(bounds[2*j]+bounds[2*j+1])/2 for j in range(3)];origin[axis]=bounds[2*axis]+self.fraction.value()*(bounds[2*axis+1]-bounds[2*axis]);normal=[0.,0.,0.];normal[axis]=1.
            plane=vtkPlane();plane.SetOrigin(origin);plane.SetNormal(normal);self.cutter=vtkCutter();self.cutter.SetCutFunction(plane);self.cutter.SetInputData(source);self.cutter.Update();source=self.cutter.GetOutput()
        self.mapper.SetInputData(source);self.actor.GetProperty().SetEdgeVisibility(self.edges.isChecked());self.mapper.SetScalarModeToUsePointFieldData()
        if field:
            if field=='material_id':self.mapper.SetScalarModeToUseCellFieldData();a=self.grid.GetCellData().GetArray(field)
            else:a=self.grid.GetPointData().GetArray(field)
            self.mapper.SelectColorArray(field);self.mapper.ScalarVisibilityOn();lo,hi=a.GetRange();self.mapper.SetScalarRange(lo,hi if hi>lo else lo+max(abs(lo)*1e-9,1e-12));self.legend.SetTitle(field);self.legend.VisibilityOn()
        else:self.mapper.ScalarVisibilityOff();self.legend.VisibilityOff()
        if self.cht:
            if self._camera_pending and source.GetNumberOfCells():
                camera=self.renderer.GetActiveCamera();camera.SetPosition(1,1,1);camera.SetFocalPoint(0,0,0);camera.SetViewUp(0,0,1)
                self.renderer.ResetCamera();self._camera_pending=False
            self.renderer.ResetCameraClippingRange()
            self.note.setText(f'{self.loaded_path.name} | displayed {source.GetNumberOfCells():,} cells | source {self.grid.GetNumberOfCells():,} cells' + (' | temperature in K' if self.grid.GetPointData().GetArray('T') is not None else ''))
        self.view.GetRenderWindow().Render()
        if self.cht:self.view.update()
    def save_png(self):
        if self.view is None:return
        p,_=QFileDialog.getSaveFileName(self,'Save visualization',str(Path.home()/'nodals_view.png'),'PNG (*.png)')
        if not p:return
        from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter
        from vtkmodules.vtkIOImage import vtkPNGWriter
        f=vtkWindowToImageFilter();f.SetInput(self.view.GetRenderWindow());f.SetScale(2);f.ReadFrontBufferOff();f.Update();w=vtkPNGWriter();w.SetFileName(p);w.SetInputConnection(f.GetOutputPort());w.Write();self.note.setText('Saved '+p)
    def reset(self):
        if self.view is not None and self.engine.currentIndex()==0:
            self.renderer.ResetCamera();self.renderer.ResetCameraClippingRange()
            if self.isVisible():self.view.GetRenderWindow().Render()


class NodalSWorkspace(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent);self.settings=QSettings('MathBridge','LiteSolve-NodalS');self.run=None;self.cfg=None;self.signature=None;self.pending='';self.decoder=None;self.editor_path=None
        layout=QVBoxLayout(self)
        preferences=QHBoxLayout();layout.addLayout(preferences)
        preferences.addWidget(QLabel('Text size [pt]'));self.font_size=QComboBox();self.font_size.addItems(['11','13','15','17']);self.font_size.setCurrentText(str(self.settings.value('ui_font_pt',13)));preferences.addWidget(self.font_size)
        self.show_paths=QCheckBox('Show solver paths');self.show_paths.setChecked(True);preferences.addWidget(self.show_paths);preferences.addStretch(1)
        self.path_panel=QWidget();form=QFormLayout(self.path_panel);form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows);layout.addWidget(self.path_panel);self.show_paths.toggled.connect(self.path_panel.setVisible)
        self.root=self.path_row(form,'NodalS solver folder','root',True,str(Path.home()/'NodalS_LITE_GENERALIZED_CPU/turbulence/nodals_lite'))
        self.python=self.path_row(form,'Solver Python executable','python',False,sys.executable)
        self.case=self.path_row(form,'Editable .case','case',False,'')
        bar=QGridLayout();layout.addLayout(bar)
        self.start_btn=QPushButton('Run case');self.start_btn.clicked.connect(self.start);bar.addWidget(self.start_btn,0,0)
        self.edit_btn=QPushButton('Load case text');self.edit_btn.clicked.connect(self.load_case);bar.addWidget(self.edit_btn,0,1)
        self.save_btn=QPushButton('Save case text');self.save_btn.clicked.connect(self.save_case);bar.addWidget(self.save_btn,1,0)
        b=QPushButton('Open existing run');b.clicked.connect(self.open_run);bar.addWidget(b,1,1);self.open_btn=b
        self.status=QLabel('Ready — choose an existing generalized CPU case.');self.status.setWordWrap(True);layout.addWidget(self.status)
        self.tabs=QTabWidget();layout.addWidget(self.tabs,1)
        self.editor=QPlainTextEdit();self.tabs.addTab(self.editor,'Case JSON')
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumBlockCount(15000);self.tabs.addTab(self.log,'Solver log')
        conv=QWidget();v=QVBoxLayout(conv);self.patch=QComboBox();self.patch.addItem('All patches');self.patch.currentIndexChanged.connect(self.redraw);v.addWidget(self.patch)
        self.fig=Figure(figsize=(10,8));self.canvas=FigureCanvasQTAgg(self.fig);v.addWidget(NavigationToolbar2QT(self.canvas,conv))
        v.addWidget(scroll_plot(self.canvas,1050,1020),1);self.tabs.addTab(conv,'Convergence')
        self.results=Results();self.tabs.addTab(self.results,'VTK results')
        from .geometry import Geometry
        self.geometry=Geometry(self);self.tabs.addTab(self.geometry,'STEP & mesh')
        from .cht_workspace import CHTWorkspace
        self.cht=CHTWorkspace(self);self.tabs.addTab(self.cht,'GPU CHT (Spherex)')
        self.proc=QProcess(self);self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels);self.proc.readyReadStandardOutput.connect(self.read_output);self.proc.finished.connect(self.finished);self.proc.errorOccurred.connect(self.process_error)
        self.timer=QTimer(self);self.timer.setInterval(1500);self.timer.timeout.connect(self.refresh);self.timer.start()
        self.font_size.currentTextChanged.connect(self.apply_font_size);self.apply_font_size(self.font_size.currentText())
    def apply_font_size(self,value):
        from .readability import apply_font
        try: size=int(value)
        except (TypeError,ValueError): size=13
        self.settings.setValue('ui_font_pt',size);apply_font(QApplication.instance(),self,size)
    def path_row(self,form,label,key,folder,default):
        box=QWidget();row=QHBoxLayout(box);row.setContentsMargins(0,0,0,0);edit=QLineEdit(str(self.settings.value(key,default)));row.addWidget(edit,1);b=QPushButton('Browse');row.addWidget(b)
        def choose():
            p=QFileDialog.getExistingDirectory(self,label,edit.text()) if folder else QFileDialog.getOpenFileName(self,label,edit.text(),'Case (*.case);;All files (*)' if key=='case' else 'All files (*)')[0]
            if p:edit.setText(p)
        b.clicked.connect(choose);edit.textChanged.connect(lambda x:self.settings.setValue(key,x));form.addRow(label,box);return edit
    def busy(self):return self.proc.state()!=QProcess.ProcessState.NotRunning or self.geometry.busy() or self.cht.busy()
    def load_case(self):
        try:
            path=Path(self.case.text()).expanduser().resolve();self.editor.setPlainText(json.dumps(core.read_json(path),indent=2));self.editor_path=path;self.tabs.setCurrentWidget(self.editor)
        except Exception as e:QMessageBox.critical(self,'Case error',str(e))
    def save_case(self):
        try:
            if self.busy():raise ValueError('Cannot save during a run.')
            p=Path(self.case.text()).expanduser().resolve()
            if p!=self.editor_path:raise ValueError('Load this case into the editor before saving.')
            cfg=json.loads(self.editor.toPlainText());tmp=p.with_name(p.name+'.litesolve.tmp');tmp.write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf-8');tmp.replace(p);self.status.setText('Saved '+str(p))
        except Exception as e:QMessageBox.critical(self,'Case error',str(e))
    def start(self):
        if self.busy():return
        try:
            if self.editor_path==Path(self.case.text()).expanduser().resolve() and self.editor.toPlainText().strip() and json.loads(self.editor.toPlainText())!=core.read_json(self.case.text()):raise ValueError('Unsaved JSON edits. Save or reload the case before running.')
            root=Path(self.root.text()).expanduser().resolve();case=Path(self.case.text()).expanduser().resolve();self.cfg=core.validate(root,case);program,args=core.command(root,self.python.text(),case)
            self.active_root=root;self.run=None;self.results.run=None;self.signature=None;self.pending='';self.decoder=codecs.getincrementaldecoder('utf-8')(errors='replace');self.log.clear();self.fig.clear();self.canvas.draw_idle();self.tabs.setCurrentWidget(self.log);self.status.setText('Starting solver…')
            self.proc.setWorkingDirectory(str(root));self.proc.setProgram(program);self.proc.setArguments(args);self.set_running(True);self.proc.start()
        except Exception as e:QMessageBox.critical(self,'Cannot start solver',str(e))
    def set_running(self,running):
        for w in (self.start_btn,self.edit_btn,self.save_btn,self.open_btn,self.case,self.root,self.python,self.editor,self.geometry,self.cht):w.setEnabled(not running)
    def read_output(self):
        if self.decoder is None:return
        self.pending+=self.decoder.decode(bytes(self.proc.readAllStandardOutput()));lines=self.pending.split('\n');self.pending=lines.pop()
        for line in lines:self.handle_line(line.rstrip('\r'))
    def handle_line(self,line):
        self.log.appendPlainText(line)
        try:
            run=core.output_run(line,self.active_root,self.cfg)
            if run:self.attach(run);self.status.setText('Running: '+run.name)
        except (ValueError,OSError) as e:self.log.appendPlainText('Output path error: '+str(e))
    def attach(self,run):
        self.run=Path(run);self.results.run=self.run;self.results.density=float(core.read_json(self.run/'case.json').get('density',1.));self.signature=None;self.refresh()
    def open_run(self):
        p=QFileDialog.getExistingDirectory(self,'Open existing NodalS results directory',str(Path.home()))
        if p:
            try:self.attach(p);self.status.setText('Viewing: '+self.run.name);self.tabs.setCurrentIndex(2)
            except Exception as e:QMessageBox.critical(self,'Run error',str(e))
    def process_error(self,error):
        if self.proc.state()==QProcess.ProcessState.NotRunning:self.set_running(False)
        self.status.setText('Process error: '+self.proc.errorString())
    def finished(self,code,exit_status):
        self.read_output()
        if self.pending:self.handle_line(self.pending);self.pending=''
        self.set_running(False);self.refresh();self.status.setText(core.outcome(self.run,code));self.tabs.setCurrentIndex(2)
    def refresh(self):
        if not self.run:return
        try:
            sig=tuple((self.run/n).stat().st_mtime_ns if (self.run/n).exists() else 0 for n in ('history.json','result.json'))
            if sig==self.signature:return
            self.signature=sig;self.rows=core.history(self.run);names=sorted({k for r in self.rows for k in r.get('wall_patches',{})});old=self.patch.currentText();self.patch.blockSignals(True);self.patch.clear();self.patch.addItems(['All patches']+names);self.patch.setCurrentText(old if old in names else 'All patches');self.patch.blockSignals(False);self.redraw()
        except OSError:pass
    def redraw(self,*_):
        if not self.run:return
        core.plot(self.fig,getattr(self,'rows',[]),self.results.density,self.patch.currentText() if self.patch.currentIndex()>0 else None);self.canvas.draw_idle()
    def closeEvent(self,event):
        # The launcher has a worker subprocess. Do not kill just its parent.
        if self.busy():QMessageBox.warning(self,'Solver running','Allow the solver to finish before closing this workspace.');event.ignore()
        else:event.accept()
