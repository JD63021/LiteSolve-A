# SPDX-License-Identifier: GPL-3.0-or-later
"""Stepwise geometry editor. Only the external CAD job loads FreeCAD."""
from copy import deepcopy
from datetime import datetime
import math
from pathlib import Path
import sys

from PySide6.QtCore import Qt, QProcess, QUrl, QEvent
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QMessageBox,
    QPushButton, QScrollArea, QSpinBox, QSplitter, QTableWidget, QTabWidget, QVBoxLayout, QWidget)
from . import cad_design as design
from .cad_engine import discover
from .geometry import FaceView
from .unified_core import read, write
from .unified_gui import ROOT, combo, cell


def button(row,text,action):
    b=QPushButton(text)
    b.clicked.connect(lambda _checked=False:action())
    row.addWidget(b)
    return b


def line(layout):
    bar=QHBoxLayout()
    layout.addLayout(bar)
    return bar


def note(layout,text):
    label=QLabel(text)
    label.setWordWrap(True)
    layout.addWidget(label)
    return label


class Dimension(QDoubleSpinBox):
    def textFromValue(self,value):
        return self.locale().toString(value,'f',self.decimals()).rstrip('0').rstrip(self.locale().decimalPoint())


def number(value=0):
    box=Dimension()
    box.setDecimals(5)
    box.setRange(-1.e8,1.e8)
    box.setMinimumWidth(75)
    box.setValue(value)
    box.setKeyboardTracking(False)
    return box


class DesignView(FaceView):
    colors={'wall':(.50,.66,.79),'inlet':(.12,.83,.66),'outlet':(.99,.49,.19)}
    roles={}
    press=None

    def initialize(self):
        if self.view:
            return
        super().initialize()
        from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
        self.view.GetRenderWindow().GetInteractor().SetInteractorStyle(vtkInteractorStyleTrackballCamera())
        self.view.installEventFilter(self)

    def pick(self,caller,event):
        # VTK reports a press even when the user just wants to orbit.
        self.press=caller.GetEventPosition()

    def eventFilter(self,obj,event):
        if (obj is self.view and event.type()==QEvent.Type.MouseButtonRelease
                and event.button()==Qt.MouseButton.LeftButton and self.press is not None):
            interactor=self.view.GetRenderWindow().GetInteractor()
            if math.dist(self.press,interactor.GetEventPosition())<5:
                super().pick(interactor,'LeftButtonReleaseEvent')
            self.press=None
        return super().eventFilter(obj,event)

    def highlight(self,tags):
        for tag,actor in self.actors.items():
            prop=actor.GetProperty()
            prop.EdgeVisibilityOff()
            prop.SetColor(*((1.,.89,.13) if tag in tags else self.colors[self.roles.get(tag,'wall')]))
            prop.SetSpecular(.18)
            prop.SetSpecularPower(18)
        if self.view:
            self.view.GetRenderWindow().Render()

    def fit(self,side=False):
        if self.view:
            cam=self.renderer.GetActiveCamera()
            cam.SetFocalPoint(0,0,0)
            cam.SetPosition(*((0,-1,0) if side else (.65,-1,.52)))
            cam.SetViewUp(0,0,1)
            cam.ParallelProjectionOn()
            self.renderer.ResetCamera()
            cam.Zoom(1.35 if self.view.width()>self.view.height()*1.5 else 1.)
            self.renderer.ResetCameraClippingRange()
            self.view.GetRenderWindow().Render()


class DesignEditor(QDialog):
    def __init__(self,workspace,recipe=None):
        super().__init__(workspace)
        self.setWindowTitle('LiteSolve-A   •   Create fluid geometry')
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint,True)
        screen=workspace.screen().availableGeometry()
        self.resize(min(1320,int(screen.width()*.94)),min(850,int(screen.height()*.9)))
        self.workspace=workspace
        self.recipe=deepcopy(recipe or design.manifold())
        self.job=None
        self.meta=None
        self.folder=None
        self.loading=False
        self.dirty=False
        self.proc=QProcess(self)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.proc.finished.connect(self.build_finished)
        self.proc.errorOccurred.connect(self.failed)
        outer=QVBoxLayout(self)
        self.tools=QWidget()
        toolbar=QHBoxLayout(self.tools)
        toolbar.setContentsMargins(0,0,0,0)
        outer.addWidget(self.tools)
        button(toolbar,'New',lambda:self.replace(dict(version=1,units='mm',features=[design.feature()],overrides=[])))
        button(toolbar,'Manifold example',lambda:self.replace(design.manifold()))
        button(toolbar,'Open…',self.open_design)
        button(toolbar,'Save as…',self.save_design)
        toolbar.addStretch()
        button(toolbar,'FreeCAD…',self.choose_engine)
        split=QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split,1)
        self.tabs=QTabWidget()
        split.addWidget(self.tabs)
        self.feature_panel()
        self.face_panel()
        right=QWidget()
        center=QVBoxLayout(right)
        center.setContentsMargins(5,0,0,0)
        self.info=note(center,'Build the design to inspect the fluid volume. All feature dimensions are in millimetres.')
        self.view=DesignView(self.pick)
        self.view.layout_.itemAt(0).widget().setText('Click a face to select it. Drag to rotate. Scroll to zoom.')
        center.addWidget(self.view,1)
        nav=line(center)
        button(nav,'Fit 3D',self.view.fit)
        button(nav,'Front',lambda:self.view.fit(True))
        self.folder_btn=button(nav,'Open folder',self.open_folder)
        self.folder_btn.setEnabled(False)
        note(center,'Green inlets   •   Orange outlets   •   Blue walls   •   Yellow selection')
        split.addWidget(right)
        split.setChildrenCollapsible(False)
        split.setSizes([475,800])
        self.status=note(outer,'')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        bar=line(outer)
        self.build_btn=button(bar,'Build / update',self.build)
        self.stop_btn=button(bar,'Stop build',self.stop)
        self.stop_btn.setEnabled(False)
        bar.addStretch()
        button(bar,'Cancel',self.reject)
        self.use_btn=button(bar,'Use in Stepwise',self.use)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        self.list_features(0)
        self.invalidate()
        if not self.engine():
            self.status.setText('Run Install-FreeCAD.cmd or click FreeCAD… to locate FreeCADCmd.exe.')

    def feature_panel(self):
        panel=QWidget()
        area=QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(panel)
        self.tabs.addTab(area,'Features')
        layout=QVBoxLayout(panel)
        self.features=QListWidget()
        self.features.setMinimumHeight(100)
        self.features.setMaximumHeight(123)
        layout.addWidget(self.features)
        self.features.currentRowChanged.connect(self.display)
        bar=line(layout)
        button(bar,'Add',lambda:self.insert(False))
        button(bar,'Copy',lambda:self.insert(True))
        button(bar,'Remove',self.remove)
        button(bar,'↑',lambda:self.move_feature(-1)).setFixedWidth(38)
        button(bar,'↓',lambda:self.move_feature(1)).setFixedWidth(38)
        form=self.form=QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        layout.addLayout(form)
        self.name=QLineEdit()
        form.addRow('Feature name',self.name)
        self.kind=combo(list(design.KINDS))
        form.addRow('Shape',self.kind)
        self.operation=combo(['Add','Cut'])
        form.addRow('Operation',self.operation)
        self.vec={}
        for key,label in [('base','Origin [mm]'),('direction','Axis vector'),('pitch','Pitch [mm]')]:
            row=QWidget()
            ll=QHBoxLayout(row)
            ll.setContentsMargins(0,0,0,0)
            self.vec[key]=[]
            for axis in 'XYZ':
                w=number()
                w.setPrefix(axis+' ')
                w.setMinimumWidth(70)
                w.valueChanged.connect(self.changed)
                self.vec[key].append(w)
                ll.addWidget(w)
            if key=='pitch':
                self.copies=QSpinBox()
                self.copies.setRange(1,100)
                form.addRow('Copies incl. first',self.copies)
            form.addRow(label,row)
            if key=='direction':
                self.sizes={}
                for k,title in [('length','Length'),('diameter','Diameter'),('end_diameter','End diameter'),
                                ('width','Width'),('height','Height')]:
                    self.sizes[k]=w=number()
                    w.valueChanged.connect(self.changed)
                    form.addRow(title+' [mm]',w)
        self.cap=combo([('Wall','wall'),('Inlet','inlet'),('Outlet','outlet')])
        form.addRow('Far end',self.cap)
        self.name.textChanged.connect(self.changed)
        self.copies.valueChanged.connect(self.changed)
        for w in (self.kind,self.operation,self.cap):
            w.currentIndexChanged.connect(self.changed)
        note(layout,'Origin is the centre of the starting cap. The axis sets direction. '
                    'A box starts at its minimum corner and extends along X, Y and Z. '
                    'Its far end is the +X face. Pitch is the displacement between copies.')
        layout.addStretch()

    def face_panel(self):
        panel=QWidget()
        self.tabs.addTab(panel,'Faces')
        layout=QVBoxLayout(panel)
        note(layout,'Pick in the view or select table rows. Use Ctrl or Shift for multiple faces.')
        self.faces=QTableWidget(0,4)
        self.faces.setHorizontalHeaderLabels(['ID','Group','Type','Area [mm²]'])
        self.faces.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.faces.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.faces.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.faces.itemSelectionChanged.connect(self.highlight)
        layout.addWidget(self.faces,1)
        self.face_info=note(layout,'')
        self.edit_btn=button(layout,'Edit source feature',self.edit_source)
        self.edit_btn.setEnabled(False)
        form=QFormLayout()
        self.group=QLineEdit('walls')
        self.role=combo(list(design.ROLES))
        form.addRow('Group name',self.group)
        form.addRow('Type',self.role)
        layout.addLayout(form)
        button(layout,'Assign selected faces',self.assign)
        button(layout,'Clear manual assignments',self.reset_faces)

    def title(self,f):
        pattern=' × '+str(f['count']) if f['count']>1 else ''
        return f"{f['operation']}  {f['kind']}{pattern}    {f['name']}"

    def list_features(self,row):
        self.features.clear()
        for f in self.recipe['features']:
            self.features.addItem(self.title(f))
        self.features.setCurrentRow(row)

    def display(self,i):
        if i<0:
            return
        self.loading=True
        try:
            f=self.recipe['features'][i]
            self.name.setText(f['name'])
            for key,w in [('kind',self.kind),('operation',self.operation),('cap',self.cap)]:
                w.setCurrentIndex(w.findData(f[key]))
            self.copies.setValue(f['count'])
            for k,w in self.sizes.items():
                w.setValue(f[k])
            for k,boxes in self.vec.items():
                for box,value in zip(boxes,f[k]):
                    box.setValue(value)
            self.availability()
        finally:
            self.loading=False

    def availability(self):
        kind=self.kind.currentData()
        for k,w in self.sizes.items():
            self.form.setRowVisible(w,k in design.KINDS[kind])
        for box in self.vec['direction']:
            box.setEnabled(kind!='Box')
        for box in self.vec['pitch']:
            box.setEnabled(self.copies.value()>1)
        self.cap.setEnabled(self.operation.currentData()=='Add')

    def changed(self,*_):
        if self.loading:
            return
        i=self.features.currentRow()
        if i<0:
            return
        self.availability()
        f=self.recipe['features'][i]
        f.update(name=self.name.text().strip(),kind=self.kind.currentData(),operation=self.operation.currentData(),
                 count=self.copies.value(),cap=self.cap.currentData() if self.cap.isEnabled() else 'wall')
        f.update({k:w.value() for k,w in self.sizes.items()})
        f.update({k:[box.value() for box in boxes] for k,boxes in self.vec.items()})
        self.features.item(i).setText(self.title(f))
        self.invalidate(True)

    def invalidate(self,dirty=False):
        self.meta=None
        self.dirty=self.dirty or dirty
        self.use_btn.setEnabled(False)
        self.tabs.setTabEnabled(1,False)
        self.view.setEnabled(False)
        self.info.setText('Dimensions in mm   •   Build to update the 3D preview')
        self.status.setText('Build a single connected fluid volume. Each build has its own project folder.')

    def insert(self,copy):
        fs=self.recipe['features']
        f=deepcopy(fs[self.features.currentRow()]) if copy else design.feature()
        used={o['name'].lower() for o in fs}
        f['name']=next('Part'+str(n) for n in range(1,len(fs)+2) if 'part'+str(n) not in used)
        fs.append(f)
        self.list_features(len(fs)-1)
        self.invalidate(True)

    def remove(self):
        fs=self.recipe['features']
        if len(fs)>1:
            i=self.features.currentRow()
            del fs[i]
            self.list_features(min(i,len(fs)-1))
            self.invalidate(True)
        else:
            self.status.setText('Keep a starting solid or choose New.')

    def move_feature(self,d):
        fs=self.recipe['features']
        i=self.features.currentRow()
        j=i+d
        if 0<=j<len(fs):
            fs[i],fs[j]=fs[j],fs[i]
            self.list_features(j)
            self.invalidate(True)

    def discard(self):
        return not self.dirty or QMessageBox.question(self,'Unsaved design','Discard your edits?')==QMessageBox.StandardButton.Yes

    def replace(self,data):
        if self.discard():
            self.recipe=data
            self.tabs.setCurrentIndex(0)
            self.list_features(0)
            self.dirty=False
            self.invalidate()

    def open_design(self):
        path=QFileDialog.getOpenFileName(self,'Open design','','LiteSolve design (*.json)')[0]
        if path:
            try:
                self.replace(design.validate(read(path)))
            except Exception as e:
                self.status.setText('Cannot open design. '+str(e))

    def save_design(self):
        path=QFileDialog.getSaveFileName(self,'Save design','design.json','LiteSolve design (*.json)')[0]
        if path:
            try:
                write(path,design.validate(self.recipe))
                self.dirty=False
                self.status.setText('Saved '+path)
            except Exception as e:
                self.status.setText(str(e))

    def open_folder(self):
        if self.folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder)))

    def engine(self):
        return discover(self.workspace.settings.value('freecad_cmd',''))

    def choose_engine(self):
        path=QFileDialog.getOpenFileName(self,'Locate FreeCADCmd.exe','','FreeCAD command (FreeCADCmd.exe)')[0]
        if path:
            if Path(path).name.lower()!='freecadcmd.exe':
                self.status.setText('Choose FreeCADCmd.exe in the FreeCAD bin folder.')
                return
            self.workspace.settings.setValue('freecad_cmd',path)
            self.status.setText('FreeCAD command selected. Click Build / update.')

    def build(self):
        if self.job:
            return
        try:
            exe=self.engine()
            if not exe:
                raise ValueError('Run Install-FreeCAD.cmd, or choose FreeCAD… and locate FreeCADCmd.exe.')
            recipe=design.validate(self.recipe)
            folder=Path(self.workspace.output_root.text()).expanduser().resolve()/datetime.now().strftime('project_%Y%m%d_%H%M%S_%f')
            folder.mkdir(parents=True)
            write(folder/'design.json',recipe)
            self.folder=folder
            self.folder_btn.setEnabled(True)
            self.proc.setWorkingDirectory(str(ROOT))
            self.proc.setStandardOutputFile(str(folder/'build.log'))
            self.proc.setProgram(sys.executable)
            self.proc.setArguments(['-u','-m','nodals_gui.managed_run',str(folder/'stop'),
                                    sys.executable,'-u','-m','nodals_gui.cad_engine',str(folder),str(exe)])
            self.invalidate()
            self.job=folder
            self.set_busy(True)
            self.status.setText('Building the solid in FreeCAD and scanning STEP faces in Gmsh…')
            self.proc.start()
        except Exception as e:
            self.status.setText(str(e))

    def set_busy(self,value):
        self.tabs.setEnabled(not value)
        self.tools.setEnabled(not value)
        self.build_btn.setEnabled(not value)
        self.stop_btn.setEnabled(value)

    def stop(self):
        if self.job:
            (self.job/'stop').touch()
            self.status.setText('Stopping build…')

    def failed(self,error):
        if error==QProcess.ProcessError.FailedToStart:
            self.job=None
            self.set_busy(False)
            self.status.setText(self.proc.errorString())

    def build_finished(self,code,*_):
        self.job=None
        self.set_busy(False)
        try:
            if (self.folder/'stop').exists():
                self.status.setText('Build stopped.')
                return
            if code:
                log=(self.folder/'build.log').read_text(encoding='utf-8',errors='replace').splitlines()
                raise ValueError((log[-1][-300:] if log else 'Build failed.')+' See build.log in Open folder.')
            self.meta=read(self.folder/'geometry.json')
            self.preview_ready()
        except Exception as e:
            self.status.setText(str(e))

    def preview_ready(self):
        meta=self.meta
        self.info.setText(f"One fluid solid   •   {meta['volume_m3']*1.e6:.3f} cm³   •   {len(meta['faces'])} faces")
        self.view.setEnabled(True)
        self.fill_faces()
        self.tabs.setTabEnabled(1,True)
        self.use_btn.setEnabled(True)
        self.dirty=False
        try:
            self.view.load(self.folder/'preview.npz')
            self.view.fit()
            self.status.setText('Check the port colours, or select faces to change groups.')
        except Exception as e:
            self.status.setText('Use the Faces table. 3D preview unavailable. '+str(e))
        if meta['unmatched']:
            self.status.setText('Review unmatched ports or face edits on the Faces tab. '+', '.join(meta['unmatched'][:6]))
            self.tabs.setCurrentIndex(1)

    def fill_faces(self):
        self.faces.blockSignals(True)
        self.faces.clearSelection()
        self.faces.setRowCount(len(self.meta['faces']))
        for i,f in enumerate(self.meta['faces']):
            for j,v in enumerate([f['id'],f['label'],f['suggested'],f"{f['area']*1.e6:.3f}"]):
                self.faces.setItem(i,j,cell(v,False))
        self.faces.blockSignals(False)
        self.face_info.setText('Select a face to see its centre.')
        self.edit_btn.setEnabled(False)
        by_id={f['id']:f['suggested'] for f in self.meta['faces']}
        self.view.roles={int(tag):by_id[key] for tag,key in self.meta['preview_ids'].items()}
        self.view.highlight(set())

    def pick(self,tag):
        if self.meta is None:
            return
        key=self.meta['preview_ids'][str(tag)]
        i=next(i for i,f in enumerate(self.meta['faces']) if f['id']==key)
        self.tabs.setCurrentIndex(1)
        self.faces.selectRow(i)
        self.faces.scrollToItem(self.faces.item(i,0))

    def selected(self):
        return [self.meta['faces'][r.row()] for r in self.faces.selectionModel().selectedRows()]

    def highlight(self):
        if not self.meta:
            return
        chosen=self.selected()
        ids={f['id'] for f in chosen}
        self.edit_btn.setEnabled(len(chosen)==1)
        tags={int(k) for k,v in self.meta['preview_ids'].items() if v in ids}
        self.view.highlight(tags)
        if chosen:
            f=chosen[0]
            self.group.setText(f['label'])
            self.role.setCurrentIndex(self.role.findData(f['suggested']))
            xyz=', '.join(f'{v*1000:.3f}' for v in f['center'])
            self.face_info.setText(f"{f['type']}   •   centre ({xyz}) mm" if len(chosen)==1 else f'{len(chosen)} faces selected')

    def edit_source(self):
        import numpy as np
        chosen=self.selected()
        if len(chosen)!=1:
            return
        tag=next(k for k,v in self.meta['preview_ids'].items() if v==chosen[0]['id'])
        try:
            with np.load(self.folder/'preview.npz',allow_pickle=False) as preview:
                points=preview['X'][np.unique(preview['face_'+tag])]
            row=design.source_feature(self.recipe,points)
        except (OSError,ValueError,KeyError) as e:
            self.status.setText('Cannot read the preview. '+str(e))
            return
        if row is None:
            self.status.setText('This face has no unique source. Select the feature on the Features tab.')
            return
        self.features.setCurrentRow(row)
        self.tabs.setCurrentIndex(0)
        f=self.recipe['features'][row]
        self.status.setText('Editing '+f['name']+('. Changes apply to all copies.' if f['count']>1 else '.'))

    def assign(self):
        chosen=self.selected()
        if not chosen:
            self.status.setText('Select at least one face.')
            return
        try:
            name=design.check_name(self.group.text().strip())
            manual=[a for a in self.recipe['overrides'] if not any(design.matches(f,a) for f in chosen)]
            for f in chosen:
                manual.append(design.assignment(f,name,self.role.currentData()))
            self.set_rules(manual)
        except Exception as e:
            self.status.setText(str(e))

    def set_rules(self,rules):
        copy=deepcopy(self.meta)
        copy['unmatched']=design.label_faces(copy,dict(self.recipe,overrides=rules))
        if any(not any(design.matches(f,r) and f['label']==r['group'] and f['suggested']==r['role']
                       for f in copy['faces']) for r in rules if r not in self.recipe['overrides']):
            raise ValueError('Ambiguous face. Assign this group in Boundary patches after import.')
        design.validate_groups(copy)
        self.recipe['overrides']=rules
        self.meta=copy
        self.dirty=True
        self.fill_faces()
        self.status.setText('Assignments updated. Use in Stepwise saves these groups.')

    def reset_faces(self):
        self.set_rules([])

    def use(self):
        if self.job or not self.meta:
            return
        try:
            groups=design.validate_groups(self.meta)
            if self.meta['unmatched'] or set(groups.values())!=set(design.ROLES):
                if QMessageBox.question(self,'Review boundary groups',
                        'Some assignments are missing or unmatched. Continue and check them in Boundary patches?'
                        )!=QMessageBox.StandardButton.Yes:
                    return
            write(self.folder/'design.json',design.validate(self.recipe))
            write(self.folder/'geometry.json',self.meta)
            self.accept()
        except Exception as e:
            self.status.setText(str(e))

    def reject(self):
        if self.job:
            self.stop()
            return
        if self.discard():
            super().reject()
