# SPDX-License-Identifier: GPL-3.0-or-later
"""Full-width Ahmed benchmark and checkpoint viewer."""
from pathlib import Path
import sys
from PySide6.QtCore import QItemSelectionModel,QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QLabel,QLineEdit,QWidget,QVBoxLayout,QHBoxLayout,QPushButton,
                               QAbstractItemView,QScrollArea)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from .unified_gui import NAMES,ROOT,SOLVER,combo,table,cell
from .unified_benchmark_gui import BenchmarkBase
from .unified_core import read,positive,integer
from .ahmed_mesh import BODY,DEFAULTS,KINDS
from .unified_ahmed import ARCHIVE,AHMED_ID,SPEED,NU,spec

class AhmedWorkspace(BenchmarkBase):
    benchmark_id=AHMED_ID
    allow_slip=True

    def __init__(self,parent=None):
        self.viewer=None
        super().__init__(parent,expert=False)
        for field,value in [(self.physics,'rans'),(self.scheme,'steady'),(self.mode,'resident_simple'),(self.backend,'gpu')]:
            field.setCurrentIndex(field.findData(value))
        self.physics.setEnabled(False)
        self.scheme.setEnabled(False)
        # The installed assembled driver explicitly rejects slip boundaries.
        self.backend.removeItem(self.backend.findData('cpu'))
        for i in reversed(range(self.mode.count())):
            if self.mode.itemData(i) not in ('mpi_simple','perf13_simple','resident_simple','resident_coupled'):
                self.mode.removeItem(i)
        for name,value in dict(nu=NU,density=1.225,outer=2000,outer_tol=1e-4,global_tol=.001,
                               relax=.5,report=10,vtu=100).items():
            self.fields[name].setText(str(value))
        self.physics_changed()
        self.status.setText('Scan the full tunnel or load the original refined mesh.')
        self.source.currentIndexChanged.connect(self.update_mesh_controls)

    def build_physics(self):
        super().build_physics()
        self.pages.widget(1).widget().layout().itemAt(1).widget().setText(
            'CPU MPI SIMPLE, GPU SIMPLE or GPU FGMRES with SIMPLE. BF3 enforces impermeability on both slip and physical patches. SST wall shear applies to the body and downstream ground.')

    def build_geometry(self):
        layout=self.page(NAMES[0],True)
        self.note(layout,'Ahmed body   •   25° rear slant').setProperty('font_scale',1.3)
        self.note(layout,'Full-width tunnel at 40 m/s. Body length 1.044 m, width 0.389 m, height 0.288 m. Ground clearance 50 mm. No supports or symmetry plane.')
        self.note(layout,'Compare drag and lift with Meile et al. (2011), Fig. 4a. The reference values are CD = 0.299 and CL = 0.345.')
        f=self.form(layout)
        self.source=combo([('Gmsh Delaunay • about 247,000 tets • editable','ahmed25'),
                           ('Original A8 • 613,056 tets • fixed','import')])
        f.addRow('Mesh',self.source)
        self.note(layout,'The editable mesh starts without layers. A8 refines the interior and wake of the earlier A5 mesh while preserving wall cells and the gap. Both use the archived starting velocity, interpolated for a new mesh.')
        f=self.form(layout)
        self.solver_root=self.path(f,'Unified NodalS solver folder',self.settings.value('solver_root',str(SOLVER)),True)
        py=Path.home()/'miniconda3/bin/python'
        self.solver_python=self.path(f,'Solver Python',self.settings.value('solver_python',str(py) if py.is_file() else sys.executable))
        self.mesher_python=self.path(f,'Gmsh / mesher Python',self.settings.value('mesher_python',sys.executable))
        self.output_root=self.path(f,'Project parent folder',self.settings.value('output_root',str(Path.home()/'Downloads'/'LiteSolve-A_projects')),True)
        self.geom_path=QLineEdit(str(ARCHIVE))
        self.scale=QLineEdit('1')
        row=QHBoxLayout()
        layout.addLayout(row)
        self.button(row,'Scan / load Ahmed body',lambda:self.guard(self.scan))
        self.button(row,'Stop active job',self.stop)
        self.button(layout,'Compare saved or running Ahmed case…',self.attach_running)
        self.geometry_info=self.note(layout,'No geometry loaded.')
        layout.addStretch(1)

    def source_req(self):
        if self.source.currentData()=='import':
            return dict(super().source_req(),ahmed_archive=True)
        root=Path(self.solver_root.text()).expanduser().resolve()
        if self.mode.currentData()!='mpi_simple' and not getattr(self,'bundled_rans',False) and not (root/'run_unified.py').is_file():raise ValueError('Select the installed NodalS solver directory')
        return dict(source='ahmed25',solver_root=str(root),cap=integer(self.cap.text(),'Cell cap',1,10000000))

    def scan_complete(self):
        super().scan_complete()
        if self.scan_req.get('ahmed_archive'):
            self.mesh_info.setText('Original 613,056-tet volume loaded with its iteration-zero velocity. To change the mesh, choose Gmsh on Geometry and scan again.')
        else:
            self.mesh_info.setText('Generate the regional Delaunay mesh. Wall layers start disabled.')

    def default_bc(self,typ,b=None):
        if typ=='inlet':b=dict(speed_m_s=SPEED,k=.24,omega=1/.022539565213197877)
        return super().default_bc(typ,b)

    def build_patches(self):
        super().build_patches()
        self.patch_note.setText(
            'Ahmed patches are fixed. Edit inlet speed, k and ω below. The body and downstream ground use wall functions. Tunnel sides, roof and upstream ground use slip.')
        self.face_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.group.hide()
        self.assign_button.hide()

    def sync_groups(self,*args):
        super().sync_groups(*args)
        if self._syncing:return
        for i in range(self.bc_table.rowCount()):
            self.bc_table.cellWidget(i,1).setEnabled(False)
            for j in range(2,6):
                if j==5 or self.bc_table.item(i,0).text()!='inlet':
                    self.bc_table.setItem(i,j,cell('0' if j==5 else '',False))

    def get_boundaries(self):
        a,c=super().get_boundaries()
        if any(a[f['id']]!=f['label'] for f in self.meta['faces']) or {k:v['type'] for k,v in c.items()}!=KINDS:
            raise ValueError('Rescan to restore the Ahmed patch names and types')
        return a,c

    def build_mesh(self):
        super().build_mesh()
        self.remesh_button.hide()
        self.bulk_h.setText('.28')
        self.cap.setText('1500000')
        self.bulk_layers.setText('1')
        self.bulk_first.setText('.001')
        self.bulk_ratio.setText('1.2')
        self.box_lo.setText('0,-0.3,0')
        self.box_hi.setText('1,0.3,0.45')
        self.box_h.setText('.03')
        self.layer_table.horizontalHeaderItem(2).setText('Extra refinement h [m], 0 = preset')
        form=self.mesh_form
        form.labelForField(self.bulk_h).setText('Far-field maximum h [m]')
        self.region_inputs={}
        for i,(k,label) in enumerate([('body','Body h [m]'),('gap','Underbody gap h [m]'),('wake','Wake h [m]')]):
            w=QLineEdit(str(DEFAULTS[k]))
            form.insertRow(i,label,w)
            self.region_inputs[k]=w
        self.select_layers_button.setText('Select body only')
        self.mesh_help.setText('The smallest local target wins. A zero in the face table keeps the regional sizing. For a layer trial, select the body, set the first normal thickness and apply the layer settings. The ground is separate.')
        self.update_mesh_controls()

    def select_layer_walls(self):
        t=self.layer_table
        t.clearSelection()
        flags=QItemSelectionModel.SelectionFlag.Select|QItemSelectionModel.SelectionFlag.Rows
        for row in range(t.rowCount()):
            if t.item(row,1).text() in BODY:
                t.selectionModel().select(t.model().index(row,0),flags)

    def update_mesh_controls(self,*_):
        super().update_mesh_controls()
        archive=self.source.currentData()=='import'
        self.cad_options.setVisible(not archive)
        self.mesher_python.parentWidget().setEnabled(not archive)
        if hasattr(self,'region_inputs'):
            self.generate_button.setVisible(not archive)
            for w in self.region_inputs.values():w.setEnabled(self.bulk_h.isEnabled())
            self.cap.setReadOnly(archive)
            if archive:self.cap.setText('1500000')
        self.mesh_mode_note.setText('A8 already contains 613,056 tets. Continue to Review & prepare.' if archive else
            'Default estimate ≈ 247,000 tets without layers. Regional h sets a mesh size. The mesh report gives measured centroid distances.')

    def mesh_request(self):
        req=super().mesh_request()
        req['ahmed_sizes']={k:positive(w.text(),k+' size') for k,w in self.region_inputs.items()}
        return req

    def mesh_complete(self):
        super().mesh_complete()
        y=read(self.project/'mesh_report.json')['body_centroid_distance_m']
        self.mesh_info.setText(f'Body centroid distance, 10th / 50th / 90th percentiles [mm]    {1000*y[1]:.3f} / {1000*y[2]:.3f} / {1000*y[3]:.3f}\n'+self.mesh_info.text())

    def prepare_data(self):
        d=super().prepare_data()
        d['benchmark_spec']=spec(self.source.currentData()=='import')
        return d

    def solver_command(self,cfg):
        if getattr(self,'bundled_rans',False):
            return super().solver_command(cfg)
        # A GUI-only upgrade can use the existing engine with the packaged
        # slip-aware validator. Fresh installs have the same adapter in root.
        adapter=ROOT.parent/'installers/resident/resident/run_resident.py'
        if cfg.get('resident_engine')=='perf10' and adapter.is_file():
            return [str(adapter),'--solver-root',self.scan_req['solver_root']]
        return super().solver_command(cfg)

    def build_run(self):
        super().build_run()
        self.auto_faces.setChecked(False)
        row=QHBoxLayout()
        self.button(row,'Live drag & lift',lambda:self.watch(self.run_dir))
        self.button(row,'Compare saved Ahmed run…',self.attach_running)
        row.addStretch(1)
        self.run_layout.insertLayout(2,row)


class AhmedPanel(QScrollArea):
    def __init__(self,parent,data,folder,embedded=True):
        super().__init__(parent)
        self.setWidgetResizable(True)
        page=QWidget()
        self.setWidget(page)
        box=QVBoxLayout(page)
        def label(s):
            w=QLabel(s)
            w.setWordWrap(True)
            box.addWidget(w)
        label(f"Ahmed 25°   •   {data['tets']:,} tets   •   {data['reference_speed_m_s']:.4g} m/s   •   Re = {data['Re_L']:.4g}   •   Body mean y⁺ = {data['reported_centroid_yplus']:.1f}")
        for warning in data['warnings']:label(warning)
        self.results=table(['Body force','CFD','Experiment','Error','Force [N]','Pressure','Viscous normal','Wall shear'])
        t=self.results
        t.setRowCount(2)
        for i,r in enumerate(data['comparisons']):
            vals=[('Drag CD','Lift CL')[i],f"{r['cfd']:.5f}",f"{r['experiment']:.3f}",
                  f"{r['error_pct']:+.2f}%",f"{r['force_N']:.3f}"]+[f'{r[k]:+.5f}' for k in ('pressure','normal_viscous','shear')]
            for j,v in enumerate(vals):t.setItem(i,j,cell(v,False))
        t.verticalHeader().hide()
        t.setFixedHeight(t.horizontalHeader().height()+2*t.verticalHeader().defaultSectionSize()+25)
        box.addWidget(t)
        fig=Figure(figsize=(10,3.1),layout='constrained')
        canvas=FigureCanvasQTAgg(fig)
        canvas.setMinimumHeight(270)
        box.addWidget(canvas,1)
        series={}
        for p in sorted(folder.parent.glob('it_*/summary.json')):
            try:
                d=read(p)
                if d['benchmark']==data['benchmark'] and d['checkpoint_step']<=data['checkpoint_step']:
                    series[d['checkpoint_step']]=[r['cfd'] for r in d['comparisons']]
            except (OSError,KeyError,ValueError,TypeError):continue
        series[data['checkpoint_step']]=[r['cfd'] for r in data['comparisons']]
        steps=sorted(series)
        for i,(ax,r) in enumerate(zip(fig.subplots(1,2),data['comparisons'])):
            ax.axhline(r['experiment'],color='#ae4a22',ls='--',label='Meile et al.')
            ax.plot(steps,[series[k][i] for k in steps],'-o',ms=5,color='#036c80',label='LiteSolve-A')
            ax.set(xlabel='Viewed checkpoint iteration',ylabel=r['coefficient'])
            ax.xaxis.get_major_locator().set_params(integer=True)
            ax.ticklabel_format(useOffset=False,axis='y')
            ax.grid(alpha=.2)
            ax.legend(fontsize=9)
        label('Pressure, viscous normal stress and wall shear are coefficient contributions. Only body surfaces are included. Positive drag is downstream and positive lift is upward.')
        label('Meile et al. (2011), Figure 4a. Reference conditions are 40 m/s at zero yaw.')
        open_button=QPushButton('Open report folder • summary and CSV files')
        open_button.clicked.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))))
        box.addWidget(open_button)
