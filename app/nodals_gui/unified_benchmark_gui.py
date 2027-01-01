# SPDX-License-Identifier: GPL-3.0-or-later
"""Benchmark workspace: same geometry/physics/BC/mesh/review/solve workflow.
Independent workspaces share the Gmsh mesher and the solver workflow.
"""
import json,sys
from pathlib import Path
from PySide6.QtCore import Qt,QUrl,QSignalBlocker
from PySide6.QtGui import QDesktopServices,QPixmap
from PySide6.QtWidgets import (QSpinBox,QFormLayout,QLayout,QHeaderView,QWidget,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QLineEdit,QDialog,QPlainTextEdit,QFileDialog,QTableWidgetItem,QComboBox,QScrollArea,QTabWidget,QSizePolicy)
from .unified_gui import UnifiedWorkspace,combo,table,cell,NAMES,SOLVER
from .unified_core import positive,integer,read
from . import unified_choi as choi, pipe_500d as vm
from .symmetric_mesh import plan
from .unified_benchmark import BENCHMARKS,LAMINAR_BENCHMARKS,PIPE_ID,spec,guidance,inlet_defaults,target_height
from . import unified_sudo as sudo

class BenchmarkBase(UnifiedWorkspace):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.benchmark_id in BENCHMARKS:
            from . import rans_mesh_picker
            rans_mesh_picker.attach(self)

    def finished(self,code,*args):
        stage=self.active
        super().finished(code,*args)
        if not hasattr(self,'mesh_presets'):return
        from . import rans_mesh_picker
        if stage=='scan':
            saved=self.pending_preset
            self.pending_preset=None
            if not code and saved and self.meta:
                try:rans_mesh_picker.after_scan(self,saved)
                except Exception as exc:self.alert(str(exc))
        elif stage=='solve':
            rans_mesh_picker.refresh(self)

    def build_physics(self):
        super().build_physics()
        page=self.pages.widget(1).widget()
        form=page.findChild(QFormLayout)
        if self.benchmark_id in BENCHMARKS and self.benchmark_id != vm.ID:
            from cpu_mpi.settings import physical_cores
            self.mode.addItem('CPU MPI SIMPLE • index16','mpi_simple')
            self.backend.addItem('Multicore CPU (MPI)','mpi')
            self.mpi_cores=QSpinBox()
            self.mpi_cores.setRange(1,physical_cores())
            self.mpi_cores.setValue(min(16,self.mpi_cores.maximum()))
            self.mpi_cores.setToolTip('One MPI process per physical core. Gmsh threads are independent.')
            self._mpi_form=form
            form.insertRow(form.getWidgetPosition(self.backend)[0]+1,'CPU cores (MPI)',self.mpi_cores)
            from .mpi_settings_gui import NumericalPanel
            self.mpi_panel=NumericalPanel()
            self.mpi_panel.changed.connect(self.mpi_changed)
            form.insertRow(form.getWidgetPosition(self.mpi_cores)[0]+1,self.mpi_panel)
            self._last_gpu_mode='resident_simple'
            self.physics_changed()
        form.labelForField(self.fields['vtu']).setText('VTU interval [iterations]')
        self.fields['checkpoint_every']=self.line(form,'Benchmark checkpoint interval [iterations]',50)
        self.note(page.layout(),'The live viewer follows completed checkpoints independently of VTU output. More frequent saves increase disk activity.')

    def mpi_changed(self):
        if self.prepared_key:
            self.status.setText('MPI settings changed. Prepare the editable case again before running.')

    def physics_changed(self,*args):
        if not hasattr(self,'_mpi_form'):
            return super().physics_changed(*args)
        # Either dropdown can select MPI. Keep the mode and backend consistent
        # without a second signal firing in the middle of an update.
        with QSignalBlocker(self.mode), QSignalBlocker(self.backend):
            if self.sender() is self.backend:
                if self.backend.currentData()=='mpi':
                    self.mode.setCurrentIndex(self.mode.findData('mpi_simple'))
                elif self.mode.currentData()=='mpi_simple':
                    target='segregated' if self.backend.currentData()=='cpu' else self._last_gpu_mode
                    self.mode.setCurrentIndex(self.mode.findData(target))
            mode=self.mode.currentData()
            mpi=mode=='mpi_simple'
            if mode in ('p2p1','brp0','resident_simple','resident_coupled','perf13_simple'):
                self._last_gpu_mode=mode
            if mpi:
                self.backend.setCurrentIndex(self.backend.findData('mpi'))
            elif self.backend.currentData()=='mpi':
                self.backend.setCurrentIndex(self.backend.findData('gpu'))
        super().physics_changed(*args)
        form=self._mpi_form
        for widget in (self.mpi_cores,self.mpi_panel):
            form.setRowVisible(widget,mpi)
        form.setRowVisible(self.fast_smoother,not mpi)
        for key in ('threads','gpu','fg_tol','fg_cap','restart','pcd_tol','dt','end','picard_tol','picard_cap'):
            form.setRowVisible(self.fields[key],not mpi and (mode!='p2p1' or key in ('threads','gpu')))
        self.solver_root.parentWidget().setEnabled(not mpi)
        self.solver_root.parentWidget().setToolTip('The MPI solver is included in LiteSolve-A.' if mpi else '')
        if mpi:
            self.wall.setCurrentIndex(self.wall.findData('bf3'))
            self.wall.setEnabled(False)
            self.smoother.setCurrentIndex(self.smoother.findData('l1jacobi'))
            self.smoother.setEnabled(False)

    def get_settings(self):
        s=super().get_settings()
        if s['physics']!='rans' or s['scheme']!='steady':raise ValueError('Benchmark requires steady RANS')
        return s
    def save_edits(self):
        self.require_prepared();c=json.loads(self.edit_case.toPlainText())
        for k in ('benchmark_spec','benchmark_continuity_scale'):
            if c.get(k)!=self.prepared_cfg.get(k):raise ValueError('Benchmark metadata and reference scales are protected; prepare again')
        return super().save_edits()
    def attach_running(self):
        folder=QFileDialog.getExistingDirectory(self,'Select a run folder containing case.json',
                                               str(self.run_dir or self.output_root.text() or Path.home()))
        if folder:self.watch(Path(folder))

    def watch(self,run):
        from .live_benchmark_gui import LiveBenchmark
        if not run and self.active!='solve':
            self.attach_running()
            return
        if self.viewer is not None and self.viewer.run!=run:
            self.viewer.close()
        if self.viewer is None:
            self.viewer=LiveBenchmark(self,run)
            self.viewer.finished.connect(self.viewer_closed)
        self.viewer.showNormal()
        self.viewer.raise_()
        self.viewer.activateWindow()

    def viewer_closed(self,*_):
        self.viewer=None


class BenchmarkWorkspace(BenchmarkBase):
    is_laminar=False
    is_pipe_500d=False
    def __init__(self,parent=None,benchmark_id=PIPE_ID):
        if benchmark_id not in BENCHMARKS:
            raise ValueError('Unknown benchmark')
        self.benchmark_id=benchmark_id
        self.is_choi=benchmark_id==choi.CHOI_ID
        self.is_pipe_500d=benchmark_id==vm.ID
        self.is_bend=benchmark_id not in (PIPE_ID,vm.ID)
        self.model=choi if self.is_choi else sudo
        self.report_module='choi_report' if self.is_choi else 'sudo_report'
        self.bend_title='Choi' if self.is_choi else 'Sudo'
        self.moody_run=None
        self.bend_run=None
        self.viewer=None
        super().__init__(parent,expert=False)
        self.physics.setCurrentIndex(self.physics.findData('rans'));self.physics.setEnabled(False)
        self.scheme.setCurrentIndex(self.scheme.findData('steady'));self.scheme.setEnabled(False)
        self.mode.setCurrentIndex(self.mode.findData('resident_simple'));self.backend.setCurrentIndex(self.backend.findData('gpu'))
        # No unsupported laminar/transient/pure PCD choices in this benchmark.
        for i in reversed(range(self.mode.count())):
            if self.mode.itemData(i) not in ('p2p1','brp0','mpi_simple','perf13_simple','resident_simple','resident_coupled','segregated','simple_full','simple_lower','hybrid'):self.mode.removeItem(i)
        self.fields['nu'].setText(str(self.model.NU) if self.is_bend else '1.460735e-5');self.fields['density'].setText('1.0')
        self.fields['outer'].setText('2000');self.fields['outer_tol'].setText('0.001');self.fields['global_tol'].setText('0.01');self.fields['report'].setText('10');self.fields['vtu'].setText('100')
        self.bulk_first.clear();self.bulk_layers.setText('3');self.bulk_ratio.setText('1.2')
        self.physics_changed();self.update_guidance();self.status.setText('Scan the Choi bend to use the developed square-duct inlet.' if self.is_choi else 'Scan the Sudo geometry to set the one-seventh inlet.' if self.is_bend else 'Enter pipe diameter and Reynolds number, then scan the geometry.')
        if self.is_pipe_500d:
            self.mode.setCurrentIndex(self.mode.findData('perf13_simple'))
            for key,value in dict(vm.CONTROLS,nu=vm.NU,density=vm.RHO,gpu=0).items():
                self.fields[key].setText(str(value))
            for key in ('nu','density'):self.fields[key].setReadOnly(True)
            self.cap.setText(str(vm.CAP))
            self.target_yp.setText(str(vm.YPLUS))
            self.grid_sectors.setText(str(vm.SECTORS))
            self.grid_axial.setText(str(vm.AXIAL))
            self.grid_growth.setText(str(vm.GROWTH))
            self.update_guidance()
            self.use_estimate()
            self.status.setText('Scan the 500D pipe, then review the graded O-grid and generate the mesh.')
        # Update the advisory from current conditions without altering any mesh control.
        self.fields['nu'].textChanged.connect(self.update_guidance);self.diameter.textChanged.connect(self.update_guidance);self.target_re.textChanged.connect(self.update_guidance);self.bc_table.itemChanged.connect(self.update_guidance)
        self.pages.currentChanged.connect(self.update_guidance)
        self.target_yp.textChanged.connect(self.update_guidance)
        self.bulk_layers.textChanged.connect(self.update_guidance)
        self.bulk_ratio.textChanged.connect(self.update_guidance)

    def build_geometry(self):
        l=self.page(NAMES[0],True)
        self.note(l,(LAMINAR_BENCHMARKS if self.is_laminar else BENCHMARKS)[self.benchmark_id]['title']).setProperty('font_scale',1.2)
        f=self.form(l)
        source='choi180' if self.is_choi else 'sudo90' if self.is_bend else 'cylinder'
        methods=[('Globally symmetric • graded square',True)] if self.is_choi else [
            ('Gmsh • tetrahedra and optional wall layers',False),('Globally symmetric • graded O-grid',True)]
        if self.is_pipe_500d:methods=[('Globally symmetric • graded O-grid',True)]
        self.method=combo(methods)
        f.addRow('Mesh method',self.method)
        self.source=combo([('Gmsh',source)])
        self.benchmark=combo([('Laminar','laminar')] if self.is_laminar else [('RANS','rans')])
        self.geom_path=QLineEdit()
        self.scale=QLineEdit('1')
        self.diameter=self.line(f,'Square side D [m]' if self.is_choi else 'Pipe diameter D [m]',self.model.D if self.is_bend else .0889)
        self.diameter.setReadOnly(self.is_bend or self.is_pipe_500d)
        if self.is_pipe_500d:self.diameter.setText(str(vm.D))
        length=self.model.spec()['length_m'] if self.is_bend else 4.445
        self.length=self.line(f,'Total centreline length [m]' if self.is_bend else 'Length L = 500D [m]' if self.is_pipe_500d else 'Length L = 50D [m]',f'{length:.9g}')
        self.length.setReadOnly(True)
        self.target_re=self.line(f,'Initial Reynolds number (sets inlet on scan)',72600 if self.is_choi else 60000 if self.is_bend else 20 if self.is_laminar else 100000)
        if self.is_pipe_500d:
            self.length.setText(str(vm.L))
            self.target_re.setText(f'{vm.RE:.12g}')
            self.target_re.setReadOnly(True)
            f.labelForField(self.target_re).setText('Reynolds number')
            self.note(l,'Smooth pipe • 50 m/s plug inlet • 0 Pa outlet traction • air at 1.225 kg/m³ and μ = 1.7894 × 10⁻⁵ Pa·s. '
                        'Compare area-averaged static pressure across 500D and every 50D. Commercial code public data give 21,744 Pa over 500D.')
            self.note(l,'The packaged P2/P1, BR/P0 or PERF13 solver uses the selected solver Python. Other solvers require an existing NodalS installation.')
        elif self.is_choi:
            self.note(l,'Choi square U-bend   •   Side 88.9 mm, radius 3.375D, 1 m inlet and 0.4 m outlet. Uses the developed three-component square-duct velocity profile at your bulk speed. Reference data stay at nominal Re 72,600.')
        elif self.is_bend:
            self.note(l,'Sudo circular elbow   •   5D upstream, 2D centreline radius, 15D downstream. The inlet uses a radial 1/7 power law with zero rim velocity and normalized bulk flux. Reference speed 8.7 m/s at Re 60,000. Changing the flow conditions keeps the original comparison curves.')
        elif self.is_laminar:
            self.note(l,'The inlet is parabolic with zero velocity at the rim. Scan to set the bulk speed from Re, diameter and viscosity. The comparison uses the measured inlet flux. Change the mesh to study pressure and profile errors.')
        else:
            self.note(l,'The initial Re sets the inlet speed using the current viscosity and diameter. Inlet speed and turbulence remain editable on Boundary patches. The Moody comparison uses the solved inlet flux.')
        self.solver_root=self.path(f,'Unified NodalS solver folder',self.settings.value('solver_root',str(SOLVER)),True)
        default=Path.home()/'miniconda3/bin/python';default=str(default if default.exists() else Path(sys.executable));self.solver_python=self.path(f,'Solver Python',self.settings.value('solver_python',default))
        self.mesher_python=self.path(f,'Gmsh / mesher Python',self.settings.value('mesher_python',sys.executable));self.output_root=self.path(f,'Project parent folder',self.settings.value('output_root',str(Path.home()/'Downloads/LiteSolve-A_Unified_results')),True)
        row=QHBoxLayout()
        l.addLayout(row)
        self.button(row,'Scan '+self.bend_title+' bend' if self.is_bend else 'Scan benchmark pipe',lambda:self.guard(self.scan))
        self.button(row,'Stop active job',self.stop)
        if self.is_laminar:
            self.button(l,'Follow a running pipe or compare a saved run…',self.attach_running)
        else:
            self.button(row,'Compare saved run…',lambda:self.guard(self.saved_bend if self.is_bend else self.saved_moody))
            self.button(l,'Follow a running benchmark…',self.attach_running)
        self.geometry_info=self.note(l,'No geometry loaded.')
        self.diameter.textChanged.connect(self.update_length)
        self.method.currentIndexChanged.connect(self.change_method)
        self.mesher_python.parentWidget().setEnabled(not self.method.currentData())
        if self.is_pipe_500d:
            f.setRowVisible(self.mesher_python.parentWidget(),False)
            f.labelForField(self.solver_root.parentWidget()).setText('NodalS folder for other solvers')
        l.addStretch(1)
    def update_length(self,*_):
        if self.is_bend or self.is_pipe_500d:return
        try:self.length.setText(format(50*positive(self.diameter.text(),'D'),'.15g'))
        except ValueError:self.length.clear()
    def source_req(self):
        self.update_length()
        if self.is_pipe_500d:
            return dict(source='cylinder',structured=True,diameter=vm.D,length=vm.L,
                        solver_root=str(Path(self.solver_root.text()).expanduser().resolve()),
                        cap=integer(self.cap.text(),'Maximum tetrahedra',1,10000000))
        r=super().source_req()
        r['structured']=self.method.currentData()
        r['length']=self.model.spec()['length_m'] if self.is_bend else 50*r['diameter']
        return r
    def scan(self):
        D=positive(self.diameter.text(),'D');inlet_defaults(D,self.fields['nu'].text(),self.target_re.text())
        self.bulk_h.setText(format(D/6,'.10g'));self.bulk_local.setText('0');self.bulk_first.clear()
        self.box_lo.setText(f'{-D/4:g},{-D/4:g},{20*D:g}');self.box_hi.setText(f'{D/4:g},{D/4:g},{30*D:g}');self.box_h.setText(str(D/10));self.box_enabled.setChecked(False)
        if self.is_bend:
            self.box_lo.setText('0,-0.052,-0.052')
            self.box_hi.setText('0.26,0.208,0.052')
        super().scan()
    def scan_complete(self):
        super().scan_complete()
        self.apply_initial_re()
        if self.method.currentData():
            if not self.grid_first.text().strip() or self.grid_first.text()==getattr(self,'last_applied_estimate',None):self.use_estimate()
            self.mesh_info.setText('Set the first height and grading, then generate the full mirrored mesh.')
    def apply_initial_re(self):
        self.require_geometry();v=inlet_defaults(self.scan_req['diameter'],self.fields['nu'].text(),self.target_re.text());found=0
        if self.is_pipe_500d:v['speed_m_s']=vm.SPEED
        for i in range(self.bc_table.rowCount()):
            if self.bc_table.cellWidget(i,1).currentData()=='inlet':
                found+=1
                for j,k in ((2,'speed_m_s'),(3,'k'),(4,'omega')):self.bc_table.item(i,j).setText(format(v[k],'.12g'))
        if found!=1:raise ValueError('Benchmark needs one inlet group')
        self.bc_cache.update(self.current_conditions())
        self.update_guidance()
        profile='Developed square inlet' if self.is_choi else 'One-seventh inlet' if self.is_bend else 'Uniform inlet'
        self.status.setText(f"{profile}   •   Bulk speed {v['speed_m_s']:.6g} m/s   •   5% turbulence intensity, length scale 0.07D")
    def sync_groups(self,*args):
        super().sync_groups(*args)
        if self.is_pipe_500d:
            for i in range(self.bc_table.rowCount()):
                for j in (2,5):
                    item=self.bc_table.item(i,j)
                    if item:item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)

    def build_patches(self):
        super().build_patches()
        l=self.pages.widget(2).layout()
        if self.is_bend:
            self.bc_table.horizontalHeaderItem(2).setText('Bulk speed [m/s]')
            self.note(l,'Developed square-duct velocity at the chosen bulk speed. Edit the uniform inlet k and ω as usual.' if self.is_choi else 'One-seventh inlet normalized to the specified bulk speed. Edit k and ω as usual. Use zero outlet traction.')
        if self.is_pipe_500d:
            self.note(l,'Uniform plug including the rim. The velocity and outlet traction are fixed. Edit k and ω here or restore the 5% intensity and 0.07D length scale.')
        self.button(l,'Restore 500D pipe inlet' if self.is_pipe_500d else 'Apply initial Re to inlet (updates speed, k and omega)',lambda:self.guard(self.apply_initial_re))
    def build_mesh(self):
        super().build_mesh();l=self.pages.widget(3).widget().layout()
        # The old remesh shortcut is not appropriate for a fixed 50D benchmark.
        for b in l.parentWidget().findChildren(QPushButton):
            if b.text().startswith('Remesh verified pipe'):b.hide()
        row=QHBoxLayout()
        row.addWidget(QLabel('Target centroid y⁺'))
        self.target_yp=QLineEdit('30' if self.is_bend else '100')
        self.target_yp.setMaximumWidth(115)
        row.addWidget(self.target_yp)
        self.thickness=QLineEdit()
        self.thickness.setReadOnly(True)
        self.thickness.setToolTip('Estimate only. Confirm the editable first normal thickness below.')
        row.addWidget(QLabel('Estimated first normal thickness [m]'))
        row.addWidget(self.thickness,1)
        l.insertLayout(1,row)
        self.layer_input_label=QLabel();self.layer_input_label.setWordWrap(True);self.layer_input_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse);self.layer_input_label.setStyleSheet('font-weight: bold;');l.insertWidget(2,self.layer_input_label)
        self.yplus_label=QLabel();self.yplus_label.setWordWrap(True);self.yplus_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse);l.insertWidget(3,self.yplus_label);b=QPushButton('Refresh first-layer height recommendation');b.clicked.connect(self.update_guidance);l.insertWidget(4,b)
        self.build_grid_options(l)

    def build_grid_options(self,l):
        self.grid_options=QWidget()
        pane=QVBoxLayout(self.grid_options)
        pane.setContentsMargins(0,0,0,0)
        if self.is_pipe_500d:pane.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        form=self.form(pane)
        self.grid_first=self.line(form,'First normal thickness [m]','')
        self.grid_growth=self.line(form,'Wall growth ratio',1.2)
        self.grid_sectors=None
        if not self.is_choi:self.grid_sectors=self.line(form,'Circumferential divisions (multiple of 8)',32)
        self.grid_axial=self.line(form,'Axial intervals per D',8 if self.is_bend else 6)
        actions=QHBoxLayout()
        pane.addLayout(actions)
        if not self.is_laminar:self.button(actions,'Use estimated first height',self.use_estimate)
        self.button(actions,'Preview inlet grid',lambda:self.guard(self.preview_grid))
        self.grid_plan=self.note(pane,'')
        l.insertWidget(2 if self.is_laminar else 5,self.grid_options)
        for item in [self.grid_first,self.grid_growth,self.grid_sectors,self.grid_axial,self.cap]:
            if item is not None:
                item.textChanged.connect(self.update_plan)
                if self.is_pipe_500d:item.setMinimumHeight(40)
        self.update_mesh_controls()

    def change_method(self,*_):
        self.mesher_python.parentWidget().setEnabled(not self.method.currentData())
        self.update_mesh_controls()
        self.update_guidance()
        if self.meta and self.scan_req.get('structured')!=self.method.currentData():
            self.status.setText('Mesh method changed. Scan the geometry again.')

    def update_mesh_controls(self):
        super().update_mesh_controls()
        if not hasattr(self,'grid_options'):return
        structured=self.method.currentData()
        self.grid_options.setVisible(structured)
        self.cad_options.setVisible(not structured)
        if structured:
            info=('Graded square with a uniform central region.' if self.is_choi else
                  'O-grid with concentric wall rings and a square core.')
            self.mesh_mode_note.setText(info+' The full mesh is mirrored across the bend plane.' if self.is_bend
                                        else info+' The full mesh is mirrored across both transverse axes.')
            self.update_plan()

    def use_estimate(self):
        if self.thickness.text():
            self.grid_first.setText(self.thickness.text())
            self.last_applied_estimate=self.thickness.text()
        else:self.mesh_info.setText('Enter a valid target y⁺ to calculate the first height.')

    def preview_grid(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT
        from .symmetric_mesh import cross_section
        req=self.structured_request()
        p=plan(req)
        xy,tri,edges=cross_section(req['diameter'],p)
        dialog=QDialog(self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowTitle('Inlet mesh preview')
        dialog.resize(830,820)
        box=QVBoxLayout(dialog)
        title=QLabel(f"{p['method']}   •   {len(tri):,} inlet triangles   •   First height {p['first_m']*1000:.5g} mm")
        title.setWordWrap(True)
        box.addWidget(title)
        canvas=FigureCanvasQTAgg(Figure(figsize=(7,7),layout='constrained'))
        box.addWidget(NavigationToolbar2QT(canvas,dialog))
        box.addWidget(canvas,1)
        ax=canvas.figure.subplots()
        a,b=(1000*xy).T
        if self.benchmark_id==sudo.SUDO_ID:a=-a
        ax.triplot(a,b,tri,color='#1a536f',lw=.75)
        ax.plot(a[edges].T,b[edges].T,color='#008371',lw=2)
        first,second=('y','z') if self.is_bend else ('x','y')
        ax.set(aspect='equal',xlabel=first+' (mm)',ylabel=second+' (mm)')
        ax.spines[['top','right']].set_visible(False)
        canvas.draw()
        dialog.show()
        return dialog

    def structured_request(self):
        req=dict(source=self.source.currentData(),diameter=positive(self.diameter.text(),'Diameter'),
                 first=positive(self.grid_first.text(),'First normal thickness'),
                 growth=positive(self.grid_growth.text(),'Growth ratio'),
                 axial=integer(self.grid_axial.text(),'Axial intervals',2,200),
                 cap=integer(self.cap.text(),'Maximum tetrahedra',1,10000000))
        if self.grid_sectors is not None:
            req['sectors']=integer(self.grid_sectors.text(),'Circumferential divisions',16,512)
        if self.is_pipe_500d:
            req.update(structured=True,length=vm.L)
            vm.check_request(req)
        return req

    def update_plan(self,*_):
        if not self.method.currentData():return
        try:
            req=self.structured_request()
            p=plan(req)
            n=p['expected_tets']
            desc=(f"{2*p['quarter_n']} × {2*p['quarter_n']} square cells" if self.is_choi else
                  f"{p['radial_rings']} wall ring{'s' if p['radial_rings']!=1 else ''} and {p['transition_rows']} transition row{'s' if p['transition_rows']!=1 else ''}")
            limit='  Above the current cap.' if n>req['cap'] else ''
            if self.is_pipe_500d and p['radial_rings']==1:
                limit+=' Only one wall ring fits. Reduce the first height to apply geometric growth across multiple rings.'
            if not self.is_laminar and self.thickness.text():
                yp=float(self.target_yp.text())*req['first']/float(self.thickness.text())
                limit+=f'  Estimated y⁺ at your height ≈ {yp:.1f}.'
            self.grid_plan.setText(f"{n:,} tetrahedra   •   {desc}   •   {sum(p['intervals'])} axial intervals.{limit}")
        except (ValueError,OverflowError) as e:
            self.grid_plan.setText('Check mesh inputs. '+str(e))

    def mesh_request(self):
        if not self.method.currentData():return super().mesh_request()
        self.require_geometry()
        self.get_boundaries()
        req=dict(self.scan_req,**self.structured_request())
        n=plan(req)['expected_tets']
        if n>req['cap']:raise ValueError(f'Expected {n:,} tets. Raise the cap or reduce the resolution.')
        return req

    def mesh_complete(self):
        if not self.scan_req.get('structured'):return super().mesh_complete()
        audit=read(self.project/'mesh_report.json')
        p=audit['structured']
        self.mesh_key=self.pending_mesh_key
        axes=', '.join(p['reflections'])
        lines=[f"{audit['nodes']:,} nodes   •   {audit['tets']:,} tets   •   minimum quality {audit['min_quality']:.4g}",
               f"All tetrahedra have reflected partners across {axes} = 0. Requested first height {p['first_m']:.7g} m.",
               'Measured first height in mm (min / median / max) and median centroid distance']
        for name,face in audit['faces'].items():
            if 'normal_height_min_median_max_m' in face:
                values=' / '.join(f'{v*1000:.5g}' for v in face['normal_height_min_median_max_m'])
                lines.append(f"{name}    {values}    •    centroid {1000*face['centroid_distance_m'][1]:.5g} mm")
        self.mesh_info.setText('\n'.join(lines))
        self.status.setText('Mirrored mesh verified. Prepare the editable case.')

    def remesh_pipe(self):
        raise ValueError('Scan the selected benchmark and generate its mesh again.')
    def update_guidance(self,*_):
        if not hasattr(self,'yplus_label') or self._syncing:return
        try:
            D=positive(self.diameter.text(),'D');nu=positive(self.fields['nu'].text(),'nu')
            b=[v for v in self.current_conditions().values() if v['type']=='inlet'] if hasattr(self,'bc_table') else []
            if self.meta and b:
                if len(b)!=1:raise ValueError('Use one inlet group')
                U=positive(b[0]['speed'],'Inlet speed')
            else:U=inlet_defaults(D,nu,self.target_re.text())['speed_m_s']
            g=guidance(D,nu,U)
            height,centroid=target_height(g,self.target_yp.text())
            self.thickness.setText(f'{height:.9g}')
            lo,hi=g['ideal_tet_height_m']
            primary=(f'Enter {height:.7g} m ({1000*height:.4g} mm) in First normal thickness [m]. '
                     f'Estimated centroid distance {1000*centroid:.4g} mm. '
                     f'For y⁺ 30–300 the ideal range is {lo:.5g}–{hi:.5g} m.')
            detail=(f"Smooth-pipe estimate at Re {g['Re']:,.0f} and friction speed {g['u_tau_m_s']:.5g} m/s. "
                    "Enable layers and apply the height to the desired walls. Local surface h is independent. "
                    "Check achieved y⁺ after solving.")
            if self.method.currentData():
                limit=D/4
                if height>=limit:
                    raise ValueError(f'This target needs {height:.5g} m. The mirrored mesh requires less than {limit:.5g} m. Reduce target y⁺.')
                primary=(f'Estimated first height {1000*height:.4g} mm for a centroid distance of {1000*centroid:.4g} mm. '
                         f'The mirrored grid requires a first height below {1000*limit:.5g} mm.')
                detail='Use the estimate or enter a different first height for all walls. The solver samples at the tetrahedron centroid. Verify y⁺ after solving.'
                if self.is_pipe_500d:detail='The default targets y⁺ ≈ 20 in the buffer layer using Spalding’s wall law. Check the achieved y⁺ and sensitivity to the first height.'
                if self.is_choi:detail+=' This estimate uses the square duct hydraulic diameter.'
                if self.is_bend:detail+=' Local wall shear varies around the bend.'
            elif self.is_bend:
                detail+=' Select all three walls for continuous layers. Wall shear varies around the bend.'
            if g['Re']<10000:detail+=' Near transition, this estimate is less reliable.'
            if g['warning'] and not self.method.currentData():detail+=' '+g['warning']
            try:
                n=int(self.bulk_layers.text())
                ratio=float(self.bulk_ratio.text())
                if not self.method.currentData() and 1<=n<=50 and 1<=ratio<=3 and height*sum(ratio**j for j in range(n))>=D/2:
                    detail+=' Warning — this height and the batch growth settings reach the centreline. Reduce layer count or thickness.'
            except (ValueError,OverflowError):
                pass
            self.layer_input_label.setText(primary);self.yplus_label.setText(detail)
        except (ValueError,KeyError,TypeError,OverflowError) as e:
            self.thickness.clear()
            self.layer_input_label.setText('BOUNDARY LAYER INPUT — recommendation unavailable')
            self.yplus_label.setText('Wall-height guidance: '+str(e))
        if hasattr(self,'grid_plan'):self.update_plan()
    def prepare_data(self):
        d=super().prepare_data()
        d['benchmark_spec']=vm.spec() if self.is_pipe_500d else self.model.spec() if self.is_bend else spec(self.scan_req['diameter'])
        return d

    def finish_result(self,code):
        super().finish_result(code)
        if self.is_pipe_500d and self.run_dir and (self.run_dir/'moody_sections.json').is_file():
            data=read(self.run_dir/'moody_sections.json')
            self.results.setPlainText(vm.summary(data)+'\n\n'+self.results.toPlainText())

    def build_run(self):
        super().build_run()
        l=self.pages.widget(5).layout()
        row=QHBoxLayout()
        self.watch_button=self.button(row,'Live Choi / Azore' if self.is_choi else 'Live Sudo / Kim' if self.is_bend else 'Live Moody',lambda:self.watch(self.run_dir))
        if self.is_bend:
            self.button(row,'Choi / Azore profiles' if self.is_choi else 'Sudo / Kim decay and profiles',self.current_report)
            self.button(row,'Saved bend report…',lambda:self.guard(self.saved_bend))
        else:
            self.button(row,'Moody / section pressure errors',self.current_report)
            self.button(row,'Moody report for saved benchmark…',lambda:self.guard(self.saved_moody))
        row.addStretch(1)
        l.insertLayout(2,row)

    def current_report(self):
        if self.active in ('solve','faces'):
            self.watch(self.run_dir)
        elif self.is_bend:
            self.guard(lambda:self.request_bend(self.run_dir))
        else:
            self.guard(self.current_moody)

    def saved_bend(self):
        folder=QFileDialog.getExistingDirectory(self,'Select a saved '+self.bend_title+' run',str(self.run_dir or self.project or Path.home()/'Downloads'))
        if folder:self.request_bend(folder)

    def request_bend(self,folder):
        if not folder:raise ValueError('Solve the bend or choose a saved bend result first')
        run=Path(folder).resolve()
        if not (run/'checkpoint.npz').is_file() or not (run/'case.json').is_file():
            raise ValueError('Select the result folder containing checkpoint.npz and case.json')
        if read(run/'case.json').get('benchmark_spec',{}).get('id')!=self.benchmark_id:
            raise ValueError('Choose a '+self.bend_title+' bend result from the Benchmarking workflow')
        self.bend_run=run
        saved=self.project
        try:
            self.project=run
            self.launch(self.report_module,[self.solver_python.text(),'-u','-m','nodals_gui.'+self.report_module,str(run)])
        finally:
            self.project=saved

    def current_moody(self):
        if not self.run_dir:raise ValueError('Solve the benchmark or open a saved benchmark run first')
        self.request_moody(self.run_dir)
    def saved_moody(self):
        p=QFileDialog.getExistingDirectory(self,'Select saved 500D pipe result' if self.is_pipe_500d else 'Select saved 50D benchmark result',str(self.run_dir or self.project or Path.home()/'Downloads'))
        if p:self.request_moody(Path(p))
    def request_moody(self,run):
        run=Path(run).resolve()
        for k in ('case.json','checkpoint.npz'):
            if not (run/k).is_file():raise ValueError('Missing '+k+' in '+str(run))
        if read(run/'case.json').get('benchmark_spec',{}).get('id')!=self.benchmark_id:raise ValueError('Select a result from this Benchmarking workflow')
        self.moody_run=run
        # Reuse the managed subprocess, logging and Stop button. The job directory
        # is captured by launch, but the current geometry project stays unchanged.
        saved=self.project
        try:
            self.project=run;self.launch('moody',[self.solver_python.text(),'-u','-m','nodals_gui.unified_benchmark',str(run)])
        finally:self.project=saved
    def finished(self,code,*args):
        stage=self.active;super().finished(code,*args)
        if stage==self.report_module and code==0:
            try:
                folder=self.bend_run/read(self.bend_run/(self.report_module+'.json'))['directory']
                self.status.setText(self.bend_title+' comparison saved in '+str(folder))
                (ChoiDialog if self.is_choi else SudoDialog)(self,read(folder/'summary.json'),folder).exec()
            except Exception as e:self.alert(e)
        if stage=='moody' and code==0:
            try:
                d=read(self.moody_run/'moody_sections.json');self.status.setText('Moody section report ready: '+str(self.moody_run));MoodyDialog(self,d,self.moody_run).exec()
            except Exception as e:self.alert(e)

class MoodyDialog(QDialog):
    def __init__(self,parent,d,run,embedded=False):
        super().__init__(parent)
        if embedded:self.setWindowFlags(Qt.WindowType.Widget)
        self.setWindowTitle('Turbulent pipe • Moody benchmark')
        self.resize(1250,720)
        l=QVBoxLayout(self)
        label='CONVERGED' if d['converged'] else ('INTERIM' if d.get('final_checkpoint') is False else 'NOT CONVERGED — diagnostic only')
        text=QLabel(f"{label}   |   Iteration {d['checkpoint_step']}\nRe = {d['Re']:,.0f}  |  Measured inlet bulk speed = {d['measured_Ub_m_s']:.6g} m/s  |  Reference Darcy f = {d['reference_darcy']:.7g}\nD = {d['benchmark']['diameter_m']:.6g} m  |  Smooth-pipe reference pressure gradient = {d['reference_gradient_Pa_m']:.6g} Pa/m")
        text.setWordWrap(True);l.addWidget(text)
        is_pipe_500d=d['benchmark']['id']==vm.ID
        if is_pipe_500d:
            self.setWindowTitle('Static pressure loss over 500D')
            t=d['total']
            text.setText(f"{label}   •   Iteration {d['checkpoint_step']:,}   •   Re {d['Re']:,.1f}   •   U = {d['measured_Ub_m_s']:.5g} m/s   •   Darcy f = {d['reference_darcy']:.7f} (Moody)")
            total=QLabel(f"Full pipe  0–500D     Δp = {t['dp_Pa']:,.2f} Pa\n"
                         f"Moody   {t['reference_dp_Pa']:,.2f} Pa  ({t['error_pct']:+.3f}%)      •      "
                         f"Commercial code public data   {vm.TARGET:,.0f} Pa  ({t['published_error_pct']:+.3f}%)")
            total.setStyleSheet('color:#124952;background:#e0f2ef;font-weight:600;padding:10px')
            total.setWordWrap(True)
            total.setTextInteractionFlags(Qt.TextSelectableByMouse)
            l.addWidget(total)
        w=table(['Section [D]','p start [Pa]','p end [Pa]','Δp CFD [Pa]','Δp reference [Pa]','Darcy f CFD','Error [%]']);w.setRowCount(len(d['sections']));w.setMinimumHeight(300)
        for i,r in enumerate(d['sections']):
            for j,val in enumerate([f"{r['from_D']:g}–{r['to_D']:g}",*[f"{r[k]:.7g}" for k in ('p_start_Pa','p_end_Pa','dp_Pa','reference_dp_Pa','darcy')],f"{r['error_pct']:+.3f}"]):w.setItem(i,j,cell(val,False))
        if is_pipe_500d:
            w.horizontalHeaderItem(4).setText('Δp Moody [Pa]')
            w.horizontalHeaderItem(6).setText('Error [%]')
            w.horizontalHeaderItem(6).setToolTip('Signed difference relative to the smooth Moody pressure drop')
            w.item(0,0).setText('Total  0–500')
            w.verticalHeader().hide()
            w.verticalHeader().setDefaultSectionSize(max(27,w.fontMetrics().height()+4))
            w.horizontalHeader().setStretchLastSection(False)
            w.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            w.horizontalHeader().setMinimumSectionSize(max(140,w.fontMetrics().horizontalAdvance('−12345.67')+18))
            for i in range(w.rowCount()):
                for j in range(w.columnCount()):w.item(i,j).setTextAlignment(Qt.AlignCenter)
            w.setAlternatingRowColors(True)
            for j in range(w.columnCount()):
                font=w.item(0,j).font()
                font.setBold(True)
                w.item(0,j).setFont(font)
            if embedded:
                text.setText(f"Re {d['Re']:,.1f}   •   U = {d['measured_Ub_m_s']:.5g} m/s   •   Darcy f = {d['reference_darcy']:.7f} (Moody)")
        l.addWidget(w,5 if is_pipe_500d else 2)
        info=QPlainTextEdit();info.setReadOnly(True);yp=d.get('reported_centroid_yplus');info.setPlainText(('Reported mean centroid y+: '+(f'{yp:.4g}' if yp is not None else 'not available')+'\n')+d['pressure_note']+'\n'+d['reference_note']+'\n'+'\n'.join('WARNING: '+q for q in d['warnings']));l.addWidget(info,1)
        row=QHBoxLayout();l.addLayout(row)
        for title,path in [('Open section CSV',run/'moody_sections.csv'),('Open pressure station CSV',run/'moody_stations.csv'),('Open result folder',run)]:
            b=QPushButton(title);b.clicked.connect(lambda _,p=path:QDesktopServices.openUrl(QUrl.fromLocalFile(str(p))));row.addWidget(b)
        if not embedded:
            close=QPushButton('Close');close.clicked.connect(self.accept);row.addWidget(close)

class PlotView(QLabel):
    def __init__(self, path):
        super().__init__()
        self.original=QPixmap(str(path))
        if self.original.isNull():raise ValueError('Missing comparison plot '+str(path))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Ignored)
        self.setMinimumSize(350,200)

    def resizeEvent(self,event):
        self.setPixmap(self.original.scaled(self.size(),Qt.AspectRatioMode.KeepAspectRatio,
                                            Qt.TransformationMode.SmoothTransformation))
        super().resizeEvent(event)


class SudoDialog(QDialog):
    def __init__(self,parent,d,folder,embedded=False):
        super().__init__(parent)
        if embedded:self.setWindowFlags(Qt.WindowType.Widget)
        self.setWindowTitle('Sudo 90° bend   •   Secondary flow and velocity profiles')
        self.resize(1300,790)
        layout=QVBoxLayout(self)
        fit=d['fits']['LiteSolve']
        beta=f"{fit['beta']:.5f}" if fit else 'undefined'
        yp=d.get('reported_centroid_yplus')
        header=QLabel(f"Iteration {d['checkpoint_step']:,}   •   Re {d['Re']:,.0f}   •   "
                      f"Exit intensity {d['Is0']:.5f} ({d['exit_error_pct']:+.2f}% vs Sudo)   •   "
                      f"I₁₀ / I₀ {d['Is10_over_Is0']:.4f}   •   β {beta}"
                      + (f"   •   Mean y⁺ {yp:.2f}" if yp is not None else ''))
        header.setWordWrap(True)
        layout.addWidget(header)
        if d['warnings']:
            label=QLabel('  '.join(d['warnings']))
            label.setWordWrap(True)
            label.setStyleSheet('color: #ba571a')
            layout.addWidget(label)
        tabs=QTabWidget()
        layout.addWidget(tabs,1)
        for name,title in [('decay.png','Secondary flow'),('profiles.png','Velocity profiles')]:
            tabs.addTab(PlotView(folder/name),title)
        errors=table(['Station [D]','LiteSolve vs Sudo','Kim vs Sudo','LiteSolve vs Kim'])
        errors.setRowCount(len(d['velocity_rmse_pct_Ub']))
        for i,row in enumerate(d['velocity_rmse_pct_Ub']):
            for j,v in enumerate(row):
                errors.setItem(i,j,cell(str(v) if j==0 else f'{v:.3f}%',False))
        tabs.addTab(errors,'Profile RMSE (% bulk speed)')
        row=QHBoxLayout()
        layout.addLayout(row)
        for title,name in [('Decay PNG','decay.png'),('Profiles PNG','profiles.png'),('Sections CSV','sections.csv'),
                           ('Matched CSV','matched.csv'),('Report folder','')]:
            b=QPushButton(title)
            b.clicked.connect(lambda _,p=folder/name:QDesktopServices.openUrl(QUrl.fromLocalFile(str(p))))
            row.addWidget(b)
        if not embedded:
            close=QPushButton('Close')
            close.clicked.connect(self.accept)
            row.addWidget(close)


class ChoiDialog(QDialog):
    def __init__(self,parent,d,folder,embedded=False):
        super().__init__(parent)
        if embedded:self.setWindowFlags(Qt.WindowType.Widget)
        self.setWindowTitle('Choi U-bend   •   Choi measurements and Azore CFD')
        self.resize(1360,810)
        layout=QVBoxLayout(self)
        overall=d['scores'][-1]
        title=(f"Iteration {d['checkpoint_step']:,}   •   Re {d['Re']:,.0f}   •   "
               f"RMSE vs Choi {overall['rmse_m_s']:.3f} m/s ({overall['rmse_pct_Uref']:.2f}% of reference speed)")
        if d.get('reported_centroid_yplus') is not None:title+=f"   •   Mean y⁺ {d['reported_centroid_yplus']:.2f}"
        if d.get('dp_Pa') is not None:title+=f"   •   Δp {d['dp_Pa']:.4g} Pa"
        if d.get('total_dp_Pa') is not None:title+=f"   •   Total Δp {d['total_dp_Pa']:.4g} Pa"
        header=QLabel(title)
        header.setWordWrap(True)
        layout.addWidget(header)
        if d['warnings']:
            label=QLabel('  '.join(d['warnings']))
            label.setWordWrap(True)
            label.setStyleSheet('color: #b45416')
            layout.addWidget(label)
        tabs=QTabWidget()
        layout.addWidget(tabs,1)
        tabs.addTab(PlotView(folder/'profiles.png'),'Velocity profiles')
        errors=table(['Angle','Points','LiteSolve vs Choi','Azore vs Choi','LiteSolve vs Azore','LiteSolve bias vs Choi'])
        errors.setRowCount(len(d['scores']))
        for i,s in enumerate(d['scores']):
            label='All' if s['angle_deg']=='All' else str(s['angle_deg'])+'°'
            vals=[label,str(s['n'])]+[f"{s[k]:.4f}" for k in ('rmse_m_s','azore_vs_choi_m_s','lite_vs_azore_m_s','bias_m_s')]
            for j,v in enumerate(vals):errors.setItem(i,j,cell(v,False))
        tabs.addTab(errors,'Profile RMSE and bias (m/s)')
        row=QHBoxLayout()
        layout.addLayout(row)
        for title,name in [('Profiles PNG','profiles.png'),('Profiles CSV','profiles.csv'),('Matched CSV','matched.csv'),('RMSE CSV','rmse.csv'),('Report folder','')]:
            b=QPushButton(title)
            b.clicked.connect(lambda _,p=folder/name:QDesktopServices.openUrl(QUrl.fromLocalFile(str(p))))
            row.addWidget(b)
        if not embedded:
            close=QPushButton('Close')
            close.clicked.connect(self.accept)
            row.addWidget(close)
