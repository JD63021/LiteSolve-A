# SPDX-License-Identifier: GPL-3.0-or-later
"""DFG 3D-1Z. Live reader for the assembled NodalS laminar solver."""
import sys
from pathlib import Path
import numpy as np
from PySide6.QtCore import QTimer,QProcess,QProcessEnvironment,QSettings,QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QTabWidget,
    QPushButton,QLabel,QLineEdit,QFileDialog,QPlainTextEdit,QScrollArea,QCheckBox,QHeaderView)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT
from .unified_gui import combo,table,cell,ROOT
from .unified_core import read
from . import schaefer as dfg
from .schaefer import ID,REFERENCE,BOUNDS,SOURCE,TABLE,DEFAULT,mesh


def action(layout,text,fn):
    b=QPushButton(text)
    b.clicked.connect(lambda:fn())
    layout.addWidget(b)
    return b


def note(layout,text):
    label=QLabel(text)
    label.setWordWrap(True)
    layout.addWidget(label)
    return label


def field_table(labels):
    t=table(labels)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    t.verticalHeader().hide()
    t.setRowCount(3)
    t.setMinimumHeight(150)
    t.setMaximumHeight(208)
    return t


class CylinderWorkspace(QWidget):
    benchmark_id=ID
    def __init__(self,parent=None):
        super().__init__(parent)
        self.cfg=QSettings('MathBridge','LiteSolve-A-Unified')
        self.proc=QProcess(self)
        self.proc.setWorkingDirectory(str(ROOT))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.receive)
        self.proc.finished.connect(self.done)
        self.proc.errorOccurred.connect(self.failed)
        self.timer=QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.refresh)
        self.stage=None
        self.project=self.run_dir=self.stamp=None
        self.stopped=False
        self.fields={}
        top=QVBoxLayout(self)
        note(top,'Schäfer–Turek   •   DFG 3D-1Z   •   Re 20   •   Mesh presets   •   NodalS P1/P1').setProperty('font_scale',1.2)
        self.tabs=QTabWidget()
        top.addWidget(self.tabs,1)
        self.geometry_page()
        self.solver_page()
        self.live_page()
        self.diagnostic_page()
        self.log=QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.document().setMaximumBlockCount(3000)
        self.tabs.addTab(self.log,'Log')
        row=QHBoxLayout()
        top.addLayout(row)
        self.status=note(row,'Generate the 3D fluid mesh or open a saved 3D-1Z run.')
        row.setStretch(0,1)
        self.attach=action(row,'Follow / open run…',self.open_run)
        self.cancel=action(row,'Stop',self.stop)
        self.cancel.setEnabled(False)
        self.solve_btn.setEnabled(False)
        self.method.currentIndexChanged.connect(self.change)
        for w in self.fields.values():w.textChanged.connect(self.change)
        self.change()
        self.default_entry=None
        self.load_default()

    def load_default(self):
        from . import mesh_presets as presets
        entry,ready=presets.cylinder_default([self.output.text()])
        c=entry.data if entry else presets.FALLBACK
        self.timer.stop()
        self.project=None
        self.run_dir=None
        self.clear_result()
        self.preview.figure.clear()
        self.preview.draw_idle()
        self.default_entry=entry if ready else None
        self.method.setCurrentIndex(self.method.findData(c['method']))
        for k in mesh.KEYS:
            if k!='method':self.fields[k].setText(str(c[k]))
        self.inlet.setCurrentIndex(self.inlet.findData(False))
        if ready:
            self.project=entry.project
            self.counts.setText(f"Refined Gmsh default   •   {entry.tets:,} tets   •   224-iteration reference run   •   Cd 6.01929929")
            self.status.setText('Ready to solve on the saved mesh. Generate only to change the mesh.')
            if (self.project/'preview.npz').is_file():self.draw_mesh()
        elif entry:
            self.counts.setText(f"Refined Gmsh settings   •   Previous run {entry.tets:,} tets   •   Generate to remesh.")
            self.status.setText('The saved volume is unavailable. Gmsh may produce a different mesh.')
        else:
            self.counts.setText('224-iteration run unavailable. Showing the earlier Gmsh settings.')
            self.status.setText('Select the original results parent and click Find refined mesh to retry.')
        self.toggle()

    def page(self,title,scroll=False):
        page=QWidget()
        if scroll:
            box=QScrollArea()
            box.setWidgetResizable(True)
            box.setWidget(page)
            self.tabs.addTab(box,title)
        else:self.tabs.addTab(page,title)
        return QVBoxLayout(page)

    def field(self,form,k,label):
        self.fields[k]=QLineEdit(str(DEFAULT[k]))
        form.addRow(label,self.fields[k])

    def path(self,form,key,label,default,folder=False):
        box=QWidget()
        row=QHBoxLayout(box)
        row.setContentsMargins(0,0,0,0)
        edit=QLineEdit(str(self.cfg.value(key,str(default))))
        row.addWidget(edit)
        def browse():
            s=(QFileDialog.getExistingDirectory(self,label,edit.text()) if folder
               else QFileDialog.getOpenFileName(self,label,edit.text())[0])
            if s:edit.setText(s)
        action(row,'Browse',browse)
        form.addRow(label,box)
        return edit

    def geometry_page(self):
        v=self.page('1   3D geometry & mesh',True)
        note(v,'Channel 2.50 × 0.41 × 0.41 m   •   Cylinder diameter 0.10 m   •   Axis at x = 0.50 m, y = 0.20 m along the full z span.')
        pair=QHBoxLayout()
        v.addLayout(pair)
        f=self.left=QFormLayout()
        pair.addLayout(f,1)
        self.method=combo([('Mirrored O-grid tetrahedra','swept'),('Gmsh 3D Delaunay','gmsh')])
        f.addRow('Volume mesh',self.method)
        self.field(f,'sectors','Cylinder sectors')
        self.field(f,'span','Span intervals (even)')
        self.field(f,'cap','Tetrahedron cap')
        g=self.right=QFormLayout()
        pair.addLayout(g,1)
        self.field(g,'rings','Radial intervals')
        self.field(g,'up','Upstream intervals')
        self.field(g,'down','Downstream intervals')
        self.field(g,'h','Gmsh bulk size [m]')
        self.mesher=self.path(g,'mesher_python','Gmsh Python',sys.executable)
        self.plan=note(v,'')
        paths=QFormLayout()
        v.addLayout(paths)
        self.output=self.path(paths,'output_root','Output parent folder',dfg.PARENT,True)
        self.find_default=action(self.output.parentWidget().layout(),'Find refined mesh',self.load_default)
        row=QHBoxLayout()
        v.addLayout(row)
        self.generate=action(row,'Generate 3D mesh',self.generate_mesh)
        self.reuse=action(row,'Use saved mesh…',self.use_mesh)
        self.mesh_open=action(row,'Mesh in ParaView',lambda:self.paraview(True))
        self.mesh_open.setEnabled(False)
        action(row,'Benchmark definition',lambda:QDesktopServices.openUrl(QUrl(SOURCE)))
        action(row,'Solver settings →',lambda:self.tabs.setCurrentIndex(1))
        self.counts=note(v,'The cylinder and all four channel walls use strong no slip.')
        self.preview=FigureCanvasQTAgg(Figure(figsize=(10,3),layout='constrained'))
        self.preview.setMinimumHeight(260)
        v.addWidget(NavigationToolbar2QT(self.preview,self))
        v.addWidget(self.preview,1)

    def solver_page(self):
        v=self.page('2   Laminar solver',True)
        note(v,'Original NodalS Stage 1   •   Steady 3D laminar flow   •   ρ = 1 kg/m³   •   ν = 0.001 m²/s. The inlet varies with y and z. Zero prescribed traction at x = 2.50 m.')
        f=QFormLayout()
        v.addLayout(f)
        f.addRow('Solver',QLabel('NVIDIA GPU   •   Segregated SIMPLE   •   P1/P1 tetrahedra'))
        for key,name in [('gpu','GPU index'),('threads','OpenMP threads'),('outer','Maximum iterations'),
                         ('tol','Global residual and change tolerance'),
                         ('relax','Flow relaxation')]:
            self.field(f,key,name)
        self.inlet=combo([('Paper • exact nodal profile, peak 0.45 m/s',False),
                          ('Rescale to preserve discrete mean 0.20 m/s',True)],DEFAULT['normalize'])
        f.addRow('Bi-parabolic inlet',self.inlet)
        self.root=self.path(f,'solver_root','NodalS Stage 1 folder',dfg.SOLVER,True)
        py=Path.home()/'miniconda3/bin/python'
        self.python=self.path(f,'solver_python','Solver Python',py if py.exists() else sys.executable)
        note(v,'The paper profile is sampled at the inlet nodes. The P1 mean speed can fall slightly below 0.20 m/s. Force coefficients always use the reference mean of 0.20 m/s.')
        self.solve_btn=action(v,'Start GPU SIMPLE and show live coefficients',self.solve)
        self.solve_btn.setMinimumHeight(54)
        v.addStretch()

    def live_page(self):
        v=self.page('3   Live drag & lift')
        self.summary=note(v,'Awaiting the first iteration.')
        self.values=field_table(['Quantity','Computed','Reference','Signed error','1996 range','In range'])
        for i,(name,key) in enumerate(zip(['Drag Cd','Lift Cl','Δp [Pa]'],REFERENCE)):
            lo,hi=BOUNDS[key]
            for j,t in enumerate([name,'—',f'{REFERENCE[key]:g}','—',f'{lo:g}–{hi:g}','—']):
                self.values.setItem(i,j,cell(t,False))
        v.addWidget(self.values)
        row=QHBoxLayout()
        v.addLayout(row)
        self.tail=QCheckBox('Last 10 iterations')
        self.tail.toggled.connect(lambda:self.refresh(True))
        row.addWidget(self.tail)
        self.compare=QCheckBox('Compare forces')
        self.compare.toggled.connect(lambda:self.refresh(True))
        row.addWidget(self.compare)
        self.chart=FigureCanvasQTAgg(Figure(figsize=(9,4),layout='constrained'))
        self.chart.setMinimumHeight(235)
        row.addWidget(NavigationToolbar2QT(self.chart,self))
        row.addStretch()
        action(row,'Reference table',lambda:QDesktopServices.openUrl(QUrl(TABLE)))
        action(row,'Run folder',self.open_folder)
        action(row,'ParaView',self.paraview)
        v.addWidget(self.chart,1)
        note(v,'The shaded bands show the original 3D-1Z ranges. Signed errors use the later Braack values. Solver convergence and reference agreement are separate checks.')

    def diagnostic_page(self):
        v=self.page('4   Diagnostics')
        self.condition=note(v,'')
        self.comparison=field_table(['Cylinder force','Drag Cd','Lift Cl'])
        v.addWidget(self.comparison)
        self.split=note(v,'')
        self.res=FigureCanvasQTAgg(Figure(figsize=(9,4),layout='constrained'))
        v.addWidget(NavigationToolbar2QT(self.res,self))
        v.addWidget(self.res,1)

    def change(self,*_):
        swept=self.method.currentData()=='swept'
        for k in ['rings','up','down']:self.right.setRowVisible(self.fields[k],swept)
        self.right.setRowVisible(self.fields['h'],not swept)
        self.right.setRowVisible(self.mesher.parentWidget(),not swept)
        try:
            c=self.settings()
            if swept:
                n=mesh.count(c)
                info=f'{n:,} tetrahedra   •   Mirrored about z = 0.205 m. Use a multiple of eight sectors.'
                if n>c['cap']:info+='   Above the mesh cap.'
            else:info='Gmsh uses sectors along each cylinder rim and span intervals along its seams. Both pressure taps are mesh nodes.'
            self.plan.setText(info)
        except ValueError as e:self.plan.setText(str(e))

    def settings(self):
        return dfg.settings(dict({k:w.text() for k,w in self.fields.items()},method=self.method.currentData(),
                     normalize=self.inlet.currentData()))

    def busy(self):
        return self.stage is not None

    def use_mesh(self):
        name=QFileDialog.getExistingDirectory(self,'Select a 3D-1Z project or run folder',self.output.text())
        if not name:return
        try:self.select_mesh(name)
        except (KeyError,ValueError,OSError) as exc:self.status.setText(str(exc))

    def select_mesh(self,path):
        project,c=dfg.saved_mesh(path)
        report=read(project/'mesh_report.json')
        self.timer.stop()
        self.default_entry=None
        self.project=project
        self.run_dir=None
        self.clear_result()
        self.method.setCurrentIndex(self.method.findData(c['method']))
        for k in mesh.KEYS:
            if k!='method':self.fields[k].setText(str(c[k]))
        self.output.setText(str(project.parent))
        self.counts.setText(f"Saved mesh   •   {report['tets']:,} tetrahedra   •   {report['nodes']:,} nodes   •   {project.name}")
        self.preview.figure.clear()
        if (project/'preview.npz').is_file():self.draw_mesh()
        else:self.preview.draw_idle()
        self.toggle()
        self.status.setText('Mesh loaded. The next solve starts fresh in a new run folder.')
        self.tabs.setCurrentIndex(1)

    def generate_mesh(self):
        try:
            c=self.settings()
            if not self.output.text().strip():raise ValueError('Choose an output folder.')
            py=self.mesher.text().strip() if c['method']=='gmsh' else sys.executable
            if not py:raise ValueError('Choose the Gmsh Python interpreter.')
            self.timer.stop()
            self.default_entry=None
            self.project=dfg.create(self.output.text(),c)
            self.cfg.setValue('output_root',str(self.project.parent))
            if c['method']=='gmsh':self.cfg.setValue('mesher_python',py)
            self.run_dir=None
            self.clear_result()
            self.counts.setText('Generating the volume mesh…')
            self.preview.figure.clear()
            self.preview.draw_idle()
            self.start('mesh',self.project,py)
        except Exception as e:self.status.setText(str(e))

    def solve(self):
        try:
            if not self.python.text().strip():raise ValueError('Choose the installed solver Python.')
            c=self.settings()
            if self.default_entry:
                from .mesh_presets import copy_cylinder
                if mesh.settings(c)!=self.default_entry.data:
                    raise ValueError('Generate a mesh after changing the settings.')
                if not self.output.text().strip():raise ValueError('Choose a results folder.')
                new=dfg.create(self.output.text(),c)
                copy_cylinder(self.default_entry,new)
                self.project=new
                self.default_entry=None
            folder=dfg.make_run(self.project,self.root.text(),c)
            self.cfg.setValue('solver_root',str(Path(self.root.text()).expanduser().resolve()))
            self.cfg.setValue('solver_python',self.python.text().strip())
            self.follow(folder)
            self.start('run',folder,self.python.text().strip())
        except Exception as e:self.status.setText(str(e))

    def start(self,stage,folder,python):
        self.log.clear()
        self.stage=stage
        self.token=folder/'stop'
        self.stopped=False
        self.toggle()
        self.status.setText('Meshing…' if stage=='mesh' else 'Solving…')
        env=QProcessEnvironment.systemEnvironment()
        for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:env.insert(name,'1')
        self.proc.setProcessEnvironment(env)
        self.proc.start(sys.executable,['-u','-m','nodals_gui.managed_run',str(self.token),
            python,'-u','-m','nodals_gui.schaefer','--'+stage+'-job',str(folder)])

    def toggle(self):
        for i in (0,1):self.tabs.setTabEnabled(i,not self.busy() or (i==0 and self.stage=='mesh'))
        self.generate.setEnabled(not self.busy())
        self.reuse.setEnabled(not self.busy())
        self.find_default.setEnabled(not self.busy())
        self.attach.setEnabled(not self.busy())
        self.cancel.setEnabled(self.busy())
        self.mesh_open.setEnabled(bool(self.project and (self.project/'mesh.vtu').is_file()) and not self.busy())
        self.solve_btn.setEnabled(bool(self.project and (self.project/'mesh_report.json').is_file()) and not self.busy())

    def receive(self):
        t=bytes(self.proc.readAllStandardOutput()).decode(errors='replace').strip()
        if t:self.log.appendPlainText(t)

    def failed(self,err):
        if err==QProcess.FailedToStart:
            self.log.appendPlainText(self.proc.errorString())
            self.done(1)

    def stop(self):
        self.stopped=True
        self.cancel.setEnabled(False)
        self.token.touch()

    def done(self,code,*_):
        self.receive()
        self.timer.stop()
        stage=self.stage
        self.stage=None
        self.toggle()
        if stage=='run':self.refresh(True)
        if self.stopped:
            self.status.setText('Stopped. Last published history retained.')
        elif code and not (code==3 and stage=='run' and (self.run_dir/'result.json').is_file()):
            self.status.setText('Job failed. Check the Log tab.')
            self.tabs.setCurrentIndex(4)
        elif stage=='mesh':
            d=read(self.project/'mesh_report.json')
            self.counts.setText(f"{d['tets']:,} tetrahedra   •   {d['nodes']:,} nodes   •   Minimum quality {d['min_quality']:.4g}   •   Exterior patches shown below")
            self.status.setText('3D mesh ready. Go to 2   Laminar solver.')
            self.draw_mesh()
        else:
            d=read(self.run_dir/'result.json')
            self.status.setText(('Solver converged' if d['converged'] else 'Finished without convergence')+f"   •   {d['steps']} iterations   •   {d['seconds']:.2f} s")

    def draw_mesh(self):
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        fig=self.preview.figure
        fig.clear()
        with np.load(self.project/'preview.npz') as m:
            X=m['X']
            ax=fig.add_subplot(111,projection='3d',computed_zorder=False)
            for name,color,edge in [('back','#eef3f5','#7392a4'),('inlet','#b4d8ea','#3e6981'),('cylinder','#f2a95e','#8f4418')]:
                F=m[name]
                ax.add_collection3d(Poly3DCollection(X[F][:,:,[0,2,1]],facecolors=color,edgecolors=edge,linewidths=.23))
        ax.set(xlim=(0,mesh.L),ylim=(0,mesh.H),zlim=(0,mesh.H))
        ax.set_box_aspect((mesh.L,mesh.H,mesh.H),zoom=min(2.6, .8*self.preview.width()/max(1,self.preview.height())))
        ax.view_init(20,-68)
        ax.set_axis_off()
        self.preview.draw_idle()

    def clear_result(self):
        self.stamp=None
        self.summary.setText('Awaiting the first iteration.')
        for i in range(3):
            for j in [1,3,5]:self.values.item(i,j).setText('—')
        for chart in (self.chart,self.res):
            chart.figure.clear()
            chart.draw_idle()
        self.comparison.clearContents()
        self.split.clear()
        self.condition.clear()

    def follow(self,folder):
        self.clear_result()
        self.run_dir=folder
        self.tabs.setCurrentIndex(2)
        self.timer.start()
        self.refresh()

    def open_run(self):
        name=QFileDialog.getExistingDirectory(self,'Select a 3D-1Z run folder',self.output.text())
        if not name:return
        try:
            p=Path(name)
            if read(p/'case.json')['benchmark_spec']['id']!=ID:
                raise ValueError('Select a Schäfer–Turek 3D-1Z run.')
            self.status.setText(str(p))
            self.follow(p)
        except Exception as e:self.status.setText(str(e))

    def refresh(self,force=False):
        if self.run_dir is None:return
        f=self.run_dir/'history.json'
        try:
            final=self.run_dir/'result.json'
            key=(f.stat().st_mtime_ns,final.is_file(),(self.run_dir/'stop').exists())
            if key==self.stamp and not force:return
            h=read(f)
            if not h:return
            row=h[-1]
            cfg=read(self.run_dir/'case.json')
            b=cfg['benchmark_spec']
            label='Interim'
            if key[1]:
                d=read(final)
                label='Solver converged' if d['converged'] else 'Finished without convergence'
                self.timer.stop()
            elif key[2]:
                label='Stopped'
                self.timer.stop()
            paper=b.get('force_method')==dfg.FORCE_METHOD and 'reaction_cd' in row
            main='DFG surface' if paper else 'Legacy reactions'
            self.summary.setText(f"{main}   •   {label}   •   Iteration {row['it']}   •   Momentum {row['nonlinear_mom']:.2e}   •   Continuity {row['nonlinear_cont']:.2e}   •   Change {row['flow_change']:.2e}")
            for i,k in enumerate(REFERENCE):
                self.values.item(i,1).setText(f'{row[k]:.9g}')
                self.values.item(i,3).setText(f"{row[k+'_error_pct']:+.4f}%")
                self.values.item(i,5).setText('Yes' if row[k+'_in_range'] else 'No')
            profile='Flux rescaled' if b['settings']['normalize'] else 'Exact nodal'
            self.condition.setText(f"{cfg['backend'].upper()}   •   {profile}   •   Discrete Re {b['actual_Re']:.5g}   •   Mean {b['bulk_m_s']:.6g} m/s   •   Peak {b['peak_m_s']:.6g} m/s   •   Scale {b['force_scale_N']:.4g} N")
            series=[(main,''),('Full stress','direct_')]
            if paper:
                series.append(('Reactions','reaction_'))
                self.split.setText(f"Pressure + shear     Cd   {row['pressure_cd']:.7g} {row['shear_cd']:+.7g}     •     Cl   {row['pressure_cl']:.7g} {row['shear_cl']:+.7g}     •     Span reaction {row['span_force_N']:.3g} N")
            else:
                self.split.setText('Earlier run with reaction forces. Use the saved mesh for a fresh solve with the published surface formula.')
            self.comparison.setRowCount(len(series))
            for i,(title,prefix) in enumerate(series):
                for j,t in enumerate([title]+[f'{row[prefix+k]:.9g}' for k in ('cd','cl')]):
                    self.comparison.setItem(i,j,cell(t,False))
            fig=self.res.figure
            fig.clear()
            ax=fig.subplots()
            for k,title in [('nonlinear_mom','Momentum'),('nonlinear_cont','Continuity'),('flow_change','Field change')]:
                ax.semilogy([x['it'] for x in h],[max(x[k],1.e-30) for x in h],'.-',label=title)
            ax.axhline(cfg['global_rtol'],ls='--',color='#666',label='Tolerance')
            ax.grid(alpha=.2)
            ax.set_xlabel('Steady iteration')
            ax.set_ylabel('Relative residual / change')
            ax.legend(fontsize=9)
            self.res.draw_idle()
            if self.tail.isChecked():h=h[-10:]
            self.chart.figure.clear()
            axes=self.chart.figure.subplots(2,1,sharex=True)
            for ax,k,title,color in zip(axes,['cd','cl'],['Drag  Cd','Lift  Cl'],['#136e83','#b76308']):
                if self.compare.isChecked():
                    for (method,prefix),shade,style in zip(series[1:],['#7268ab','#697a86'],['--',':']):
                        ax.plot([x['it'] for x in h],[x[prefix+k] for x in h],style,color=shade,label=method)
                ax.plot([x['it'] for x in h],[x[k] for x in h],'o-',ms=3,color=color,label=main)
                ax.axhspan(*BOUNDS[k],alpha=.14,color='#39876e',label='1996 range')
                ax.axhline(REFERENCE[k],ls='--',lw=1.4,color='#4b4b4b',label='3D reference')
                ax.grid(alpha=.18)
                ax.set_ylabel(title)
                ax.ticklabel_format(useOffset=False)
                ax.xaxis.get_major_locator().set_params(integer=True)
            axes[0].legend(ncol=5 if self.compare.isChecked() else 3,fontsize=9)
            axes[1].set_xlabel('Steady iteration')
            self.chart.draw_idle()
            self.stamp=key
        except FileNotFoundError:pass
        except (ValueError,KeyError,IndexError,OSError) as err:self.status.setText(str(err))

    def open_folder(self):
        if self.run_dir:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.run_dir)))

    def paraview(self,volume=False):
        path=None
        if volume and self.project:path=self.project/'mesh.vtu'
        elif self.run_dir:
            paths=sorted((self.run_dir/'vtu').glob('flow_*.vtu'))
            if paths:path=paths[-1]
        if path is None or not path.exists():
            self.status.setText('The solution VTU becomes available at the end of the solve.')
        elif not QProcess.startDetached('paraview',[str(path)])[0]:
            self.status.setText('Open '+str(path)+' in ParaView.')
