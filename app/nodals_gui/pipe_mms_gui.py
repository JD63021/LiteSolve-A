# SPDX-License-Identifier: GPL-3.0-or-later
"""Short-pipe refinement study, with separate per-level and whole-study views."""
from pathlib import Path
import sys
from PySide6.QtCore import QSettings,QTimer,QUrl,QProcess
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QWidget,QHBoxLayout,QVBoxLayout,QScrollArea,QTabWidget,
    QLabel,QPushButton,QLineEdit,QFormLayout,QFileDialog,QPlainTextEdit,
    QHeaderView,QComboBox)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT
from . import pipe_mms as mms
from .unified_gui import table,cell,combo
from .unified_core import read

EXAMPLE=mms.APP.parent/'examples'/'pipe_mms_cpu'


def note(layout,text):
    label=QLabel(text)
    label.setWordWrap(True)
    layout.addWidget(label)
    return label


def button(layout,text,fn):
    b=QPushButton(text)
    b.clicked.connect(lambda:fn())
    layout.addWidget(b)
    return b


def fill(w,rows):
    w.setRowCount(len(rows))
    for i,row in enumerate(rows):
        for j,value in enumerate(row):
            w.setItem(i,j,cell(str(value),False))
    w.resizeRowsToContents()


def grid(labels):
    w=table(labels)
    w.verticalHeader().hide()
    w.horizontalHeader().setStretchLastSection(False)
    w.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    return w


def canvas(layout):
    chart=FigureCanvasQTAgg(Figure(figsize=(9,3.2),layout='constrained'))
    chart.setMinimumHeight(230)
    layout.addWidget(NavigationToolbar2QT(chart,chart.parent()))
    layout.addWidget(chart,1)
    return chart


class MMSWorkspace(QWidget):
    benchmark_id=mms.ID
    def __init__(self,parent=None):
        super().__init__(parent)
        self.saved=QSettings('MathBridge','LiteSolve-A-Unified')
        self.fields={}
        self.folder=None
        self.active=False
        self.data=None
        self.proc=QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.setWorkingDirectory(str(mms.APP))
        self.proc.readyReadStandardOutput.connect(self.receive)
        self.proc.finished.connect(self.finished)
        self.proc.errorOccurred.connect(self.failed)
        self.timer=QTimer(self)
        self.timer.setInterval(550)
        self.timer.timeout.connect(self.refresh)
        top=QVBoxLayout(self)
        title=note(top,'Hagen–Poiseuille   •   Short-pipe MMS   •   P1/P1')
        title.setProperty('font_scale',1.2)
        self.tabs=QTabWidget()
        top.addWidget(self.tabs,1)
        self.setup_page()
        self.solver_page()
        self.results_page()
        self.history_page()
        bar=QHBoxLayout()
        top.addLayout(bar)
        self.status=note(bar,'Check the refinement plan, then select the solver.')
        bar.setStretch(0,1)
        self.open_btn=button(bar,'Open study…',self.open_study)
        self.folder_btn=button(bar,'Results folder',self.open_folder)
        self.folder_btn.setEnabled(False)
        self.stop_btn=button(bar,'Stop study',self.stop)
        self.stop_btn.setEnabled(False)
        for w in self.fields.values():w.textChanged.connect(self.preview)
        self.backend.currentIndexChanged.connect(self.preview)
        self.preview()

    def page(self,title,scroll=False):
        page=QWidget()
        if scroll:
            area=QScrollArea()
            area.setWidgetResizable(True)
            area.setWidget(page)
            self.tabs.addTab(area,title)
        else:self.tabs.addTab(page,title)
        return QVBoxLayout(page)

    def controls(self,layout,items):
        f=QFormLayout()
        for k,label in items:
            w=QLineEdit(str(mms.DEFAULT[k]))
            f.addRow(label,w)
            self.fields[k]=w
        layout.addLayout(f)

    def setup_page(self):
        v=self.page('1   Mesh series',True)
        note(v,'Each level doubles resolution in all three directions. Meshes run one at a time with the same parabolic inlet and exact outlet traction.')
        pair=QHBoxLayout()
        v.addLayout(pair)
        self.controls(pair,[('diameter','Diameter [m]'),('length_D','Length / diameter'),
                            ('Re','Reynolds number'),('nu','Viscosity ν [m²/s]'),('density','Density [kg/m³]')])
        pair.addSpacing(22)
        self.controls(pair,[('levels','Number of levels'),('base','Initial cross-section factor'),
                            ('axial','Initial axial intervals'),('cap','Tetrahedra cap per mesh')])
        self.plan_note=note(v,'')
        self.plan_table=grid(['Level','Sectors','Axial intervals','Nodes','Tetrahedra','h [m]'])
        self.plan_table.setMinimumHeight(235)
        v.addWidget(self.plan_table,1)
        note(v,'The cross-section factor starts at 1 for eight sectors. It scales the mirrored O-grid core, rings and transition rows together. The nominal h is the cube root of exact pipe volume divided by tetrahedron count.')
        row=QHBoxLayout()
        v.addLayout(row)
        if (EXAMPLE/'summary.json').exists():
            button(row,'View CPU example',lambda:self.bind(EXAMPLE))
        button(row,'Continue to solver →',lambda:self.tabs.setCurrentIndex(1))

    def path_field(self,form,key,label,default,directory=True):
        box=QWidget()
        row=QHBoxLayout(box)
        row.setContentsMargins(0,0,0,0)
        edit=QLineEdit(str(self.saved.value(key,str(default))))
        row.addWidget(edit)
        def browse():
            value=(QFileDialog.getExistingDirectory(self,label,edit.text()) if directory
                   else QFileDialog.getOpenFileName(self,label,edit.text())[0])
            if value:edit.setText(value)
        button(row,'Browse',browse)
        form.addRow(label,box)
        return edit

    def solver_page(self):
        v=self.page('2   Solver & launch',True)
        note(v,'Steady NodalS   •   Assembled FGMRES with full SIMPLE preconditioning. Only converged levels contribute to the measured orders.')
        f=QFormLayout()
        v.addLayout(f)
        self.backend=combo([('NVIDIA GPU','gpu'),('OpenMP CPU','cpu')])
        f.addRow('Backend',self.backend)
        self.controls(v,[('gpu','GPU index'),('threads','OpenMP threads'),('outer','Maximum iterations per level'),
                         ('tol','Residual and field change tolerance'),('fg_tol','FGMRES relative tolerance'),
                         ('relax','Flow relaxation')])
        f=QFormLayout()
        v.addLayout(f)
        self.root=self.path_field(f,'solver_root','NodalS Stage 1 folder',mms.ROOT)
        py=Path.home()/'miniconda3/bin/python'
        self.python=self.path_field(f,'solver_python','Solver Python',py if py.exists() else sys.executable,False)
        self.parent_path=self.path_field(f,'output_root','Project parent folder',mms.OUTPUT)
        self.launch_note=note(v,'')
        self.run_btn=button(v,'Run mesh series',self.start)
        self.run_btn.setMinimumHeight(54)
        v.addStretch()

    def results_page(self):
        v=self.page('3   Convergence')
        self.heading=note(v,'Start a study or open an existing study folder.')
        self.values=grid(['Level','Tets','h [m]','Velocity L²','Order u','Shifted p L²','Order p'])
        self.values.setMinimumHeight(146)
        self.values.setMaximumHeight(265)
        v.addWidget(self.values,1)
        self.chart=canvas(v)
        mms.plot_rates(self.chart.figure,[])
        row=QHBoxLayout()
        v.addLayout(row)
        self.levels=QComboBox()
        self.levels.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        row.addWidget(self.levels)
        button(row,'Open in ParaView',self.paraview)
        button(row,'Convergence CSV',self.open_csv)
        row.addStretch()
        note(v,'The L² norms use full volume integrals. Pressure is in Pa with one constant offset removed. Dashed lines are guides. Orders use consecutive measured errors.')

    def history_page(self):
        v=self.page('4   Diagnostics')
        note(v,'Relative norms use the exact velocity and mean-free pressure. The signed shift in Pa is subtracted from computed pressure.')
        self.detail=grid(['Level','Steps','u error [%]','p error [%]','Shift [Pa]','Momentum','Continuity','Change'])
        self.detail.setMinimumHeight(145)
        self.detail.setMaximumHeight(270)
        v.addWidget(self.detail)
        self.residuals=canvas(v)
        self.log=QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.document().setMaximumBlockCount(3000)
        self.tabs.addTab(self.log,'Log')

    def config(self):
        return mms.settings(dict({k:v.text() for k,v in self.fields.items()},backend=self.backend.currentData()))

    def preview(self,*_):
        self.fields['gpu'].setEnabled(self.backend.currentData()=='gpu')
        try:
            c=self.config()
            grids=mms.plan(c)
            fill(self.plan_table,[[r['level'],r['sectors'],r['axial'],f"{r['nodes']:,}",f"{r['tets']:,}",f"{r['h_m']:.5g}"] for r in grids])
            n=grids[-1]['tets']
            info=f"{c['length']:.5g} m long   •   Re {c['Re']:g}   •   Mean speed {c['speed']:.6g} m/s   •   {len(grids)} levels   •   Finest mesh {n:,} tets"
            if c['Re']>=2300:info+='   •   Reference assumes laminar flow throughout.'
            if n>c['cap']:info+='   •   Above cap. Reduce the series or increase the cap.'
            ok=n<=c['cap']
        except (ValueError,OverflowError) as err:
            fill(self.plan_table,[])
            info='Check inputs. '+str(err)
            ok=False
        self.plan_note.setText(info)
        self.launch_note.setText(info)
        self.run_btn.setEnabled(ok and not self.active)

    def busy(self):
        return self.active

    def start(self):
        if self.active:return
        try:
            if any(not w.text().strip() for w in (self.python,self.root,self.parent_path)):
                raise ValueError('Choose paths for the solver, Python and output.')
            folder=mms.create(self.parent_path.text(),self.root.text(),self.config())
            for k,w in [('solver_root',self.root),('solver_python',self.python),('output_root',self.parent_path)]:
                self.saved.setValue(k,w.text())
            self.bind(folder)
            self.active=True
            self.toggle()
            self.status.setText('Starting the first mesh…')
            self.proc.start(sys.executable,['-u','-m','nodals_gui.managed_run',str(folder/'stop'),
                            self.python.text().strip(),'-u','-m','nodals_gui.pipe_mms','--study',str(folder)])
        except Exception as e:
            self.status.setText(str(e))

    def toggle(self):
        for i in (0,1):self.tabs.setTabEnabled(i,not self.active)
        self.open_btn.setEnabled(not self.active)
        self.stop_btn.setEnabled(self.active)
        self.preview()

    def bind(self,folder):
        self.timer.stop()
        self.folder=folder
        self.folder_btn.setEnabled(True)
        self.data=None
        self.revision=None
        self.history_stamp=None
        self.log.clear()
        self.heading.setText('Waiting for the first converged solution…')
        self.levels.clear()
        fill(self.values,[])
        fill(self.detail,[])
        mms.plot_rates(self.chart.figure,[])
        self.chart.draw_idle()
        self.residuals.figure.clear()
        self.residuals.draw_idle()
        self.tabs.setCurrentIndex(2)
        self.timer.start()
        self.refresh()

    def open_study(self):
        path=QFileDialog.getExistingDirectory(self,'Select a pipe_mms study folder',self.parent_path.text())
        if not path:return
        try:
            folder=Path(path)
            if read(folder/'summary.json')['id']!=mms.ID:
                raise ValueError('Choose a pipe MMS study folder.')
            self.bind(folder)
        except (OSError,ValueError,KeyError) as e:self.status.setText(str(e))

    def open_folder(self):
        if self.folder:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder)))

    def open_csv(self):
        if self.folder and (self.folder/'convergence.csv').exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder/'convergence.csv')))
        else:self.status.setText('CSV becomes available after the first converged level.')

    def paraview(self):
        if not self.levels.count():return
        folder=self.folder/f"level_{self.levels.currentData():02d}"
        vtu=sorted((folder/'vtu').glob('flow_*.vtu'))
        if not vtu or not QProcess.startDetached('paraview',[str(vtu[-1])])[0]:
            self.status.setText('Open the solution in '+str(folder/'vtu'))

    def receive(self):
        t=bytes(self.proc.readAllStandardOutput()).decode(errors='replace').strip()
        if t:self.log.appendPlainText(t)

    def stop(self):
        if self.active:
            (self.folder/'stop').touch()
            self.stop_btn.setEnabled(False)
            self.status.setText('Stopping the study…')

    def failed(self,error):
        if error==QProcess.FailedToStart:
            self.log.appendPlainText(self.proc.errorString())
            self.finished(1)

    def finished(self,code,*_):
        self.receive()
        self.timer.stop()
        self.active=False
        self.toggle()
        self.refresh()
        if (self.folder/'stop').exists():
            self.status.setText('Stopped. Completed levels retained.')
        elif code:
            self.status.setText((self.data or {}).get('message','Study failed. Check the Log tab and the current level’s run.log.'))
            self.tabs.setCurrentIndex(4)

    def refresh(self):
        try:
            if not self.folder:return
            p=self.folder/'summary.json'
            stamp=p.stat().st_mtime_ns
            if stamp!=self.revision:
                d=read(p)
                self.data=d
                self.display(d)
                self.revision=stamp
            d=self.data
            i=d['current']
            f=self.folder/f'level_{i:02d}'/'history.json'
            stopped=(self.folder/'stop').exists()
            if d['status']!='running' or stopped:self.timer.stop()
            if not f.is_file() or self.history_stamp==(i,f.stat().st_mtime_ns):return
            hist=read(f)
            if not hist:return
            self.history_stamp=(i,f.stat().st_mtime_ns)
            last=hist[-1]
            if d['status']=='running' and not stopped:
                self.status.setText(f"Level {i}   •   Iteration {last['it']}   •   Momentum {last['nonlinear_mom']:.2e}   •   Continuity {last['nonlinear_cont']:.2e}   •   Change {last['flow_change']:.2e}")
            fig=self.residuals.figure
            fig.clear()
            ax=fig.subplots()
            for key,label in [('nonlinear_mom','Momentum'),('nonlinear_cont','Continuity'),('flow_change','Change')]:
                ax.semilogy([x['it'] for x in hist],[max(x[key],1.e-30) for x in hist],'.-',label=label)
            ax.axhline(d['settings']['tol'],linestyle='--',color='#888',label='Tolerance')
            ax.set_xlabel(f'Level {i}   •   Steady iteration')
            ax.set_ylabel('Relative residual / change')
            ax.legend(fontsize=9)
            ax.grid(alpha=.2)
            self.residuals.draw_idle()
        except FileNotFoundError:pass
        except (ValueError,KeyError,OSError) as e:self.status.setText(str(e))

    def display(self,d):
        rows=d['rows']
        c=d['settings']
        self.heading.setText(f"{c['backend'].upper()}   •   Re {c['Re']:g}   •   Length {c['length_D']:g}D   •   {len(rows)} of {len(d['grids'])} converged   •   {self.folder.name}")
        if (self.folder/'stop').exists():self.status.setText('Stopped. Completed levels retained.')
        elif d['status']=='running':self.status.setText(f"Working on level {d['current']}…")
        elif d['status']=='complete':self.status.setText('Study complete. Select a level to view its solution.')
        else:self.status.setText(d.get('message','Study interrupted.'))
        def order(v):return '—' if v is None else f'{v:.3f}'
        fill(self.values,[[r['level'],f"{r['tets']:,}",f"{r['h_m']:.4g}",f"{r['velocity_L2']:.4e}",
                         order(r['velocity_order']),f"{r['pressure_L2']:.4e}",order(r['pressure_order'])] for r in rows])
        fill(self.detail,[[r['level'],r['steps'],f"{100*r['velocity_rel']:.5g}",f"{100*r['pressure_rel']:.5g}",
                          f"{r['p_shift_Pa']:+.4e}",*[f"{r[k]:.2e}" for k in ('momentum','continuity','change')]] for r in rows])
        if len(rows)!=self.levels.count():
            self.levels.clear()
            for r in rows:self.levels.addItem(f"Level {r['level']}   •   {r['tets']:,} tets",r['level'])
            self.levels.setCurrentIndex(len(rows)-1)
            mms.plot_rates(self.chart.figure,rows)
            self.chart.draw_idle()
