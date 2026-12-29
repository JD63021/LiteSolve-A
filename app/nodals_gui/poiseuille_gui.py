# SPDX-License-Identifier: GPL-3.0-or-later
"""Steady laminar pipe in the six-step LiteSolve workflow."""
import numpy as np
from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,
                               QFormLayout,QHeaderView,QTabWidget)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT
from .unified_benchmark_gui import BenchmarkWorkspace
from .unified_gui import UnifiedWorkspace,table,cell
from .unified_core import positive
from .unified_benchmark import LAMINAR_ID
from .poiseuille import spec


class PipeWorkspace(BenchmarkWorkspace):
    is_laminar=True
    finished=UnifiedWorkspace.finished
    def __init__(self,parent=None):
        self.benchmark_id=LAMINAR_ID
        self.is_choi=self.is_bend=False
        self.viewer=None
        UnifiedWorkspace.__init__(self,parent,expert=False)
        self.physics.setCurrentIndex(self.physics.findData('laminar'))
        self.scheme.setCurrentIndex(self.scheme.findData('steady'))
        self.physics.setEnabled(False)
        self.scheme.setEnabled(False)
        for i in reversed(range(self.mode.count())):
            if self.mode.itemData(i) not in ('simple_full','segregated','simple_lower','hybrid','pcd_full','pcd_lower'):
                self.mode.removeItem(i)
        self.mode.setCurrentIndex(self.mode.findData('simple_full'))
        for k,v in dict(nu='1e-3',density=1,outer=500,outer_tol='1e-6',global_tol='1e-6',
                        report=5,vtu=100,checkpoint_every=5).items():
            self.fields[k].setText(str(v))
        self.method.setCurrentIndex(1)
        self.grid_sectors.setText('32')
        self.grid_axial.setText('4')
        self.grid_growth.setText('1.15')
        self.bulk_layers.setText('3')
        self.bulk_ratio.setText('1.2')
        self.physics_changed()
        self.status.setText('Set the diameter and Reynolds number, then scan the benchmark pipe.')
        self.fields['nu'].textChanged.connect(self.update_guidance)
        self.bc_table.itemChanged.connect(self.update_guidance)
        self.pages.currentChanged.connect(self.update_guidance)

    def build_physics(self):
        super().build_physics()
        page=self.pages.widget(1).widget()
        form=page.findChild(QFormLayout)
        page.layout().itemAt(1).widget().setText('Steady laminar flow with no slip. Choose the CPU or GPU assembled solver. If you change viscosity, reapply Re on the next page to preserve the inlet Reynolds number.')
        for widget in [self.wall,self.fast_smoother,*(self.fields[k] for k in ('dt','end','picard_tol','picard_cap'))]:
            form.setRowVisible(widget,False)

    def get_settings(self):
        s=UnifiedWorkspace.get_settings(self)
        if s['physics']!='laminar' or s['scheme']!='steady':
            raise ValueError('Select steady laminar flow.')
        return s

    def speed(self):
        return (positive(self.target_re.text(),'Reynolds number')*positive(self.fields['nu'].text(),'Viscosity')
                /positive(self.diameter.text(),'Diameter'))

    def scan(self):
        self.speed()
        d=positive(self.diameter.text(),'Diameter')
        self.bulk_h.setText(f'{d/7:.10g}')
        self.bulk_local.setText('0')
        self.bulk_first.clear()
        self.grid_first.setText(f'{d/25:.10g}')
        self.box_lo.setText(f'{-d/4:g},{-d/4:g},{20*d:g}')
        self.box_hi.setText(f'{d/4:g},{d/4:g},{30*d:g}')
        self.box_h.setText(str(d/12))
        self.box_enabled.setChecked(False)
        UnifiedWorkspace.scan(self)

    def scan_complete(self):
        UnifiedWorkspace.scan_complete(self)
        self.apply_initial_re()
        if self.method.currentData():
            self.mesh_info.setText('Preview the inlet or generate the full mirrored grid with the spacing above.')

    def apply_initial_re(self):
        self.require_geometry()
        rows=[i for i in range(self.bc_table.rowCount()) if self.bc_table.cellWidget(i,1).currentData()=='inlet']
        if len(rows)!=1:raise ValueError('Use exactly one inlet.')
        speed=self.speed()
        self.bc_table.item(rows[0],2).setText(f'{speed:.12g}')
        self.bc_cache.update(self.current_conditions())
        self.status.setText(f'Parabolic inlet   •   Bulk speed {speed:.7g} m/s')
        self.update_guidance()

    def build_patches(self):
        UnifiedWorkspace.build_patches(self)
        self.patch_note.setText('Use one parabolic inlet, one zero-traction outlet and a stationary no-slip wall. The inlet value is the cross-sectional mean speed.')
        self.bc_table.horizontalHeaderItem(2).setText('Bulk speed [m/s]')
        self.button(self.pages.widget(2).layout(),'Reapply initial Reynolds number using current viscosity',lambda:self.guard(self.apply_initial_re))

    def build_mesh(self):
        UnifiedWorkspace.build_mesh(self)
        self.remesh_button.hide()
        l=self.pages.widget(3).widget().layout()
        self.prediction=QLabel()
        self.prediction.setWordWrap(True)
        l.insertWidget(1,self.prediction)
        self.build_grid_options(l)

    def update_guidance(self,*args):
        if self._syncing or not hasattr(self,'prediction'):return
        try:
            d=positive(self.diameter.text(),'Diameter')
            nu=positive(self.fields['nu'].text(),'Viscosity')
            rho=positive(self.fields['density'].text(),'Density')
            u=next((positive(v['speed'],'Bulk speed') for v in self.current_conditions().values()
                    if v['type']=='inlet'),self.speed())
            re=u*d/nu
            self.prediction.setText(f'Re {re:.6g}   •   Darcy f = {64/re:.6g}   •   Analytical loss {32*rho*nu*u/d**2:.6g} Pa/m   •   Centreline speed {2*u:.6g} m/s. '
                                    +('Re is outside the usual laminar range. ' if re>=2300 else '')
                                    +'Choose spacing directly. No wall functions are used.')
        except (ValueError,TypeError,KeyError,AttributeError):
            self.prediction.setText('Check the inlet and fluid properties.')

    def prepare_data(self):
        data=UnifiedWorkspace.prepare_data(self)
        data['benchmark_spec']=spec(self.scan_req['diameter'])
        return data

    def solver_command(self,cfg):
        return ['-m','nodals_gui.pipe_runner',self.scan_req['solver_root']]

    def build_run(self):
        UnifiedWorkspace.build_run(self)
        r=QHBoxLayout()
        self.watch_button=self.button(r,'Live Hagen–Poiseuille comparison',lambda:self.watch(self.run_dir))
        self.button(r,'Open saved pipe…',self.attach_running)
        r.addStretch()
        self.pages.widget(5).layout().insertLayout(2,r)


class PipePanel(QWidget):
    def __init__(self,parent,d,folder,embedded=True):
        super().__init__(parent)
        v=QVBoxLayout(self)
        summary=QLabel(f"Re {d['Re']:.6g}   •   Bulk speed {d['measured_Ub_m_s']:.6g} m/s   •   Darcy f = 64/Re = {d['reference_darcy']:.6g}   •   Analytical loss {d['reference_gradient_Pa_m']:.6g} Pa/m")
        summary.setWordWrap(True)
        v.addWidget(summary)
        tabs=QTabWidget()
        v.addWidget(tabs,1)
        page=QWidget()
        tabs.addTab(page,'Pressure losses')
        layout=QVBoxLayout(page)
        w=table(['Section [D]','Δp CFD [Pa]','Δp exact [Pa]','Darcy f CFD','Error [%]'])
        w.setRowCount(len(d['sections']))
        for i,r in enumerate(d['sections']):
            for j,t in enumerate([f"{r['from_D']:g}–{r['to_D']:g}",f"{r['dp_Pa']:.7g}",f"{r['reference_dp_Pa']:.7g}",f"{r['darcy']:.7g}",f"{r['error_pct']:+.4f}"]):
                w.setItem(i,j,cell(t,False))
        w.verticalHeader().hide()
        w.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        w.resizeRowsToContents()
        layout.addWidget(w,1)
        info=QLabel(d['pressure_note']+' '+d['reference_note']+'\n'+'\n'.join(d['warnings']))
        info.setWordWrap(True)
        layout.addWidget(info)
        page=QWidget()
        tabs.addTab(page,'Velocity at 25D')
        layout=QVBoxLayout(page)
        title=QLabel(f"RMS velocity error at unique mesh intersections / bulk speed   •   {d['velocity_rms_pct']:.4g}%")
        title.setWordWrap(True)
        layout.addWidget(title)
        canvas=FigureCanvasQTAgg(Figure(figsize=(7,3.6),layout='constrained'))
        layout.addWidget(NavigationToolbar2QT(canvas,self))
        layout.addWidget(canvas,1)
        ax=canvas.figure.subplots()
        p=d['profile']
        x=np.linspace(0,1,201)
        ax.plot(x,2*d['measured_Ub_m_s']*(1-x*x),lw=2,color='#146889',label='Hagen–Poiseuille')
        ax.scatter(p['r_R'],p['velocity'],s=12,c='#be641e',alpha=.65,label='NodalS')
        ax.set(xlabel='Radius / pipe radius',ylabel='Axial velocity [m/s]')
        ax.grid(alpha=.2)
        ax.legend()
        row=QHBoxLayout()
        v.addLayout(row)
        for t,path in [('Section CSV',folder/'sections.csv'),('Profile CSV',folder/'profile_25D.csv'),('Report folder',folder)]:
            b=QPushButton(t)
            b.clicked.connect(lambda _,p=path:QDesktopServices.openUrl(QUrl.fromLocalFile(str(p))))
            row.addWidget(b)
