# SPDX-License-Identifier: GPL-3.0-or-later
"""Vogel–Eaton step workspace, mesh controls and live comparisons."""
import sys
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt,QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QTabWidget,QLabel,
    QPushButton,QLineEdit,QAbstractItemView,QDialog)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT
from .unified_gui import NAMES,ROOT,SOLVER,combo,table,cell
from .unified_benchmark_gui import BenchmarkBase
from .unified_core import read,integer
from . import step_mesh as grid
from . import unified_step as step

class StepWorkspace(BenchmarkBase):
    benchmark_id=step.STEP_ID
    allow_slip=True
    def __init__(self,parent=None,benchmark_id=step.STEP_ID):
        self.benchmark_id=benchmark_id
        self.reduced=benchmark_id==step.SLIP_ID
        self.width=grid.step_width(benchmark_id)
        self.default_grid=grid.SLIP_DEFAULT if self.reduced else grid.DEFAULT
        self.viewer=None
        super().__init__(parent,expert=False)
        for obj,key in [(self.physics,'rans'),(self.scheme,'steady'),(self.backend,'gpu'),(self.mode,'perf13_simple')]:
            obj.setCurrentIndex(obj.findData(key))
        for obj in (self.physics,self.scheme):obj.setEnabled(False)
        self.backend.removeItem(self.backend.findData('cpu'))
        for i in reversed(range(self.mode.count())):
            if self.mode.itemData(i) not in ('mpi_simple','perf13_simple','resident_simple','resident_coupled'):self.mode.removeItem(i)
        defaults=dict(nu=step.NU,density=1.225,outer=5000,outer_tol=.0001,global_tol=.001,
                      relax=.5,report=10,vtu=500,checkpoint_every=100)
        if self.reduced:defaults.update(step.SLIP_SETTINGS)
        for k,value in defaults.items():
            self.fields[k].setText(str(value))
        self.physics_changed()
        self.method.currentIndexChanged.connect(self.update_mesh_controls)
        self.fields['nu'].textChanged.connect(self.update_plan)
        self.pages.currentChanged.connect(self.update_plan)
        self.bc_table.itemChanged.connect(self.update_plan)
        self.update_mesh_controls()
        self.status.setText('Select the mesh and scan the 3H slip step.' if self.reduced else 'Select the mesh and scan the full-width step.')

    def build_geometry(self):
        l=self.page(NAMES[0],True)
        self.note(l,'Vogel–Eaton • 3H slip step (quasi-2D)' if self.reduced else 'Vogel–Eaton backward-facing step').setProperty('font_scale',1.25)
        self.note(l,f'Isothermal channel   •   H = 38.1 mm   •   width {1000*self.width:g} mm   •   heights 4H → 5H   •   inlet −3.8H   •   outlet 25H')
        self.note(l,'At 11.3 m/s, Re based on the step height is 28,000. The experimental reattachment length is 6.667H (254 mm).')
        f=self.form(l)
        self.method=combo([('Globally symmetric • structured tetrahedra',True),('Gmsh Delaunay • optional wall layers',False)])
        self.sides=combo([('Wall • centroid Spalding wall function','wall_function'),
                          ('No slip • zero velocity at all side nodes','zero_velocity'),
                          ('Slip • impermeable, zero tangential stress','slip')])
        if self.reduced:
            self.sides.setCurrentIndex(self.sides.findData('slip'))
            self.sides.setEnabled(False)
        self.profile=combo([('Earlier uniform inlet','plug'),('Fitted boundary layer • Vogel–Eaton moments','fitted')])
        for label,w in [('Mesh',self.method),('Both sidewalls',self.sides),('Inlet',self.profile)]:f.addRow(label,w)
        self.source=combo([('Step','ve_step')])
        if self.reduced:
            self.note(l,'The narrow 3D domain approximates two-dimensional flow. Both sides are impermeable and shear-free. The four physical walls use SST. The comparison uses the same experimental reference as the wide case.')
        self.note(l,'Both meshes solve the entire width. The mirror plane has no boundary condition. The fitted inlet repeats the lower-wall fit at the ceiling. Both use uniform inlet turbulence estimates.')
        f=self.form(l)
        self.solver_root=self.path(f,'Unified NodalS solver folder',self.settings.value('solver_root',str(SOLVER)),True)
        py=Path.home()/'miniconda3/bin/python'
        self.solver_python=self.path(f,'Solver Python',self.settings.value('solver_python',str(py) if py.is_file() else sys.executable))
        self.mesher_python=self.path(f,'Gmsh / mesher Python',self.settings.value('mesher_python',sys.executable))
        self.output_root=self.path(f,'Project parent folder',self.settings.value('output_root',str(Path.home()/'Downloads'/'LiteSolve-A_projects')),True)
        row=QHBoxLayout()
        l.addLayout(row)
        self.button(row,'Scan step geometry',lambda:self.guard(self.scan))
        self.button(row,'Stop active job',self.stop)
        self.button(l,'Open running or saved step comparison…',self.attach_running)
        self.geometry_info=self.note(l,'No geometry loaded.')
        l.addStretch(1)

    def source_req(self):
        root=Path(self.solver_root.text()).expanduser().resolve()
        if self.mode.currentData()!='mpi_simple' and not getattr(self,'bundled_rans',False) and not (root/'run_unified.py').is_file():raise ValueError('Select the installed NodalS solver directory')
        return dict(source='ve_step',step_id=self.benchmark_id,structured=self.method.currentData(),solver_root=str(root),
                    cap=integer(self.cap.text(),'Maximum tetrahedra',1,10000000))

    def build_physics(self):
        super().build_physics()
        self.pages.widget(1).widget().layout().itemAt(1).widget().setText(
            'Choose CPU MPI, GPU PERF13 or GPU PERF10. The floor, step, upstream wall and ceiling use SST wall functions. Both sidewalls use the condition selected on the first page.')

    def build_patches(self):
        super().build_patches()
        self.group.hide()
        self.assign_button.hide()
        self.face_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.bc_table.horizontalHeaderItem(2).setText('Reference speed [m/s]')
        self.sides.currentIndexChanged.connect(self.side_message)
        self.sides.currentIndexChanged.connect(self.sync_groups)
        self.side_message()

    def side_message(self,*_):
        side={'wall_function':'Both sides use the earlier centroid Spalding wall function.',
              'zero_velocity':'Both sides use SST with velocity fixed to zero, including inlet edges.',
              'slip':'Both sides are impermeable with no wall shear or SST wall treatment.'}[self.sides.currentData()]
        self.patch_note.setText(side+' Edit the inlet speed, k and ω below.')

    def patch_kinds(self):
        kinds=grid.KINDS.copy()
        if self.sides.currentData()=='slip':
            kinds.update(left='slip',right='slip')
        return kinds

    def default_bc(self,typ,b=None):
        if typ=='inlet':b=dict(speed_m_s=step.SPEED,k=step.K_IN,omega=step.OMEGA_IN)
        return super().default_bc(typ,b)

    def sync_groups(self,*args):
        super().sync_groups(*args)
        if self._syncing:return
        for i in range(self.bc_table.rowCount()):
            w=self.bc_table.cellWidget(i,1)
            w.setEnabled(False)
            if self.bc_table.item(i,0).text() in ('left','right'):
                w.blockSignals(True)
                w.setCurrentIndex(w.findData(self.patch_kinds()['left']))
                if self.sides.currentData()=='zero_velocity':w.setItemText(w.currentIndex(),'No slip')
                w.blockSignals(False)
            for j in range(2,6):
                if j==5 or w.currentData()!='inlet':
                    self.bc_table.setItem(i,j,cell('0' if j==5 else '',False))

        self.sync_layers()

    def get_boundaries(self):
        a,c=super().get_boundaries()
        if any(a[f['id']]!=f['label'] for f in self.meta['faces']) or {k:v['type'] for k,v in c.items()}!=self.patch_kinds():
            raise ValueError('Rescan the step to restore the required patches')
        return a,c

    def build_mesh(self):
        super().build_mesh()
        self.remesh_button.hide()
        self.cap.setText('5000000')
        self.bulk_h.setText('.01143')
        self.bulk_layers.setText('1')
        self.bulk_first.setText('.005512196')
        self.bulk_ratio.setText('1.2')
        self.box_lo.setText(f'0,0,{-self.width/2:g}')
        self.box_hi.setText(f'.38,.06,{self.width/2:g}')
        self.box_h.setText('.007')
        l=self.pages.widget(3).widget().layout()
        row=QHBoxLayout()
        row.addWidget(QLabel('Target centroid y⁺'))
        self.target=QLineEdit('40')
        self.target.setMaximumWidth(120)
        row.addWidget(self.target)
        self.button(row,'Use suggested heights',lambda:self.guard(self.apply_heights))
        row.addStretch(1)
        l.insertLayout(1,row)
        self.hint=QLabel()
        self.hint.setWordWrap(True)
        self.hint.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        l.insertWidget(2,self.hint)
        self.grid_options=QWidget()
        pane=QVBoxLayout(self.grid_options)
        pane.setContentsMargins(0,0,0,0)
        l.insertWidget(4,self.grid_options)
        controls=QHBoxLayout()
        pane.addLayout(controls)
        presets=([('Coarse',grid.SLIP_COARSE),('Medium',grid.SLIP_MEDIUM),('Earlier 3H • 1.18M',grid.SLIP_DEFAULT)]
                 if self.reduced else [('Coarse',grid.COARSE),('Default',grid.DEFAULT),('Wide • 4.73M',grid.WIDE)])
        for label,values in presets:
            self.button(controls,label,lambda _,v=values:self.set_counts(v))
        self.button(controls,'Preview grid',lambda:self.guard(self.preview_grid))
        self.plan_label=self.note(pane,'')
        self.counts={}
        f=self.form(pane)
        heights=[('floor_first','Downstream floor first height [m]'),
                 ('wall_first','Upstream and ceiling first height [m]' if self.reduced else 'Other walls first height [m]')]
        if self.reduced:heights.append(('step_first','Vertical step face first height [m]'))
        for k,label in heights+[('up','Axial intervals before step'),('near','Axial intervals from 0 to 12H'),
                        ('tail','Axial intervals from 12H to 25H'),('lower','Vertical intervals below step lip'),
                        ('upper','Vertical intervals above step lip'),('span','Full-width intervals (even)')]:
            self.counts[k]=self.line(f,label,f'{self.default_grid[k]:.9g}')
            self.counts[k].textChanged.connect(self.update_plan)
        self.cap.textChanged.connect(self.update_plan)
        self.target.textChanged.connect(self.update_plan)
        self.update_mesh_controls()

    def set_counts(self,values):
        for k,v in values.items():self.counts[k].setText(f'{v:.9g}')

    def estimates(self):
        cond=self.current_conditions().get('inlet',{})
        return step.guidance(cond.get('speed',step.SPEED),self.fields['nu'].text(),self.target.text())

    def update_plan(self,*_):
        if not hasattr(self,'counts') or self._syncing:return
        try:
            d=self.estimates()
            self.hint.setText(f"Suggested first normal thickness [m]    Floor {d['floor']['first']:.6g}   •   Other walls {d['other']['first']:.6g}\n"
                f"Based on recovered flow and a centroid at ¼ height. Weaker reversed flow would give {d['reverse']['first']:.6g} m for the same target. Local y⁺ approaches zero at reattachment.")
        except (TypeError,ValueError,AttributeError):self.hint.setText('Enter positive y⁺, viscosity and inlet speed.')
        if not self.method.currentData():return
        try:
            p=grid.plan(self.grid_request())
            msg=f"{p['tets']:,} tets   •   {p['tets']//2:,} mirror pairs"
            if p['tets']>int(self.cap.text()):msg+='   •   Above the current tet limit'
            d=self.estimates()
            a=float(self.target.text())*p['floor_first']/d['floor']['first']
            b=float(self.target.text())*p['wall_first']/d['other']['first']
            if self.reduced:
                msg+=f"   •   Uniform span spacing {3/p['span']:.4g} H"
            other=f'Other walls {b:.1f}'
            if self.reduced:
                lip=float(self.target.text())*p['step_first']/d['other']['first']
                other=f'Upstream and ceiling {b:.1f}   •   Step face {lip:.1f}'
            self.plan_label.setText(msg+f'\nEstimated centroid y⁺    Recovered floor {a:.1f}   •   {other}')
        except (ValueError,KeyError,TypeError):self.plan_label.setText('Check the grid counts, first heights and target y⁺.')

    def apply_heights(self):
        d=self.estimates()
        if self.method.currentData():
            heights={k:f"{d[r]['first']:.9g}" for k,r in [('floor_first','floor'),('wall_first','other')]}
            if self.reduced:heights['step_first']=heights['wall_first']
            grid.plan(dict(self.grid_request(),**heights))
            for k,v in heights.items():self.counts[k].setText(v)
        else:
            self.require_geometry()
            for i in range(self.layer_table.rowCount()):
                name=self.layer_table.item(i,1).text()
                if self.patch_kinds().get(name)=='wall':
                    self.layer_table.item(i,4).setText(format(d['floor' if name=='floor' else 'other']['first'],'.9g'))
        self.status.setText('First heights copied. Layer switches are unchanged. Regenerate to use the new settings.')

    def grid_request(self):
        return dict(self.source_req(),**{k:v.text() for k,v in self.counts.items()})

    def preview_grid(self):
        p=grid.plan(self.grid_request())
        x,y,z=grid.axes(p)
        dialog=QDialog(self)
        dialog.setWindowTitle('Step grid • brick edges before tetrahedral splitting')
        from .readability import dialog_layout
        box=dialog_layout(dialog,1100,760)
        fig=Figure(figsize=(10,6),layout='constrained')
        canvas=FigureCanvasQTAgg(fig)
        box.addWidget(NavigationToolbar2QT(canvas,dialog))
        box.addWidget(canvas)
        a,b=fig.subplots(2,1)
        x,y,z=x/grid.H,y/grid.H,z/grid.H
        style=dict(colors='#20617b',linewidths=.55)
        a.vlines(x,np.where(x<0,1,0),5,**style)
        a.hlines(y,np.where(y<1,0,-grid.UP),grid.END,**style)
        a.set(xlabel='x / H',ylabel='y / H',title='Longitudinal plane',aspect='equal')
        b.hlines(y,z[0],z[-1],**style)
        b.vlines(z,0,5,**style)
        b.set(xlabel='z / H',ylabel='y / H',title='Downstream section',aspect='equal')
        canvas.draw()
        dialog.show()
        return dialog

    def update_mesh_controls(self,*_):
        super().update_mesh_controls()
        if not hasattr(self,'grid_options'):return
        symmetric=self.method.currentData()
        self.grid_options.setVisible(symmetric)
        self.cad_options.setVisible(not symmetric)
        self.mesher_python.parentWidget().setEnabled(not symmetric)
        self.mesh_mode_note.setText('Six tets per brick with exact reflection across the span.' if symmetric else
            'Gmsh 5 starts with one layer per physical wall and none on slip sides. Clear any layer switches to omit those surfaces. The height button preserves the switches.')
        self.update_plan()

    def scan_complete(self):
        super().scan_complete()
        if not self.method.currentData():
            for i in range(self.layer_table.rowCount()):
                name=self.layer_table.item(i,1).text()
                if name=='floor':self.layer_table.item(i,2).setText('.00762')
                if self.patch_kinds().get(name)=='wall':
                    h=step.guidance(step.SPEED,step.NU,40)['floor' if name=='floor' else 'other']['first']
                    self.layer_table.item(i,4).setText(format(h,'.9g'))
                    self.layer_table.cellWidget(i,3).setChecked(True)
        self.mesh_info.setText('Generate the mesh after reviewing the spacing.')
        self.update_plan()

    def mesh_request(self):
        if not self.method.currentData():return super().mesh_request()
        self.require_geometry()
        req=self.grid_request()
        grid.plan(req)
        return req

    def mesh_complete(self):
        super().mesh_complete()
        a=read(self.project/'mesh_report.json')
        ids=self.assignments()
        values={ids[k]:r['centroid_distance_m'][1] for k,r in a['faces'].items() if self.patch_kinds().get(ids[k])=='wall'}
        try:d=self.estimates()
        except (ValueError,TypeError):d=None
        if d:
            detail='   •   '.join(f"{k} {val*d['floor' if k=='floor' else 'other']['ut']/float(self.fields['nu'].text()):.1f}" for k,val in values.items())
            self.mesh_info.setText('Estimated y⁺ from measured median centroid distances    '+detail+'\n'+self.mesh_info.text())

    def prepare_data(self):
        d=super().prepare_data()
        d['benchmark_spec']=step.spec(self.method.currentData(),self.sides.currentData(),self.profile.currentData(),self.benchmark_id)
        return d

    def solver_command(self,cfg):
        if getattr(self,'bundled_rans',False):
            return super().solver_command(cfg)
        if cfg.get('resident_engine') in ('perf13','mpi'):return super().solver_command(cfg)
        adapter=ROOT.parent/'installers/resident/resident/run_resident.py'
        if adapter.is_file():return [str(adapter),'--solver-root',self.scan_req['solver_root']]
        return super().solver_command(cfg)

    def build_run(self):
        super().build_run()
        self.auto_faces.setChecked(False)
        row=QHBoxLayout()
        self.watch_button=self.button(row,'Live reattachment',lambda:self.watch(self.run_dir))
        self.button(row,'Compare saved step run…',self.attach_running)
        row.addStretch(1)
        self.run_layout.insertLayout(2,row)

class StepPanel(QWidget):
    def __init__(self,parent,data,folder,embedded=True):
        super().__init__(parent)
        box=QVBoxLayout(self)
        box.setContentsMargins(0,0,0,0)
        def note(s):
            w=QLabel(s)
            w.setWordWrap(True)
            box.addWidget(w)
        def fmt(v,digits=3):return '—' if v is None else f'{v:.{digits}f}'
        def pct(v):return '—' if v is None else f'{v:+.2f}%'
        r=data['estimates'][0]
        side={'slip':'Slip','zero_velocity':'No slip','wall_function':'Wall (Spalding)'}[data['benchmark']['sides']]
        note(f"3H span  •  Quasi-2D  •  Slip on both sides" if data["benchmark"]["id"]==step.SLIP_ID else f"Both sidewalls    {side}")
        note(f"Floor shear at midspan    {fmt(r['mid_H'])} H    •    {fmt(r['mid_mm'],1)} mm    •    {pct(r['error_pct'])}    |    Vogel–Eaton    6.667 H  /  254 mm")
        note(f"{data['tets']:,} tets   •   Re = {data['Re_H']:,.0f}   •   Mean floor y⁺ = {data['reported_centroid_yplus']:.1f}   •   Midspan band ±{data['midspan_half_width_H']:.3f} H")
        if data['warnings']:note('  '.join(data['warnings']))
        tabs=QTabWidget()
        box.addWidget(tabs,1)
        chart=QWidget()
        tabs.addTab(chart,'Floor shear')
        layout=QVBoxLayout(chart)
        fig=Figure(figsize=(9,3),layout='constrained')
        canvas=FigureCanvasQTAgg(fig)
        layout.addWidget(NavigationToolbar2QT(canvas,chart))
        layout.addWidget(canvas,1)
        ax=fig.subplots()
        c=data['curves']
        ax.axhline(0,color='.5',lw=.8)
        ax.axvline(step.REF,color='#963b21',ls='--',label='Experiment')
        for key,label,color in [('mid','Midspan','#106884'),('span','Full width','#ba761b')]:
            ax.plot(c['x_H'],1000*np.asarray(c['skin_friction_'+key]),label=label,color=color,lw=1.8)
            if r[key+'_H'] is not None:ax.plot(r[key+'_H'],0,'o',color=color,mfc='white',mew=2)
        ax.set(xlabel='Distance downstream, x / H',ylabel='Signed skin friction × 1,000',xlim=(0,25))
        ax.grid(alpha=.2)
        ax.legend(fontsize=9)
        t=table(['Zero crossing','Midspan / H','Midspan [mm]','Error','Span / H','Span [mm]','Error'])
        t.verticalHeader().hide()
        t.setRowCount(3)
        for i,(name,row) in enumerate(zip(('Model shear','Centroid velocity','Wall velocity'),data['estimates'])):
            vals=[name,fmt(row['mid_H']),fmt(row['mid_mm'],1),pct(row['error_pct']),fmt(row['span_H']),fmt(row['span_mm'],1),pct(row['span_error_pct'])]
            for j,v in enumerate(vals):t.setItem(i,j,cell(v,False))
        t.setFixedHeight(t.horizontalHeader().height()+3*t.verticalHeader().defaultSectionSize()+24)
        layout.addWidget(t)
        walls=QWidget()
        tabs.addTab(walls,'Wall y⁺')
        layout=QVBoxLayout(walls)
        note2=QLabel(f"Maximum sidewall nodal speed {data['side_max_m_s']:.4g} m/s. The wall-model y⁺ uses the adjacent tet centroid. The mean is area weighted.")
        note2.setWordWrap(True)
        layout.addWidget(note2)
        wt=table(['Patch','Mean y⁺','Min','Max','Area in 30–300','Median distance [mm]'])
        wt.setRowCount(len(data['wall_stats']))
        for i,s in enumerate(data['wall_stats']):
            vals=[s['wall'],fmt(s['mean_yplus'],1),fmt(s['min_yplus'],1),fmt(s['max_yplus'],1),fmt(s['area_yplus_30_300_pct'],1)+'%',fmt(s['centroid_median_mm'])]
            for j,v in enumerate(vals):wt.setItem(i,j,cell(v,False))
        layout.addWidget(wt)
        if data.get('viewed_history'):
            from .step_comparison import figure
            page=QWidget()
            comparison=QVBoxLayout(page)
            comparison.setContentsMargins(2,2,2,2)
            canvas=FigureCanvasQTAgg(figure(data))
            comparison.addWidget(NavigationToolbar2QT(canvas,page))
            comparison.addWidget(canvas,1)
            tabs.addTab(page,'Reattachment error')
        button=QPushButton('Open comparison plot, tables and floor profiles')
        button.clicked.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))))
        box.addWidget(button)
