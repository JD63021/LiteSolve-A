# SPDX-License-Identifier: GPL-3.0-or-later
"""Custom steady RANS cases for the native Stepwise and Expert workspaces."""
from pathlib import Path
import sys

from PySide6.QtWidgets import QHBoxLayout

from .unified_benchmark import inlet_defaults
from .unified_benchmark_gui import BenchmarkBase
from .unified_core import integer, read
from .unified_gui import NAMES, ROOT, combo


class GeneralWorkspace(BenchmarkBase):
    # Reuse the native solver panel, pressure controls and case editor without
    # any benchmark presets, reference profiles or geometry-specific reports.
    benchmark_id=None
    general_rans=True

    def __init__(self,parent,expert=False):
        super().__init__(parent,expert=expert)
        self.physics.setCurrentIndex(self.physics.findData('rans'))
        self.physics.setEnabled(False)
        self.scheme.setEnabled(False)
        self._mpi_form.setRowVisible(self.smoother,False)
        for k,v in dict(nu='1.460735e-5',density='1.225',outer=2000,outer_tol=.001,
                        global_tol=.01,report=10,vtu=100,threads=self.mpi_cores.value()).items():
            self.fields[k].setText(str(v))
        self.patch_note.setText(
            'Select faces in the table or 3D view and assign a group name. Set each group’s type below. '
            'Inlet speeds are inward along local normals. Use the same k and ω for all inlets, '
            'zero traction on every outlet and at least one wall.')
        self.face_table.setMinimumHeight(160)
        self.bc_table.setMinimumHeight(155)
        self.edit_case.setMinimumHeight(240)
        self.remesh_button.hide()
        self.bulk_h.setText('0.0148')
        self.bulk_first.setText('0.007')
        self.bulk_ratio.setText('1.2')
        self.box_lo.setText('-0.022,-0.022,1.778')
        self.box_hi.setText('0.022,0.022,2.667')
        self.box_h.setText('0.00889')
        self.cap.setText(self.import_cap.text())
        self.cap.textChanged.connect(self.import_cap.setText)
        self.import_cap.textChanged.connect(self.cap.setText)
        self.status.setText('Select a geometry source and scan it to begin.')
        if expert:
            self.pages.setUsesScrollButtons(True)

    def build_geometry(self):
        layout=self.page(NAMES[0],True)
        self.note(layout,'Generate a cylinder, open one closed STEP or BREP fluid solid, or load a named mesh. '
                         'Use metres for dimensions. For a mesh in millimetres, enter 0.001 as the scale.')
        form=self.form(layout)
        self.source=combo([('Gmsh cylinder','cylinder'),('STEP / BREP fluid solid','cad'),
                           ('Named MSH / NPZ mesh','import')])
        form.addRow('Geometry source',self.source)
        self.geom_path=self.path(form,'Geometry / mesh file','',False,
                                 'Geometry or mesh (*.step *.stp *.brep *.msh *.npz)')
        self.diameter=self.line(form,'Cylinder diameter [m]',.0889)
        self.length=self.line(form,'Cylinder length [m]',4.445)
        self.scale=self.line(form,'Mesh coordinate scale to metres',1.)
        self.import_cap=self.line(form,'Maximum tetrahedra',5000000)
        self.solver_root=self.path(form,'Bundled solvers',str(ROOT),True)
        self.solver_python=self.path(form,'Solver Python',sys.executable)
        self.mesher_python=self.path(form,'Gmsh / mesher Python',sys.executable)
        default=Path.home()/'Downloads/LiteSolve-A_Unified_results'
        self.output_root=self.path(form,'Project parent folder',self.settings.value('output_root',str(default)),True)
        row=QHBoxLayout()
        layout.addLayout(row)
        self.button(row,'Scan geometry / load mesh',lambda:self.guard(self.scan))
        self.button(row,'Stop active job',self.stop)
        self.geometry_info=self.note(layout,'No geometry loaded.')
        self.source.currentIndexChanged.connect(self.source_changed)
        self.source_changed()
        layout.addStretch(1)

    def source_changed(self,*_):
        kind=self.source.currentData()
        self.diameter.setEnabled(kind=='cylinder')
        self.length.setEnabled(kind=='cylinder')
        self.geom_path.parentWidget().setEnabled(kind!='cylinder')
        self.scale.setEnabled(kind=='import')
        if hasattr(self,'layer_table'):
            self.update_mesh_controls()

    def source_req(self):
        integer(self.cap.text(),'Maximum tetrahedra',1,10000000)
        return super().source_req()

    def default_bc(self,typ,b=None):
        if not b and self.meta and self.meta['source']=='cylinder':
            # A starting point only. The boundary table owns the actual speeds.
            b=inlet_defaults(self.scan_req['diameter'],1.460735e-5,100000.)
        return super().default_bc(typ,b)

    def scan_complete(self):
        super().scan_complete()
        if self.meta['source']=='cylinder':
            self.geometry_info.setText(self.geometry_info.text()+'\nSet the inlet speed in Boundary patches. '
                'Review shows the Reynolds number calculated from the prepared speed, viscosity and diameter.')

    def update_mesh_controls(self):
        super().update_mesh_controls()
        imported=self.source.currentData()=='import'
        self.cad_options.setVisible(not imported)
        self.generate_button.setEnabled(not imported)
        if imported:
            self.mesh_mode_note.setText('An imported mesh is fixed. Loading it in Geometry also checks its boundary coverage.')
        elif not self.meta or self.meta['source']!=self.source.currentData():
            self.mesh_mode_note.setText('Scan the selected geometry before editing mesh sizes and wall layers.')

    def get_settings(self):
        return dict(super().get_settings(),case_kind='general_rans')

    def prepare_complete(self):
        super().prepare_complete()
        report=read(self.project/'boundary_report.json')
        lines=[]
        for name,port in report['inlets'].items():
            speed=port['bulk_speed_m_s']
            line=f"{name}   {port['area_m2']:.6g} m²   {speed:.6g} m/s   {port['inward_m3_s']:.6g} m³/s inward"
            if self.scan_req['source']=='cylinder':
                re=speed*self.scan_req['diameter']/self.prepared_cfg['nu']
                line+=f'   Re {re:,.6g}'
            lines.append(line)
        self.review_info.setText('Prepared '+str(self.project/'model.case')+'\n'+'\n'.join(lines))
