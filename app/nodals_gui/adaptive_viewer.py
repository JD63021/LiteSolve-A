# SPDX-License-Identifier: GPL-3.0-only
"""Native NodalS Results widget with a DCC-aware exterior surface."""
from .workspace import Results
from .adaptive_view_data import load_result
from .vtk_data import scalar_names
from PySide6.QtCore import QTimer

class AdaptiveResults(Results):
    def __init__(self):
        super().__init__(controls='mesh')
        # Keep native viewer, field and slice controls. No nested ParaView host.
        self.field.show();self.cut.show();self.axis.show();self.fraction.show()
        self.edges.setChecked(True);self.outer=None
    def load_cycle(self,path,density):
        full,outer=load_result(path,density)
        old=self.field.currentText()
        self.grid=None;self.initialize();self.grid=full;self.outer=outer;self.loaded_path=path;self.loaded_density=density
        self.field.blockSignals(True);self.field.clear();self.field.addItems(scalar_names(full)+['Mesh only']);self.field.setCurrentText(old if old in [self.field.itemText(i) for i in range(self.field.count())] else 'speed_m_s');self.field.blockSignals(False)
        self.cut.blockSignals(True);self.cut.setChecked(False);self.cut.blockSignals(False)
        # Render once the native Qt surface has been mapped.
        QTimer.singleShot(100,self.first_render);self.note.setText(f'{path.name} | {full.GetNumberOfCells():,} tetrahedra | {outer.GetNumberOfCells():,} exterior triangles | DCC-aware surface')
    def first_render(self):
        if self.grid is None or not self.isVisible():return
        camera=self.renderer.GetActiveCamera();camera.SetPosition(1,1,.2);camera.SetFocalPoint(0,0,0);camera.SetViewUp(0,1,0)
        self.render();self.reset()
    def render(self,*_):
        if self.grid is None or self.view is None or not self.isVisible():return
        full=self.grid
        # Reuse existing renderer and slice tools. Mesh only uses scalar-off mode.
        mesh_only=self.field.currentText()=='Mesh only'
        if not self.cut.isChecked() and self.outer is not None:self.grid=self.outer
        try:
            if mesh_only:
                self.field.blockSignals(True);self.field.setCurrentIndex(-1)
            super().render()
        finally:
            if mesh_only:self.field.setCurrentText('Mesh only');self.field.blockSignals(False)
            self.grid=full
