# SPDX-License-Identifier: GPL-3.0-only
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QCheckBox,QPushButton,QFileDialog
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT
from .adaptive_view_data import solution_files
from .adaptive_compare import read_endcaps,draw_comparison

class EndcapComparison(QWidget):
    open_requested=Signal(int)
    def __init__(self, parent=None):
        super().__init__(parent);self.entries=[];self.signature=None;self.rows=[];self.starts=[];self.density=1.0
        l=QVBoxLayout(self);bar=QHBoxLayout();l.addLayout(bar)
        bar.addWidget(QLabel('Cross-section'));self.end=QComboBox();self.end.addItems(['Outlet','Inlet']);bar.addWidget(self.end)
        bar.addWidget(QLabel('Field'));self.field=QComboBox();bar.addWidget(self.field,1)
        self.edges=QCheckBox('Mesh edges');self.edges.setChecked(True);bar.addWidget(self.edges)
        save=QPushButton('Save PNG');bar.addWidget(save);save.clicked.connect(self.save_png)
        pv=QHBoxLayout();l.addLayout(pv);pv.addWidget(QLabel('Compare group'));self.group=QComboBox();pv.addWidget(self.group,1);self.group.currentIndexChanged.connect(self.load_group);pv.addWidget(QLabel('ParaView solution'));self.pv_choice=QComboBox();pv.addWidget(self.pv_choice,1);self.pv_open=QPushButton('Open in ParaView');self.pv_open.setEnabled(False);pv.addWidget(self.pv_open);self.pv_open.clicked.connect(lambda:self.open_requested.emit(self.pv_choice.currentIndex()))
        self.fig=Figure(figsize=(11,5),layout='constrained');self.canvas=FigureCanvasQTAgg(self.fig);l.addWidget(NavigationToolbar2QT(self.canvas,self));l.addWidget(self.canvas,1)
        self.note=QLabel('Complete the bulk refinement study to compare the end faces.');self.note.setWordWrap(True);l.addWidget(self.note)
        self.end.currentTextChanged.connect(self.redraw);self.field.currentTextChanged.connect(self.redraw);self.edges.toggled.connect(self.redraw)
    def load_rows(self,rows,density):
        sig=tuple((r['solution'],r['cycle'],r['tets']) for r in rows)+(density,)
        if sig==self.signature:return
        self.rows=list(rows);self.density=density;self.signature=sig
        self.group.blockSignals(True);self.group.clear()
        # Overlap adjacent groups by one mesh so transitions can be compared.
        self.starts=list(range(0,max(1,len(rows)-1),2)) if rows else []
        for i in self.starts:self.group.addItem(f'{rows[i]["cycle"]} – {rows[min(i+2,len(rows)-1)]["cycle"]}')
        self.group.setCurrentIndex(max(0,len(self.starts)-1));self.group.blockSignals(False)
        self.pv_choice.clear();self.pv_choice.addItems([f"{r['cycle']} | {r['tets']:,} tets" for r in rows]);self.pv_choice.setCurrentIndex(len(rows)-1);self.pv_open.setEnabled(bool(rows))
        self.load_group(self.group.currentIndex())
    def load_group(self,index):
        from pathlib import Path
        import json
        if not 0<=index<len(self.starts):return
        rows=self.rows[self.starts[index]:self.starts[index]+3];density=self.density
        entries=[]
        try:
            for r in rows:
                p,_=solution_files(r['solution']);case=Path(r['solution']).parent/'pipe.case';rho=float(json.loads(case.read_text()).get('density',density)) if case.is_file() else density
                entries.append(dict(row=r,caps=read_endcaps(p,rho)))
        except Exception as e:
            self.entries=[];self.fig.clear();self.canvas.draw_idle();self.note.setText('Cannot load group: '+str(e));return
        common=set.intersection(*(set(e['caps'][k]['fields']) for e in entries for k in ('Inlet','Outlet'))) if entries else set()
        old=self.field.currentText();self.field.blockSignals(True);self.field.clear();self.field.addItems([x for x in ('speed_m_s','p_Pa','k','tau','omega','nut','p_kinematic','p') if x in common]+['Mesh only']);self.field.setCurrentText(old if old in common or old=='Mesh only' else ('speed_m_s' if 'speed_m_s' in common else 'Mesh only'));self.field.blockSignals(False)
        self.entries=entries;self.redraw()
    def clear(self):
        self.entries=[];self.signature=None;self.rows=[];self.starts=[];self.group.clear();self.pv_choice.clear();self.pv_open.setEnabled(False);self.fig.clear();self.canvas.draw_idle();self.note.setText('Complete the bulk refinement study to compare the end faces.')
    def redraw(self,*_):
        if not self.entries:return
        try:
            draw_comparison(self.fig,self.entries,self.end.currentText(),self.field.currentText(),self.edges.isChecked());self.canvas.draw_idle();self.note.setText('Up to three adjacent historical results per group, common scale within group. Actual boundary triangles from saved VTUs; DCC-corrected speed when available. Inlet plug velocity is prescribed; outlet is usually more informative.')
        except Exception as e:self.note.setText('Comparison error: '+str(e))
    def save_png(self):
        if not self.entries:return
        p,_=QFileDialog.getSaveFileName(self,'Save cross-section comparison','mesh_comparison.png','PNG (*.png)')
        if p:self.fig.savefig(p,dpi=180)
