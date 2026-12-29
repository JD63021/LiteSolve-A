# SPDX-License-Identifier: GPL-3.0-or-later
"""Qt view of a persisted surface integration report, independent of the solver."""
import csv
from pathlib import Path
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QTableWidget,QTableWidgetItem,QHeaderView,QAbstractItemView,QPushButton,QFileDialog,QMessageBox)
from PySide6.QtCore import Qt,QUrl
from PySide6.QtGui import QDesktopServices
from .unified_surface import combine

class FaceResults(QDialog):
    def __init__(self,parent,report):
        super().__init__(parent);self.setWindowTitle('LiteSolve-A | Surface integration');self.d=report;self.rows=[]
        from .readability import dialog_layout
        l=dialog_layout(self,1200,780)
        status='Converged' if report['converged'] else 'Last saved checkpoint (not converged)';t=report['time_s'];self.header=QLabel(f"{status} • checkpoint {report['checkpoint_step']}"+(f' • time {t:g} s' if t is not None else '')+'\n'+report['surface_note']);self.header.setWordWrap(True);l.addWidget(self.header)
        controls=QHBoxLayout();l.addLayout(controls);controls.addWidget(QLabel('Surfaces'));self.scope=QComboBox();self.scope.addItem('BC groups','groups');self.scope.addItem('Individual geometry faces','faces');controls.addWidget(self.scope,1)
        controls.addWidget(QLabel('Traction method'));self.method=QComboBox()
        for label,key in [('Direct (wall-model shear on RANS walls)','direct_force_N'),('Weak reaction recovery (estimated)','reaction_force_N'),('Resolved stress only','resolved_force_N'),('Pressure force only','pressure_force_N')]:self.method.addItem(label,key)
        controls.addWidget(self.method,2);self.quantity=QComboBox();self.quantity.addItem('Integrated force [N]',False);self.quantity.addItem('Mean traction [Pa]',True);controls.addWidget(self.quantity,1)
        self.table=QTableWidget();self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows);self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection);self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers);self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents);self.table.verticalHeader().setDefaultSectionSize(45);l.addWidget(self.table,1)
        row=QHBoxLayout();l.addLayout(row)
        for label,fn in [('Select all',self.table.selectAll),('Clear selection',self.table.clearSelection),('Save selected CSV',self.save_selected),('Open all CSV results',self.open_csv),('Close',self.accept)]:
            b=QPushButton(label);b.clicked.connect(fn);row.addWidget(b)
        self.summary=QLabel();self.summary.setWordWrap(True);l.addWidget(self.summary);self.note=QLabel();self.note.setWordWrap(True);l.addWidget(self.note)
        self.scope.currentIndexChanged.connect(self.fill);self.method.currentIndexChanged.connect(self.fill);self.quantity.currentIndexChanged.connect(self.fill);self.table.itemSelectionChanged.connect(self.selection);self.fill()
    def fill(self,*_):
        self.rows=self.d[self.scope.currentData()];method=self.method.currentData();mean=self.quantity.currentData();unit='Pa' if mean else 'N';prefix='t' if mean else 'F'
        self.table.blockSignals(True);self.table.setColumnCount(8);self.table.setHorizontalHeaderLabels(['Surface','BC group','Area [m²]','Mean pressure [Pa]','∫p dA [Pa m²]',*[f'{prefix}{x} [{unit}]' for x in 'xyz']]);self.table.setRowCount(len(self.rows))
        for i,r in enumerate(self.rows):
            v=[r['name'],r['group'],r['area_m2'],r['pressure_mean_Pa'],r['pressure_integral_Pa_m2'],*[x/r['area_m2'] if mean else x for x in r[method]]]
            for j,x in enumerate(v):
                item=QTableWidgetItem(str(x) if isinstance(x,str) else f'{x:.8g}');self.table.setItem(i,j,item)
        self.table.blockSignals(False);self.table.clearSelection()
        if len(self.rows):self.table.selectRow(0)
        self.note.setText(self.d['sign']+' '+self.d['pressure_note']+'\n'+(self.d['reaction_note'] if method=='reaction_force_N' else ('Resolved stress only does not represent the applied wall-model shear.' if method=='resolved_force_N' else 'Direct total traction uses modeled tangential shear on wall-function patches.')));self.selection()
    def selected(self):return [self.rows[i] for i in sorted({q.row() for q in self.table.selectedIndexes()})]
    def selection(self,*_):
        r=self.selected()
        if not r:self.summary.setText('Select one or more rows (Ctrl/Shift) to integrate their union.');return
        d=combine(r,self.method.currentData());fmt=lambda x:'  '.join(f'{a}={b:.8g}' for a,b in zip('XYZ',x));self.summary.setText(f"Selected {len(r)} surfaces • area {d['area_m2']:.8g} m² • mean pressure {d['pressure_mean_Pa']:.8g} Pa • ∫p dA {d['pressure_integral_Pa_m2']:.8g} Pa m²\nIntegrated force [N]: {fmt(d['force_N'])}\nMean traction [Pa]: {fmt(d['mean_traction_Pa'])}")
    def save_selected(self):
        r=self.selected()
        if not r:QMessageBox.warning(self,'Surface integration','Select at least one surface.');return
        fn=QFileDialog.getSaveFileName(self,'Save selected surfaces',str(Path(self.d['run'])/'selected_surfaces.csv'),'CSV (*.csv)')[0]
        if not fn:return
        method=self.method.currentData()
        with open(fn,'w',newline='') as f:
            w=csv.writer(f);w.writerow(['surface','group','method','area_m2','pressure_mean_Pa','pressure_integral_Pa_m2','Fx_N','Fy_N','Fz_N','tx_Pa','ty_Pa','tz_Pa'])
            for row in r:
                v=row[method];a=row['area_m2'];w.writerow([row['name'],row['group'],method,a,row['pressure_mean_Pa'],row['pressure_integral_Pa_m2'],*v,*[x/a for x in v]])
            d=combine(r,method);w.writerow(['TOTAL','',method,d['area_m2'],d['pressure_mean_Pa'],d['pressure_integral_Pa_m2'],*d['force_N'],*d['mean_traction_Pa']])
    def open_csv(self):QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.d['run'])/'surface_integrals.csv')))
