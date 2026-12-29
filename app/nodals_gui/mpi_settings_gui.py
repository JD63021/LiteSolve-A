# SPDX-License-Identifier: GPL-3.0-or-later
"""Editable, case-local MPI settings. Only OK commits a dialog's changes."""
from copy import deepcopy

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox,QComboBox,QDialog,QDialogButtonBox,QFormLayout,
    QGridLayout,QHBoxLayout,QLabel,QLineEdit,QMessageBox,QPushButton,QScrollArea,
    QSpinBox,QTabWidget,QVBoxLayout,QWidget)

from cpu_mpi.mpi_controls import MAX_COUNT, defaults, validated_options


def note(text):
    label=QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    return label


class NumericalDialog(QDialog):
    def __init__(self,values,parent=None):
        super().__init__(parent)
        self.setWindowTitle('CPU MPI SIMPLE settings')
        self.fields={}
        self.levels=[]
        self.tabs=QTabWidget()
        body=QVBoxLayout(self)
        body.addWidget(self.tabs)
        first=self.page('Sweeps and PCG')
        first.addRow(note('Local forward Gauss–Seidel sweeps per outer iteration'))
        self.count(first,'momentum_sweeps','Momentum')
        self.count(first,'k_sweeps','Turbulent kinetic energy k')
        self.count(first,'tau_sweeps','Turbulent time scale τ')
        self.count(first,'momentum_refresh_every','Refresh interior momentum every')
        self.fields['momentum_refresh_every'].setSuffix(' iterations')

        first.addRow(note('Pressure PCG with one AMG V-cycle per iteration'))
        self.number(first,'pressure_rtol','Relative tolerance (RTOL)')
        self.number(first,'pressure_atol','Absolute tolerance (ATOL)')
        self.count(first,'pressure_maxiter','Maximum PCG iterations')
        first.addRow(note('Stop when the true pressure residual norm is at most max(ATOL, RTOL × initial norm). Set either tolerance to 0 to use the other alone. Scientific notation is accepted.'))

        amg=self.page('AMG')
        self.count(amg,'amg_sweeps','Default sweeps per pass')
        amg.addRow(note('One pass precedes the coarse correction and one follows it. Use the Level sweeps tab to override individual levels.'))
        self.number(amg,'amg_l1_omega','L1 Jacobi damping')
        self.count(amg,'amg_interp_max','Max interpolation entries per row',4)
        self.count(amg,'amg_rebuild_every','Refresh coarse matrices every')
        self.fields['amg_rebuild_every'].setSuffix(' iterations')
        self.fields['pressure_mode']=precision=QComboBox()
        precision.addItem('Mixed (FP32 V-cycle)','mixed')
        precision.addItem('Double (FP64 V-cycle)','schur')
        amg.addRow('AMG precision',precision)
        amg.addRow(note('PCG and the true residual check always use double precision.'))
        for key,label in [('amg_refresh_fine','Refresh the fine matrix on every iteration'),
                          ('pressure_profile','Report pressure timings by level')]:
            self.fields[key]=box=QCheckBox(label)
            amg.addRow(box)

        per=self.page('Level sweeps')
        per.addRow(note('L0 is the finest level. Each override sets both pre- and post-sweeps. Default uses the count on the AMG tab. The coarsest level uses a direct solve.'))
        per.addRow(note('The run log shows which levels the mesh needs. Unused overrides stay in the case for larger meshes.'))
        self.level_grid=QGridLayout()
        self.level_grid.setHorizontalSpacing(18)
        self.level_grid.setVerticalSpacing(10)
        for col in (1,3):self.level_grid.setColumnStretch(col,1)
        per.addRow(self.level_grid)
        actions=QHBoxLayout()
        actions.setSpacing(12)
        more=QPushButton('Add level')
        more.clicked.connect(lambda:self.add_level(True))
        clear=QPushButton('Clear overrides')
        clear.clicked.connect(self.clear_levels)
        actions.addWidget(more)
        actions.addWidget(clear)
        per.addRow(actions)

        action=QDialogButtonBox.StandardButton
        buttons=QDialogButtonBox(action.Ok|action.Cancel|action.RestoreDefaults)
        buttons.layout().setSpacing(8)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(action.RestoreDefaults).clicked.connect(lambda:self.load(defaults()))
        body.addWidget(buttons)
        self.load(values)
        area=self.screen().availableGeometry()
        self.resize(min(880,int(.93*area.width())),min(710,int(.9*area.height())))

    def page(self,title):
        panel=QWidget()
        form=QFormLayout(panel)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(12)
        form.setContentsMargins(16,16,16,16)
        scroll=QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        self.tabs.addTab(scroll,title)
        return form

    def count(self,form,key,label,maximum=MAX_COUNT):
        self.fields[key]=item=QSpinBox()
        item.setRange(1,maximum)
        form.addRow(label,item)

    def number(self,form,key,label):
        self.fields[key]=item=QLineEdit()
        item.setAccessibleName(label)
        form.addRow(label,item)

    def add_level(self,focus=False):
        i=len(self.levels)
        box=QSpinBox()
        box.setRange(0,MAX_COUNT)
        box.setSpecialValueText('Default')
        box.setAccessibleName(f'AMG level {i} sweeps')
        label=QLabel(f'L{i}')
        label.setBuddy(box)
        col=2*(i%2)
        self.level_grid.addWidget(label,i//2,col)
        self.level_grid.addWidget(box,i//2,col+1)
        self.levels.append(box)
        if focus:
            box.setFocus()

    def clear_levels(self):
        for box in self.levels:
            box.setValue(0)

    def load(self,values):
        cfg=validated_options(values)
        for key,item in self.fields.items():
            v=cfg[key]
            if isinstance(item,QSpinBox):item.setValue(v)
            elif isinstance(item,QCheckBox):item.setChecked(v)
            elif isinstance(item,QComboBox):item.setCurrentIndex(item.findData(v))
            else:item.setText(str(v))
        levels=cfg['amg_level_sweeps']
        while len(self.levels)<max(8,len(levels)):self.add_level()
        self.clear_levels()
        for box,count in zip(self.levels,levels):box.setValue(count or 0)

    def values(self):
        cfg={}
        for key,item in self.fields.items():
            if isinstance(item,QSpinBox):cfg[key]=item.value()
            elif isinstance(item,QCheckBox):cfg[key]=item.isChecked()
            elif isinstance(item,QComboBox):cfg[key]=item.currentData()
            else:
                try:cfg[key]=float(item.text().strip())
                except ValueError:
                    self.tabs.setCurrentIndex(1 if key=='amg_l1_omega' else 0)
                    item.setFocus()
                    raise ValueError(f'Enter a number for {item.accessibleName()}.') from None
        levels=[box.value() or None for box in self.levels]
        while levels and levels[-1] is None:levels.pop()
        cfg['amg_level_sweeps']=levels
        return validated_options(cfg)

    def accept(self):
        try:self.values()
        except ValueError as exc:
            QMessageBox.warning(self,'Check MPI settings',str(exc))
            return
        super().accept()


class NumericalPanel(QWidget):
    changed=Signal()

    def __init__(self):
        super().__init__()
        column=QVBoxLayout(self)
        column.setContentsMargins(0,0,0,0)
        self.button=QPushButton('Edit sweeps, PCG and AMG…')
        self.button.clicked.connect(self.edit)
        self.summary=note('')
        column.addWidget(self.button)
        column.addWidget(self.summary)
        self._values=None
        self.set_options(defaults())

    def options(self):
        return deepcopy(self._values)

    def set_options(self,options):
        c=validated_options(options)
        if c==self._values:return
        self._values=deepcopy(c)
        levels=', '.join(f'L{i}={v}' for i,v in enumerate(c['amg_level_sweeps']) if v is not None)
        precision='mixed' if c['pressure_mode']=='mixed' else 'double'
        self.summary.setText(
            f"Momentum / k / τ sweeps  {c['momentum_sweeps']} / {c['k_sweeps']} / {c['tau_sweeps']}   •   "
            f"PCG RTOL {c['pressure_rtol']:g}, ATOL {c['pressure_atol']:g}, cap {c['pressure_maxiter']}\n"
            f"AMG {precision}   •   {c['amg_sweeps']} pre and {c['amg_sweeps']} post by default"
            +('   •   '+levels if levels else ''))
        self.changed.emit()

    def edit(self):
        dialog=NumericalDialog(self._values,self)
        if dialog.exec()==QDialog.DialogCode.Accepted:
            self.set_options(dialog.values())
        dialog.deleteLater()
