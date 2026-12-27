# SPDX-License-Identifier: GPL-3.0-or-later
from PySide6.QtCore import QSettings,Qt
from PySide6.QtWidgets import QApplication,QWidget,QVBoxLayout,QHBoxLayout,QScrollArea,QStackedWidget,QPushButton,QLabel,QComboBox,QMessageBox
from .readability import apply_font

class ModeWorkspace(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent);self.settings=QSettings('MathBridge','LiteSolve-A-Unified');self.workspaces={};v=QVBoxLayout(self);row=QHBoxLayout();v.addLayout(row);self.home_btn=QPushButton('← Workflow selection');self.home_btn.clicked.connect(self.home);row.addWidget(self.home_btn);row.addStretch();row.addWidget(QLabel('Text size [pt]'));self.size=QComboBox();self.size.addItems(['13','15','17','19','21','23','25']);self.size.setCurrentText(str(self.settings.value('ui_font_pt',17)));row.addWidget(self.size);self.stack=QStackedWidget();v.addWidget(self.stack,1)
        panel=QWidget();scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(panel);l=QVBoxLayout(panel);l.setContentsMargins(35,35,35,35);l.addStretch(1);title=QLabel('LiteSolve-A');title.setAlignment(Qt.AlignmentFlag.AlignCenter);title.setProperty('font_scale',2.);l.addWidget(title);sub=QLabel('NodalS-lite  •  Generalized CFD');sub.setAlignment(Qt.AlignmentFlag.AlignCenter);l.addWidget(sub)
        for mode,title,desc in [('guided','Stepwise / Guided','Geometry → physics → boundary groups → mesh → review → solve.'),('expert','Expert','All validated steady and transient solver options in editable tabs.'),('benchmarking','Benchmarking','50D turbulent pipe: y+ mesh guidance, resident RANS and section-by-section Moody errors.'),('adaptive','Adaptive','Retained original wall-layer and bulk-refinement workspace. Unified adaptation comes later.')]:
            b=QPushButton(title);b.setMinimumHeight(65);b.setProperty('font_scale',1.15);b.clicked.connect(lambda _,m=mode:self.open_mode(m));l.addWidget(b);w=QLabel(desc);w.setWordWrap(True);w.setAlignment(Qt.AlignmentFlag.AlignCenter);l.addWidget(w);l.addSpacing(12)
        l.addStretch(2);self.stack.addWidget(scroll);self.size.currentTextChanged.connect(self.change_size);self.change_size(self.size.currentText());self.home()
    def change_size(self,text):
        try:size=int(text)
        except ValueError:size=17
        self.settings.setValue('ui_font_pt',size);apply_font(QApplication.instance(),self,size)
    def busy(self):return any(w.busy() for w in self.workspaces.values())
    def home(self):
        if self.busy():QMessageBox.information(self,'Job active','Stop or finish the current job before switching workflows.');return
        self.stack.setCurrentIndex(0);self.home_btn.hide()
    def open_mode(self,mode):
        if self.busy():return
        try:
            if mode not in self.workspaces:
                if mode=='adaptive':
                    from .adaptive_gui import AdaptiveWorkspace
                    w=AdaptiveWorkspace(self)
                elif mode=='benchmarking':
                    from .unified_benchmark_gui import BenchmarkWorkspace
                    w=BenchmarkWorkspace(self)
                else:
                    from .unified_gui import UnifiedWorkspace
                    w=UnifiedWorkspace(self,expert=mode=='expert')
                self.workspaces[mode]=w;self.stack.addWidget(w)
            self.stack.setCurrentWidget(self.workspaces[mode]);self.home_btn.show();self.change_size(self.size.currentText())
        except Exception as e:
            import traceback;traceback.print_exc();QMessageBox.critical(self,'Workflow could not open',str(e))
    def closeEvent(self,event):
        if self.busy():QMessageBox.warning(self,'Job active','Stop or finish the current job before closing.');event.ignore()
        else:event.accept()
