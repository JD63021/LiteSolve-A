"""Start screen: the new guided workflow or the retained full workspace."""
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (QApplication, QComboBox, QHBoxLayout, QLabel, QMessageBox,
                               QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget)
from .readability import apply_font


class ModeWorkspace(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = QSettings('MathBridge', 'LiteSolve-A')
        self.guided = self.expert = self.adaptive = None
        outer = QVBoxLayout(self)
        header = QHBoxLayout()
        outer.addLayout(header)
        self.home_btn = QPushButton('← Workflow selection')
        self.home_btn.clicked.connect(self.home)
        header.addWidget(self.home_btn)
        header.addStretch()
        header.addWidget(QLabel('Text size [pt]'))
        self.size = QComboBox()
        self.size.addItems(['11', '13', '15', '17', '19', '21', '23', '25'])
        self.size.setCurrentText(str(self.settings.value('ui_font_pt', 17)))
        header.addWidget(self.size)
        self.stack = QStackedWidget()
        outer.addWidget(self.stack, 1)
        panel = QWidget()
        scroll = QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(panel);scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        v = QVBoxLayout(panel)
        v.setContentsMargins(28, 24, 28, 24)
        v.addStretch(1)
        title = QLabel('LiteSolve-A · Adaptive Simulation')
        title.setStyleSheet('color: #2478ad;')
        title.setProperty('font_scale', 1.9)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(title)
        sub = QLabel('How would you like to work?')
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(sub)
        v.addSpacing(24)
        choices = QWidget()
        choices.setMaximumWidth(1100)
        choices.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Preferred)
        c = QVBoxLayout(choices)
        c.setSpacing(14)
        for name, desc, cb in [
            ('Adaptive Simulation', 'Automatic wall-layer adaptation and frozen-wall bulk refinement (pipe M1).', self.open_adaptive),
            ('Guided Workflow', 'Single-fluid CPU or GPU simulation, one step at a time.', self.open_guided),
            ('Expert Workspace', 'Full interface, editable cases and GPU CHT.', self.open_expert)
        ]:
            b = QPushButton(name)
            b.setMinimumHeight(62)
            b.setStyleSheet('QPushButton {padding: 12px; border: 1px solid #7b9fb5; border-radius: 8px; text-align: center;} QPushButton:hover {background: #dcebf5; color: #143b55;}')
            b.setProperty('font_scale',1.15)
            b.clicked.connect(cb)
            c.addWidget(b)
            d = QLabel(desc)
            d.setWordWrap(True)
            d.setAlignment(Qt.AlignmentFlag.AlignCenter)
            d.setSizePolicy(QSizePolicy.Policy.Preferred,QSizePolicy.Policy.MinimumExpanding)
            d.setProperty('description_lines',2)
            c.addWidget(d)
            c.addSpacing(10)
        centered=QHBoxLayout();centered.addStretch(1);centered.addWidget(choices,5);centered.addStretch(1);v.addLayout(centered)
        v.addStretch(2)
        self.stack.addWidget(scroll)
        self.size.currentTextChanged.connect(self.change_size)
        self.change_size(self.size.currentText())
        self.home()

    def change_size(self, value):
        try:
            size = int(value)
        except ValueError:
            size = 13
        self.settings.setValue('ui_font_pt', size)
        apply_font(QApplication.instance(), self, size)
        for w in self.findChildren(QLabel):
            if w.property('description_lines'):
                w.setMinimumHeight(int(w.fontMetrics().lineSpacing()*w.property('description_lines')+8))
        if self.expert and self.expert.font_size.currentText() != str(size):
            self.expert.font_size.blockSignals(True)
            self.expert.font_size.setCurrentText(str(size))
            self.expert.font_size.blockSignals(False)

    def busy(self):
        return any(w is not None and w.busy() for w in (self.guided, self.expert, self.adaptive))

    def home(self):
        if self.busy():
            QMessageBox.information(self, 'Simulation active', 'Wait for preprocessing, or stop the guided simulation before changing workflows.')
            return
        self.stack.setCurrentIndex(0)
        self.home_btn.hide()

    def open_adaptive(self):
        if self.adaptive is None:
            try:
                from .adaptive_gui import AdaptiveWorkspace
                self.adaptive = AdaptiveWorkspace(self)
                self.stack.addWidget(self.adaptive)
            except Exception as e:
                QMessageBox.critical(self, 'Adaptive workflow could not open', str(e));return
        self.open_mode(self.adaptive)

    def open_guided(self):
        if self.guided is None:
            try:
                from .guided import GuidedWorkspace
                self.guided = GuidedWorkspace(self)
                self.stack.addWidget(self.guided)
            except Exception as e:
                import traceback;traceback.print_exc()
                QMessageBox.critical(self,"Guided Workflow could not open",str(e));return
        self.open_mode(self.guided)

    def open_expert(self):
        if self.expert is None:
            from .workspace import NodalSWorkspace
            self.expert = NodalSWorkspace(self)
            self.stack.addWidget(self.expert)
            self.expert.font_size.currentTextChanged.connect(self.size.setCurrentText)
            # Shared font selector in the top bar, not a second duplicate control.
            self.expert.font_size.hide()
            for w in self.expert.findChildren(QLabel):
                if w.text() == 'Text size [pt]':
                    w.hide()
        self.open_mode(self.expert)

    def open_mode(self, widget):
        if self.busy():
            return
        self.change_size(self.size.currentText())
        self.stack.setCurrentWidget(widget)
        self.home_btn.show()

    def closeEvent(self, event):
        if self.busy():
            QMessageBox.warning(self, 'Simulation active', 'Stop the guided simulation or wait for the active job to finish before closing.')
            event.ignore()
        else:
            event.accept()
