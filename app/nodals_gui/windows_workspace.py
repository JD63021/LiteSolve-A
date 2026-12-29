# SPDX-License-Identifier: GPL-3.0-or-later
"""Native Windows workspace using the bundled CPU and NVIDIA RANS engines."""
from pathlib import Path
import sys
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QShortcut, QKeySequence, QPainter
from PySide6.QtWidgets import (QFormLayout, QHBoxLayout, QLabel, QMenu, QCheckBox,
                               QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy,
                               QSplitter, QTabWidget, QVBoxLayout, QWidget)
from .unified_launcher import ModeWorkspace


class StatusLine(QLabel):
    """Show the full message on hover without letting long paths resize the window."""
    def __init__(self,text=''):
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        self.setText(text)

    def setText(self,text):
        self.setToolTip(text)
        super().setText(' '.join(text.splitlines()))

    def paintEvent(self,event):
        text=self.fontMetrics().elidedText(self.text(),Qt.TextElideMode.ElideMiddle,self.width())
        painter=QPainter(self)
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(self.rect(),Qt.AlignmentFlag.AlignVCenter|Qt.AlignmentFlag.AlignLeft,text)
        painter.end()


class WindowsWorkspace(ModeWorkspace):
    windows_native=True

    def __init__(self):
        super().__init__()
        self.setWindowTitle('LiteSolve-A  •  Windows x64  •  Steady RANS')
        self.size.setToolTip('Ctrl + / − adjusts text size. Ctrl 0 resets to 10 pt.')
        for key,delta in [('Ctrl+-',-1),('Ctrl++',1),('Ctrl+=',1),('Ctrl+0',0)]:
            shortcut=QShortcut(QKeySequence(key),self)
            shortcut.activated.connect(lambda d=delta:self.adjust_text(d))

    def adjust_text(self,delta):
        pt=int(self.size.currentText())+delta if delta else self.default_pt
        self.size.setCurrentText(str(max(8,min(25,pt))))

    def change_size(self,text):
        super().change_size(text)
        # Rescale an already plotted history without clearing or re-reading it.
        pt=max(8,min(15,int(self.size.currentText())))
        for case in self.workspaces.values():
            if not hasattr(case,'ax'):
                continue
            case.ax.xaxis.label.set_fontsize(pt)
            case.ax.yaxis.label.set_fontsize(pt)
            case.ax.tick_params(labelsize=max(8,pt-2))
            legend=case.ax.get_legend()
            if legend:
                for t in legend.get_texts():
                    t.set_fontsize(max(8,pt-2))
            case.canvas.draw_idle()

    def home(self):
        if not self.busy() and any(k.startswith('benchmark/') and w is self.stack.currentWidget()
                                   for k,w in self.workspaces.items()):
            self.open_mode('family/rans')
        else:
            super().home()
            if not self.busy():
                self.benchmark_title.clear()

    def open_mode(self,mode):
        from .unified_benchmark import RANS_BENCHMARKS
        titles={'guided':'Stepwise','expert':'Expert','family/rans':'RANS benchmarks'}
        if self.busy():
            return
        benchmark=mode.startswith('benchmark/') and mode.split('/',1)[1] in RANS_BENCHMARKS
        if mode not in titles and not benchmark:
            return
        if benchmark and 'family/rans' not in self.workspaces:
            self.open_mode('family/rans')
        super().open_mode(mode)
        if self.stack.currentWidget() is self.workspaces.get(mode):
            self.home_btn.setText('← Benchmarks' if benchmark else '← Workflows')
            self.benchmark_title.setText(RANS_BENCHMARKS[mode.split('/',1)[1]]['title']
                                         if benchmark else titles[mode])


def build_solve_page(w):
    """Pin the solve controls. Only the tools and the plots need to scroll."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from .unified_gui import NAMES

    page=QWidget()
    if w.expert:
        w.pages.addTab(page,NAMES[5])
    else:
        w.pages.addWidget(page)
    outer=QVBoxLayout(page)
    outer.setContentsMargins(0,0,0,0)
    bar=QHBoxLayout()
    outer.addLayout(bar)
    title=StatusLine(NAMES[5])
    title.setProperty('font_scale',1.25)
    bar.addWidget(title,1)
    w.start_button=w.button(bar,'Start solve',lambda:w.guard(w.run))
    w.stop_button=w.button(bar,'Stop solve',w.stop)
    w.start_button.setMinimumHeight(32)
    w.stop_button.setMinimumHeight(32)
    w.start_button.setMinimumWidth(112)
    w.stop_button.setMinimumWidth(112)

    scroll=QScrollArea()
    scroll.setWidgetResizable(True)
    outer.addWidget(scroll,1)
    panel=QWidget()
    w.run_layout=layout=QVBoxLayout(panel)
    layout.setContentsMargins(8,7,8,7)
    layout.setSpacing(6)
    scroll.setWidget(panel)
    tools=QHBoxLayout()
    layout.addLayout(tools)
    w.button(tools,'Open in ParaView',lambda:w.guard(w.open_solution))
    w.button(tools,'Open result folder',lambda:w.guard(w.open_result))
    surfaces=QPushButton('Integrate')
    surfaces.setMinimumHeight(28)
    menu=QMenu(surfaces)
    menu.addAction('Integrate faces / patches',lambda:w.guard(w.current_face_results))
    menu.addAction('Integrate saved run…',lambda:w.guard(w.saved_face_results))
    surfaces.setMenu(menu)
    tools.addWidget(surfaces)
    w.auto_faces=QCheckBox('Integrate after convergence')
    w.auto_faces.setChecked(True)
    tools.addWidget(w.auto_faces)
    tools.addStretch()
    w.run_status=StatusLine('No simulation yet.')
    layout.addWidget(w.run_status)
    # Each case inserts its live view and reference comparisons before this split.
    split=QSplitter(Qt.Orientation.Horizontal)
    split.setChildrenCollapsible(False)
    layout.addWidget(split,1)
    w.fig=Figure(figsize=(6,4),layout='constrained')
    w.ax=w.fig.add_subplot(111)
    w.canvas=FigureCanvasQTAgg(w.fig)
    w.canvas.setMinimumSize(300,200)
    split.addWidget(w.canvas)
    w.run_tabs=tabs=QTabWidget()
    tabs.setMinimumWidth(250)
    tabs.setUsesScrollButtons(True)
    split.addWidget(tabs)
    w.log=QPlainTextEdit()
    w.log.setReadOnly(True)
    w.log.document().setMaximumBlockCount(5000)
    tabs.addTab(w.log,'Run log')
    w.results=QPlainTextEdit()
    w.results.setReadOnly(True)
    tabs.addTab(w.results,'Results')
    w.results.textChanged.connect(lambda:tabs.setCurrentWidget(
        w.log if w.results.document().isEmpty() else w.results))
    split.setSizes([550,450])
    w.plot([])


def configure_window(w):
    # Apply after each specialized benchmark constructor has set the physical
    # model, boundary types, mesh presets and its original Linux defaults.
    w.bundled_rans=True
    w._last_gpu_mode='perf13_simple'
    with QSignalBlocker(w.mode),QSignalBlocker(w.backend):
        for combo,allowed in [(w.mode,('mpi_simple','perf13_simple','resident_simple','resident_coupled')),(w.backend,('mpi','gpu'))]:
            for i in reversed(range(combo.count())):
                if combo.itemData(i) not in allowed:combo.removeItem(i)
        w.mode.setCurrentIndex(w.mode.findData('mpi_simple'))
        w.backend.setCurrentIndex(w.backend.findData('mpi'))
    w.solver_root.setText(str(Path(__file__).resolve().parents[1]))
    w.solver_root.parentWidget().setEnabled(False)
    # All engines are in this installation. Hide the Linux installation
    # selectors while retaining the optional external Gmsh interpreter.
    for form in w.pages.widget(0).findChildren(QFormLayout):
        for field in (w.solver_root,w.solver_python):
            if form.getWidgetPosition(field.parentWidget())[0]>=0:
                form.setRowVisible(field.parentWidget(),False)
    w.solver_python.setText(sys.executable)
    w.mesher_python.setText(sys.executable)
    w.fields['gpu'].setText('0')
    w.physics_changed()
