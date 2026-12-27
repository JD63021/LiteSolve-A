"""Qt host for an isolated loopback-only ParaView/Trame process."""
# SPDX-License-Identifier: MIT
import os
import re
import shutil
from pathlib import Path
from PySide6.QtCore import QProcess, QProcessEnvironment, QSettings, QTimer, QUrl
from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QLabel, QPlainTextEdit,
    QDialog, QFormLayout, QLineEdit, QPushButton, QDialogButtonBox, QHBoxLayout, QFileDialog, QSizePolicy)


def configure(parent):
    s=QSettings('MathBridge','LiteSolve-NodalS');d=QDialog(parent);d.setWindowTitle('Optional ParaView renderer');v=QVBoxLayout(d);f=QFormLayout();v.addLayout(f)
    existing=str(s.value('paraview','')); sibling=Path(existing).expanduser().parent/'pvpython' if existing else None
    conda=Path.home()/'litesolve-pv-env/bin/python'
    guess=str(conda) if conda.is_file() else (shutil.which('pvpython') or (str(sibling) if sibling and sibling.is_file() else ''))
    exe=QLineEdit(str(s.value('pv_engine_python',guess)));venv=QLineEdit(str(s.value('pv_addon_venv','')))
    for label,edit,folder in [('ParaView Python / pvpython',exe,False),('Optional pvpython --venv folder',venv,True)]:
        box=QWidget();row=QHBoxLayout(box);row.setContentsMargins(0,0,0,0);row.addWidget(edit,1);b=QPushButton('Browse');row.addWidget(b)
        def browse(checked=False,e=edit,isfolder=folder):
            p=QFileDialog.getExistingDirectory(d,'Select environment',e.text()) if isfolder else QFileDialog.getOpenFileName(d,'Select executable',e.text())[0]
            if p:e.setText(p)
        b.clicked.connect(browse);f.addRow(label,box)
    note=QLabel('Use a separate environment containing ParaView, trame, trame-vtk and trame-vuetify. For ParaView 6+, an add-on venv matching pvpython is also supported. Never install another VTK into that environment. See PARAVIEW_README.md.');note.setWordWrap(True);v.addWidget(note)
    buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);buttons.accepted.connect(d.accept);buttons.rejected.connect(d.reject);v.addWidget(buttons);d.resize(730,260)
    if d.exec()!=QDialog.DialogCode.Accepted:return None
    program=os.path.expanduser(exe.text().strip());program=shutil.which(program) or program
    addon=os.path.expanduser(venv.text().strip())
    if not Path(program).is_file() or not os.access(program,os.X_OK):raise ValueError('Select an executable ParaView Python or pvpython.')
    if addon and not (Path(addon)/'pyvenv.cfg').is_file():raise ValueError('The add-on folder must be a Python virtual environment.')
    s.setValue('pv_engine_python',program);s.setValue('pv_addon_venv',addon);return program,addon


class ParaViewPanel(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent);self.layout_=QVBoxLayout(self);self.note=QLabel('ParaView is optional.');self.note.setWordWrap(True);self.layout_.addWidget(self.note)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumBlockCount(200);self.log.setMaximumHeight(150);self.layout_.addWidget(self.log)
        self.browser=None;self.pending='';self.expected_stop=False;self.ready=False
        self.proc=QProcess(self);self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels);self.proc.readyReadStandardOutput.connect(self.read);self.proc.finished.connect(self.finished);self.proc.errorOccurred.connect(self.error)
        self.timer=QTimer(self);self.timer.setSingleShot(True);self.timer.timeout.connect(self.timeout)
        QApplication.instance().aboutToQuit.connect(self.stop)
    def start(self,path,density,config):
        self.stop();self.expected_stop=False;self.ready=False;self.pending='';self.log.clear()
        if self.browser is None:
            from PySide6.QtWebEngineWidgets import QWebEngineView
            self.browser=QWebEngineView(self);self.browser.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding);self.browser.setMinimumHeight(300);self.layout_.addWidget(self.browser,1)
            self.browser.setZoomFactor(1.0)
            self.browser.loadFinished.connect(self.loaded)
        self.browser.setUrl(QUrl('about:blank'));self.browser.hide();self.log.show()
        exe,addon=config;script=Path(__file__).with_name('pv_server.py');args=(['--venv',addon] if addon else [])+[str(script),'--data',str(Path(path).resolve())]
        if density is not None:args+=['--density',str(float(density))]
        env=QProcessEnvironment.systemEnvironment()
        for name in ('PYTHONPATH','PYTHONHOME','QT_PLUGIN_PATH','QT_QPA_PLATFORM_PLUGIN_PATH','QT_API','VIRTUAL_ENV'):env.remove(name)
        env.insert('PYTHONUNBUFFERED','1');env.insert('TRAME_DEFAULT_HOST','127.0.0.1')
        self.proc.setProcessEnvironment(env);self.proc.setWorkingDirectory(str(Path(path).resolve().parent));self.proc.setProgram(exe);self.proc.setArguments(args)
        self.note.setText('Starting local ParaView renderer…');self.log.appendPlainText(repr([exe,*args]));self.proc.start();self.timer.start(180000)
    def read(self):
        raw=bytes(self.proc.readAllStandardOutput()).decode('utf-8',errors='replace');self.log.appendPlainText(raw.rstrip());self.pending+=raw
        while '\n' in self.pending:
            line,self.pending=self.pending.split('\n',1);m=re.fullmatch(r'LITESOLVE_PV_READY (\d+)',line.strip())
            if m and 1<=int(m[1])<=65535 and not self.expected_stop:
                self.ready=True;self.timer.stop();self.browser.show();self.browser.setUrl(QUrl(f'http://127.0.0.1:{m[1]}/'));self.note.setText('ParaView rendering locally.');self.log.hide()
        self.pending=self.pending[-4096:]
    def loaded(self,ok):
        if self.ready and not ok:self.note.setText('Local ParaView page failed to load; see log or switch to LiteSolve Viewer.');self.log.show()
    def error(self,*_):
        if not self.expected_stop:self.timer.stop();self.note.setText('ParaView start error: '+self.proc.errorString());self.log.show()
    def finished(self,code,*_):
        self.read();self.timer.stop()
        if not self.expected_stop:self.note.setText(f'ParaView exited ({code}). Check the log; LiteSolve Viewer remains available.');self.log.show();self.ready=False
    def timeout(self):
        self.stop();self.note.setText('ParaView did not become ready within 180 seconds. Check the log and installation.');self.log.show()
    def stop(self):
        self.expected_stop=True;self.timer.stop();self.ready=False
        if self.browser is not None:self.browser.setUrl(QUrl('about:blank'));self.browser.hide()
        if self.proc.state()!=QProcess.ProcessState.NotRunning:
            self.proc.terminate()
            if not self.proc.waitForFinished(1000):self.proc.kill();self.proc.waitForFinished(1000)
    def closeEvent(self,event):self.stop();super().closeEvent(event)
