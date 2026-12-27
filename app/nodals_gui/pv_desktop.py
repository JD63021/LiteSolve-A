"""Experimental full ParaView desktop hosting on Qt xcb/X11.
The executable is isolated from LiteSolve's interpreter and Qt libraries.
"""
# SPDX-License-Identifier: MIT
import os
import signal
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from PySide6.QtCore import QSettings, QTimer, Qt
from PySide6.QtGui import QGuiApplication, QWindow
from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QLabel, QPlainTextEdit,
    QPushButton, QInputDialog, QSizePolicy, QHBoxLayout, QMessageBox)
from .x11_windows import find_window


def configure(parent):
    if QGuiApplication.platformName()!='xcb' or not os.environ.get('DISPLAY'):
        raise RuntimeError('Full desktop embedding requires Qt xcb/X11. Restart LiteSolve with QT_QPA_PLATFORM=xcb (XWayland may also work). Otherwise use external ParaView or the Trame viewer.')
    try:
        from Xlib import display
    except ImportError as e:
        raise RuntimeError('Install python-xlib in the LiteSolve GUI environment.') from e
    d=display.Display();d.close()
    settings=QSettings('MathBridge','LiteSolve-NodalS')
    conda=Path.home()/'litesolve-pv-env/bin/paraview'
    guess=shutil.which('paraview') or (str(conda) if conda.is_file() else '')
    exe,ok=QInputDialog.getText(parent,'Full ParaView desktop (experimental)',
        'Executable for the working ParaView desktop (not Python or pvpython):',
        text=str(settings.value('pv_desktop_exe',settings.value('paraview',guess))))
    if not ok:return None
    exe=os.path.expanduser(exe.strip());exe=shutil.which(exe) or exe
    if not Path(exe).is_file() or not os.access(exe,os.X_OK):
        raise ValueError('Choose the working ParaView desktop executable.')
    if Path(exe).name in ('python','python3','pvpython','pvbatch'):
        raise ValueError('Select paraview, not a Python interpreter.')
    settings.setValue('pv_desktop_exe',exe)
    return exe


class DesktopPanel(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.layout_=QVBoxLayout(self);self.layout_.setContentsMargins(0,0,0,0)
        self.note=QLabel('Full ParaView desktop — experimental X11 embedding.');self.note.setWordWrap(True);self.layout_.addWidget(self.note)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumBlockCount(400);self.log.setMaximumHeight(140);self.layout_.addWidget(self.log)
        self.host=QWidget();self.host_layout=QVBoxLayout(self.host);self.host_layout.setContentsMargins(0,0,0,0);self.layout_.addWidget(self.host,1)
        self.host.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)
        self.process=None;self.dpy=None;self.container=None;self.foreign=None;self.logfile=None;self.logpos=0;self.deadline=0;self.attached=False
        self.timer=QTimer(self);self.timer.setInterval(250);self.timer.timeout.connect(self.poll)
        QApplication.instance().aboutToQuit.connect(self.stop)
    def start(self,path,exe):
        self.stop()
        from Xlib import display
        self.dpy=display.Display();self.log.clear();self.log.show();self.logpos=0
        env=dict(os.environ)
        for name in ('PYTHONPATH','PYTHONHOME','QT_PLUGIN_PATH','QT_QPA_PLATFORM_PLUGIN_PATH','QT_API','VIRTUAL_ENV'):
            env.pop(name,None)
        env['QT_QPA_PLATFORM']='xcb'
        # Keep an actual disk-backed log rather than risk a blocked stdout pipe.
        self.logfile=tempfile.TemporaryFile(mode='w+b')
        args=[exe,'--data='+str(Path(path).resolve())];self.log.appendPlainText(repr(args))
        try:
            self.process=subprocess.Popen(args,env=env,cwd=str(Path(path).resolve().parent),
                stdin=subprocess.DEVNULL,stdout=self.logfile,stderr=subprocess.STDOUT,start_new_session=True)
        except Exception:
            self.stop();raise
        self.note.setText('Starting ParaView desktop. Click Apply in its Properties panel after it opens.')
        self.deadline=time.monotonic()+90;self.timer.start()
    def read_log(self):
        if self.logfile is None:return
        # pread does not change the shared child write offset.
        data=os.pread(self.logfile.fileno(),65536,self.logpos);self.logpos+=len(data)
        if data:self.log.appendPlainText(data.decode(errors='replace').rstrip())
    def poll(self):
        if self.process is None:return
        self.read_log()
        if self.process.poll() is not None:
            code=self.process.returncode;self.stop();self.note.setText(f'ParaView desktop exited ({code}). Choose another viewer or launch externally.');self.log.show();return
        if self.attached:return
        try:
            xid=find_window(self.dpy,self.process.pid)
            if xid is not None:
                self.foreign=QWindow.fromWinId(xid)
                if self.foreign is None:raise RuntimeError('Qt could not wrap the ParaView X11 window.')
                self.container=QWidget.createWindowContainer(self.foreign,self.host)
                self.container.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                self.container.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)
                self.container.setMinimumSize(0,0)
                self.host_layout.addWidget(self.container,1);self.container.show();self.attached=True
                self.note.setText('ParaView desktop • click Apply to load the VTU. Use Expand viewer for the complete workspace.');self.log.hide()
            elif time.monotonic()>self.deadline:
                self.stop();self.note.setText('No owned ParaView window was detected. Use external ParaView or Trame; check the startup log.');self.log.show()
        except Exception as e:
            self.stop();self.note.setText('Desktop embedding failed: '+str(e));self.log.show()
    def stop(self):
        self.timer.stop()
        self.attached=False
        if self.container is not None:
            self.host_layout.removeWidget(self.container);self.container.hide()
            # Let Qt release its foreign wrapper while the native window exists.
            if self.foreign is not None:
                try:self.foreign.setParent(None)
                except RuntimeError:pass
            self.container.deleteLater();self.container=None;self.foreign=None
        if self.process is not None:
            p=self.process;self.process=None
            try:
                # Only a process group created by this panel is signalled.
                os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:p.wait(timeout=1)
            except subprocess.TimeoutExpired:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                try:p.wait(timeout=1)
                except subprocess.TimeoutExpired:pass
        if self.dpy is not None:self.dpy.close();self.dpy=None
        if self.logfile is not None:self.read_log();self.logfile.close();self.logfile=None
    def closeEvent(self,event):self.stop();super().closeEvent(event)
