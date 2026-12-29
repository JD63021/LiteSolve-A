import sys
import os
if sys.platform == "win32":
    import ctypes
    from pathlib import Path
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("NodalS.LiteSolveA.Windows")
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1",
                      PYTHONIOENCODING="utf-8")

from PySide6.QtWidgets import QApplication
from .unified_launcher import ModeWorkspace
app=QApplication(sys.argv)
if sys.platform=="win32":
    from PySide6.QtGui import QIcon
    app.setWindowIcon(QIcon(str(Path(__file__).resolve().parents[2]/'windows/LiteSolve-A.ico')))
    from .windows_workspace import WindowsWorkspace
    w=WindowsWorkspace()
else:
    w=ModeWorkspace()
    w.setWindowTitle("LiteSolve-A · NodalS-lite Unified")
w.showMaximized()
sys.exit(app.exec())
