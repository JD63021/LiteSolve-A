import os,sys
from PySide6.QtWidgets import QApplication
from .unified_launcher import ModeWorkspace
app=QApplication(sys.argv)
w=ModeWorkspace();w.setWindowTitle("LiteSolve-A · NodalS-lite Unified");w.showMaximized()
if os.environ.get('LITESOLVE_OPEN_VMFL003')=='1':
    from .vmfl003 import ID
    w.open_mode('benchmark/'+ID)
if os.environ.get('LITESOLVE_OPEN_ENAYET')=='1':w.open_mode('benchmark/enayet_vmfl030')
sys.exit(app.exec())
