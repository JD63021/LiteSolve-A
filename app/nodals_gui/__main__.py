import sys
from PySide6.QtWidgets import QApplication
from .unified_launcher import ModeWorkspace
app=QApplication(sys.argv)
w=ModeWorkspace();w.setWindowTitle("LiteSolve-A · NodalS-lite Unified");w.showMaximized()
sys.exit(app.exec())
