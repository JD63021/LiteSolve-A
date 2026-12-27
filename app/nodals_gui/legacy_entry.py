import sys
from PySide6.QtWidgets import QApplication
from .legacy_launcher import ModeWorkspace
app=QApplication(sys.argv)
w=ModeWorkspace();w.setWindowTitle("LiteSolve-A · Previous interface");w.showMaximized()
sys.exit(app.exec())
