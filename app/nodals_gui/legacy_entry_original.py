import sys
from PySide6.QtWidgets import QApplication
from .launcher import ModeWorkspace
app = QApplication(sys.argv)
w = ModeWorkspace()
w.setWindowTitle('LiteSolve-A')
w.showMaximized()
sys.exit(app.exec())
