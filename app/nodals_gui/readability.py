"""Presentation settings only; no effect on case data or solver arguments."""
from PySide6.QtWidgets import QScrollArea,QTableWidget,QPlainTextEdit,QTabWidget,QHeaderView,QWidget
from PySide6.QtGui import QFont,QFontDatabase
from PySide6.QtCore import Qt

def scroll_plot(canvas,width,height):
    canvas.setProperty('plot_base_width',width)
    canvas.setProperty('plot_base_height',height)
    canvas.setMinimumSize(width,height)
    scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(canvas)
    return scroll

def apply_font(app,root,size):
    size=max(8,min(25,int(size)))
    f=QFont(app.font());f.setPointSize(size);app.setFont(f)
    mono=QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont);mono.setPointSize(size)
    for w in root.findChildren(QWidget):
        scale=w.property('font_scale')
        if scale is not None:
            special=QFont(f);special.setPointSizeF(size*float(scale));special.setBold(True);w.setFont(special)
    for edit in root.findChildren(QPlainTextEdit):edit.setFont(mono)
    for table in root.findChildren(QTableWidget):
        table.verticalHeader().setMinimumSectionSize(int(size*2.6))
        table.verticalHeader().setDefaultSectionSize(int(size*2.8))
        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.setHorizontalScrollMode(QTableWidget.ScrollMode.ScrollPerPixel)
        table.setWordWrap(True)
    for tabs in root.findChildren(QTabWidget):tabs.setUsesScrollButtons(True);tabs.setElideMode(Qt.TextElideMode.ElideNone)
    for canvas in root.findChildren(QScrollArea):
        child=canvas.widget()
        if child is not None and child.property('plot_base_width') is not None:
            factor=size/13
            child.setMinimumSize(int(child.property('plot_base_width')*factor),int(child.property('plot_base_height')*factor))


def dialog_layout(dialog,width,height,embedded=False):
    """Limit initial dialog size to the parent monitor's usable area in Qt units."""
    from PySide6.QtWidgets import QVBoxLayout
    parent=dialog.parentWidget()
    if embedded or not getattr(parent,'native_ui',False):
        dialog.resize(width,height)
        return QVBoxLayout(dialog)
    screen=parent.screen().availableGeometry()
    dialog.resize(min(width,int(.94*screen.width())),min(height,int(.88*screen.height())))
    dialog.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint,True)
    frame=QVBoxLayout(dialog)
    frame.setContentsMargins(0,0,0,0)
    scroll=QScrollArea()
    scroll.setWidgetResizable(True)
    frame.addWidget(scroll)
    content=QWidget()
    body=QVBoxLayout(content)
    scroll.setWidget(content)
    return body
