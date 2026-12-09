STYLE = """
QMainWindow, QDialog { background: #141b25; color: #e5ecf5; }
QWidget { font-family: 'DejaVu Sans', 'Segoe UI', sans-serif; font-size: 12px; color: #e5ecf5; }
QFrame#sidebar { background: #10161f; border-right: 1px solid #293445; }
QFrame#inspector { background: #18212d; border-left: 1px solid #293445; }
QWidget#processingControls { background: #18212d; }
QScrollArea { background: #18212d; border: 1px solid #293445; }
QLabel#appTitle { font-size: 21px; font-weight: 700; }
QLabel#sectionTitle { font-size: 16px; font-weight: 600; }
QLabel#eyebrow { color: #8d9cb2; font-size: 10px; font-weight: 600; letter-spacing: 1px; }
QLabel#muted { color: #94a4bb; }
QLabel#badge { color: #86e5c4; background: #183a32; border: 1px solid #2c5a4a; padding: 6px 10px; border-radius: 6px; }
QPushButton { background: #273448; border: 1px solid #3c4b62; border-radius: 6px; padding: 9px 13px; font-weight: 500; }
QPushButton:hover { background: #34465d; border-color: #59728e; }
QPushButton:pressed, QPushButton:checked { background: #225044; border-color: #71e6bf; }
QPushButton[primary="true"] { background: #71e6bf; color: #10251d; border-color: #71e6bf; font-weight: 700; }
QPushButton[primary="true"]:hover { background: #a0f2d5; }
QPushButton:disabled { background: #202a39; color: #65758c; border-color: #2b3749; }
QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
 background: #101822; border: 1px solid #344256; border-radius: 5px; padding: 8px; selection-background-color: #285d50;
}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus { border-color: #71e6bf; }
QComboBox QAbstractItemView { background: #1c2838; selection-background-color: #2b5147; }
QListWidget { background: transparent; border: none; outline: none; }
QListWidget::item { padding: 11px 8px; border-bottom: 1px solid #243042; border-radius: 5px; }
QListWidget::item:selected { background: #223f3b; color: #aaf2d8; }
QListWidget::item:hover { background: #1d2b3c; }
QTabWidget::pane { border: 1px solid #2c394d; border-radius: 6px; }
QTabBar::tab { background: #1a2534; color: #9dafc6; padding: 10px 17px; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #adf1d9; border-bottom-color: #71e6bf; background: #21332f; }
QGraphicsView { border: 1px solid #2c394d; border-radius: 6px; }
QSplitter::handle { background: #243042; width: 3px; height: 3px; }
QProgressBar { background: #172330; border: none; border-radius: 3px; min-height: 4px; max-height: 4px; }
QProgressBar::chunk { background: #71e6bf; border-radius: 3px; }
QStatusBar { background: #10161f; color: #97a9c1; border-top: 1px solid #293445; }
QToolTip { color: #eaf5ef; background: #263c37; border: 1px solid #5a8b79; padding: 6px; }
QScrollBar:vertical { background: #17212f; width: 8px; }
QScrollBar::handle:vertical { background: #43536b; border-radius: 4px; min-height: 20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #17212f; height: 8px; }
QScrollBar::handle:horizontal { background: #43536b; border-radius: 4px; min-width: 20px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QSlider::groove:horizontal { background: #35475b; height: 5px; border-radius: 2px; }
QSlider::handle:horizontal { background: #71e6bf; width: 13px; margin: -4px 0; border-radius: 6px; }
QMenu { background: #1e2b3b; border: 1px solid #3d5069; }
QMenuBar { background: #10161f; color: #b6c4d7; }
QMenuBar::item { padding: 5px 12px; background: transparent; }
QMenuBar::item:selected { background: #294239; color: #d7ffee; }
QMenu::item { padding: 8px 26px; }
QMenu::item:selected { background: #2c5146; }
"""
