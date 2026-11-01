"""
Главная точка входа графического интерфейса NMSimToolkit.
Инициализирует окружение Qt6/VTK, палитру темной темы и запускает главное окно приложения.
"""
import logging
import multiprocessing
import os
import sys

# Настройка Qt API для совместимости с PyVista / QtInteractor
os.environ['QT_API'] = 'pyside6'

# Настройка потоков для Numba/OpenMP/MKL
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

# Базовая конфигурация логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)

import vtk
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QPalette, QColor

from gui.views.main_window import MainWindow
from gui.views.results_viewer import configure_pyqtgraph_theme

# Подавление спама внутренних предупреждений VTK OpenGL
vtk.vtkObject.GlobalWarningDisplayOff()


DARK_STYLE_SHEET = """
QMainWindow { background-color: #18181b; }
QMainWindow::separator { background-color: #2c2c34; width: 3px; height: 3px; }
QMainWindow::separator:hover { background-color: #0078d4; }
QWidget {
    background-color: #202024;
    color: #d4d4d8;
    font-family: 'Segoe UI', 'Inter', 'Helvetica Neue', Arial, sans-serif;
    font-size: 12px;
}
QLabel, QCheckBox, QRadioButton { background-color: transparent; }
QMenuBar { background-color: #202024; border-bottom: 1px solid #2e2e36; padding: 2px 4px; }
QMenuBar::item { background-color: transparent; color: #d4d4d8; padding: 4px 10px; border-radius: 4px; }
QMenuBar::item:selected { background-color: #0e639c; color: #ffffff; }
QMenu { background-color: #222227; color: #e4e4e7; border: 1px solid #3c3c46; padding: 4px; }
QMenu::item { padding: 5px 24px 5px 12px; border-radius: 3px; background-color: transparent; }
QMenu::item:selected { background-color: #0e639c; color: #ffffff; }
QMenu::item:disabled { color: #555562; background-color: transparent; }
QMenu::separator { height: 1px; background: #34343e; margin: 4px 6px; }
QDockWidget { color: #f4f4f5; font-weight: 600; }
QDockWidget::title { background-color: #27272c; padding: 6px 10px; border-bottom: 1px solid #36363e; }
QTreeWidget, QTableView, QListView {
    background-color: #1a1a1e;
    border: 1px solid #34343c;
    border-radius: 4px;
    gridline-color: #2a2a30;
    selection-background-color: #0e639c;
    selection-color: #ffffff;
    outline: none;
}
QTreeWidget::item, QListView::item { padding: 2px 4px; border-radius: 2px; }
QTreeWidget::item:hover, QListView::item:hover { background-color: #2a2a32; }
QHeaderView::section {
    background-color: #27272c;
    color: #b4b4bc;
    padding: 4px 6px;
    border: none;
    border-right: 1px solid #36363e;
    border-bottom: 1px solid #36363e;
    font-weight: 600;
}
QGroupBox {
    background-color: #242429;
    border: 1px solid #34343c;
    border-radius: 6px;
    margin-top: 8px;
    padding-top: 10px;
    font-weight: 600;
}
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 8px; padding: 0 5px; color: #4daafc; }
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {
    background-color: #18181c;
    border: 1px solid #3f3f48;
    color: #f4f4f6;
    padding: 3px 6px;
    border-radius: 4px;
    min-height: 18px;
}
QLineEdit:hover, QDoubleSpinBox:hover, QSpinBox:hover, QComboBox:hover { border: 1px solid #585866; }
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus { border: 1px solid #1f8ad2; background-color: #141418; }
QLineEdit:disabled, QDoubleSpinBox:disabled, QSpinBox:disabled, QComboBox:disabled { background-color: #222226; border: 1px solid #303036; color: #686870; }
QPushButton {
    background-color: #0e639c;
    color: #ffffff;
    border: 1px solid #1474b8;
    padding: 4px 10px;
    border-radius: 4px;
    font-weight: 600;
}
QPushButton:hover { background-color: #1177bb; border-color: #2b8fd6; }
QPushButton:pressed { background-color: #0b5180; }
QPushButton:disabled { background-color: #27272c; color: #65656d; border: 1px solid #36363e; }
QToolButton {
    background-color: #2c2c34;
    border: 1px solid #42424c;
    border-radius: 3px;
    color: #c4c4ce;
    padding: 1px 3px;
}
QToolButton:hover { background-color: #3c3c48; border-color: #5a5a68; color: #ffffff; }
QTableWidget QComboBox { padding: 1px 6px; min-height: 18px; border-radius: 2px; }
QTableWidget QProgressBar { max-height: 14px; text-align: center; }
QTableWidget QPushButton { background-color: #2b2b34; border: 1px solid #3f3f4c; color: #d4d4d8; padding: 1px 6px; font-size: 11px; }
QTableWidget QPushButton:hover { background-color: #0e639c; border-color: #1f8ad2; color: #ffffff; }
QCheckBox { spacing: 6px; }
QCheckBox:disabled { color: #65656d; }
QTabWidget::pane { border: 1px solid #36363e; background-color: #1a1a1e; }
QTabBar::tab {
    background-color: #26262b;
    color: #9ca3af;
    padding: 5px 12px;
    border: 1px solid #36363e;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    margin-right: 1px;
}
QTabBar::tab:hover { background-color: #2e2e36; color: #e4e4e7; }
QTabBar::tab:selected { background-color: #1e1e22; color: #ffffff; border-top: 2px solid #1f8ad2; font-weight: 600; }
QToolBar { background-color: #25252b; border-bottom: 1px solid #36363e; spacing: 4px; padding: 3px 6px; }
QToolBar QToolButton { background-color: transparent; border: 1px solid transparent; border-radius: 4px; padding: 3px 6px; color: #e4e4e7; }
QToolBar QToolButton:hover { background-color: #34343e; border-color: #484854; }
QToolBar QToolButton:checked { background-color: #0e639c; border-color: #1f8ad2; color: #ffffff; }
QToolBar QToolButton:disabled { color: #555560; background-color: transparent; border-color: transparent; }
QScrollBar:vertical { background: #1c1c20; width: 8px; margin: 0px; border-radius: 4px; }
QScrollBar::handle:vertical { background: #454550; min-height: 24px; border-radius: 4px; }
QScrollBar::handle:vertical:hover { background: #5e5e6e; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QScrollBar:horizontal { background: #1c1c20; height: 8px; margin: 0px; border-radius: 4px; }
QScrollBar::handle:horizontal { background: #454550; min-width: 24px; border-radius: 4px; }
QScrollBar::handle:horizontal:hover { background: #5e5e6e; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }
QStatusBar { background-color: #0d5689; color: #ffffff; font-weight: 600; }
"""


def main() -> None:
    """
    Главная точка входа для запуска графического интерфейса NMSimToolkit.
    Вызов freeze_support обязателен для предотвращения рекурсивного создания
    окон при запуске воркеров multiprocessing.Pool на Windows.
    """
    multiprocessing.freeze_support()

    configure_pyqtgraph_theme()
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    app.setStyleSheet(DARK_STYLE_SHEET)

    # Настройка палитры темного оформления
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor('#1e1e1e'))
    palette.setColor(QPalette.ColorRole.WindowText, QColor('#cccccc'))
    palette.setColor(QPalette.ColorRole.Base, QColor('#252526'))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor('#2d2d30'))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor('#252526'))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor('#ffffff'))
    palette.setColor(QPalette.ColorRole.Text, QColor('#ffffff'))
    palette.setColor(QPalette.ColorRole.Button, QColor('#2d2d30'))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor('#ffffff'))
    palette.setColor(QPalette.ColorRole.Highlight, QColor('#094771'))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor('#ffffff'))
    app.setPalette(palette)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


__all__ = [
    "DARK_STYLE_SHEET",
    "main",
]


if __name__ == '__main__':
    main()

