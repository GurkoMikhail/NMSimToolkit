"""
Док-панель управления и мониторинга параллельных задач симуляции (Simulation Jobs).
"""
import logging
import os
from typing import Any, Dict, List, Optional
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSpinBox, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView, QRadioButton, QButtonGroup,
    QProgressBar, QDockWidget, QSizePolicy
)

_logger = logging.getLogger(__name__)


class SimulationJobsWidget(QDockWidget):
    """
    Док-панель управления и мониторинга параллельных задач симуляции (Simulation Jobs).
    Отображает список сгенерированных воркеров, их статус и прогресс,
    позволяет переключать фокус глубокой инспекции (3D-треки, SharedMemory)
    и осуществлять быстрый предпросмотр ракурса в 3D-вьюпорте.
    """

    job_preview_requested = Signal(dict)  # Контекст задачи для кинематического предпросмотра
    focused_job_changed = Signal(int)     # Индекс сфокусированной задачи
    pool_size_changed = Signal(int)       # Изменение размера пула воркеров
    generate_jobs_requested = Signal()    # Запрос на генерацию пула задач

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("Задачи симуляции (Jobs)", parent)
        self.setObjectName("DockSimulationJobs")
        self.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea
            | Qt.DockWidgetArea.RightDockWidgetArea
            | Qt.DockWidgetArea.BottomDockWidgetArea
        )

        self._jobs: List[Dict[str, Any]] = []
        self._focused_index: int = 0
        self._focus_button_group = QButtonGroup(self)
        self._focus_button_group.setExclusive(True)
        self._progress_bars: Dict[int, QProgressBar] = {}

        self._init_ui()

    def _init_ui(self) -> None:
        container = QWidget(self)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # 1. Верхняя приборная строка управления пулом и сводки задач
        top_layout = QHBoxLayout()
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(8)

        top_layout.addWidget(QLabel("Процессов в пуле:", container))
        self.spin_pool_size = QSpinBox(container)
        cpu_cnt = os.cpu_count() or 4
        self.spin_pool_size.setRange(1, max(1, cpu_cnt))
        self.spin_pool_size.setValue(min(4, max(1, cpu_cnt)))
        self.spin_pool_size.valueChanged.connect(self.pool_size_changed)
        top_layout.addWidget(self.spin_pool_size)

        self.lbl_status = QLabel("Задачи не сгенерированы", container)
        self.lbl_status.setWordWrap(False)
        self.lbl_status.setStyleSheet("color: #9ca3af; font-size: 11px; margin-left: 8px;")
        top_layout.addWidget(self.lbl_status, 1)

        layout.addLayout(top_layout)

        # 2. Таблица задач
        self.table = QTableWidget(0, 6, container)
        self.table.setMinimumWidth(220)
        self.table.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.table.setHorizontalHeaderLabels(["№", "🎯", "Параметры ракурса", "Статус", "Прогресс", "Вид"])
        focus_hdr = self.table.horizontalHeaderItem(1)
        if focus_hdr is not None:
            focus_hdr.setToolTip("Фокус глубокой инспекции (3D-треки и потоковая телеметрия)")
        preview_hdr = self.table.horizontalHeaderItem(5)
        if preview_hdr is not None:
            preview_hdr.setToolTip("Предпросмотр положения детекторов для ракурса в 3D-вьюпорте")
        horiz_header = self.table.horizontalHeader()
        if horiz_header is not None:
            horiz_header.setMinimumSectionSize(28)
            horiz_header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            horiz_header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            horiz_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
            horiz_header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
            horiz_header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
            horiz_header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        vert_header = self.table.verticalHeader()
        if vert_header is not None:
            vert_header.setVisible(False)
            vert_header.setDefaultSectionSize(25)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_table_selection_changed)
        layout.addWidget(self.table)

        self.setWidget(container)

    @property
    def pool_size(self) -> int:
        return self.spin_pool_size.value()

    @property
    def focused_index(self) -> int:
        return self._focused_index

    @staticmethod
    def _format_job_params(job: Dict[str, Any]) -> str:
        """Форматирование контекстных параметров задачи для отображения в таблице."""
        params_str = ", ".join(
            f"{key_name}={val:.1f}" if isinstance(val, float) else f"{key_name}={val}"
            for key_name, val in job.items()
            if not key_name.startswith('_')
        )
        return params_str or "Базовая задача"

    def set_jobs(self, jobs: List[Dict[str, Any]]) -> None:
        """Обновление таблицы на основе сгенерированного списка задач."""
        if len(jobs) == self.table.rowCount() and len(self._jobs) == len(jobs):
            self.table.setUpdatesEnabled(False)
            self.table.blockSignals(True)
            try:
                for row_idx, job in enumerate(jobs):
                    self._jobs[row_idx] = job
                    params_text = self._format_job_params(job)
                    item_params = self.table.item(row_idx, 2)
                    if item_params is not None:
                        if item_params.text() != params_text:
                            item_params.setText(params_text)
                    else:
                        self.table.setItem(row_idx, 2, QTableWidgetItem(params_text))

                    item_status = self.table.item(row_idx, 3)
                    if item_status is not None and item_status.text() != "В очереди":
                        item_status.setText("В очереди")
                        item_status.setForeground(Qt.GlobalColor.white)
                    pbar = self._progress_bars.get(row_idx)
                    if pbar is not None and pbar.value() != 0:
                        pbar.setValue(0)
            finally:
                self.table.blockSignals(False)
                self.table.setUpdatesEnabled(True)
            self._update_status_counts()
            return

        self._jobs = list(jobs)
        if 0 < len(jobs) <= self._focused_index:
            self._focused_index = 0
        self._progress_bars.clear()

        # Очистка радиокнопок
        for btn in self._focus_button_group.buttons():
            self._focus_button_group.removeButton(btn)

        self.table.setRowCount(len(jobs))

        for row_idx, job in enumerate(jobs):
            # №
            item_id = QTableWidgetItem(f"#{row_idx + 1}")
            item_id.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row_idx, 0, item_id)

            # Фокус радиокнопка
            radio_widget = QWidget()
            radio_layout = QHBoxLayout(radio_widget)
            radio_layout.setContentsMargins(0, 0, 0, 0)
            radio_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
            radio_btn = QRadioButton()
            if row_idx == self._focused_index:
                radio_btn.setChecked(True)
            self._focus_button_group.addButton(radio_btn, row_idx)
            radio_btn.toggled.connect(lambda checked, idx=row_idx: self._on_focus_toggled(idx, checked))
            radio_layout.addWidget(radio_btn)
            self.table.setCellWidget(row_idx, 1, radio_widget)

            # Параметры ракурса
            item_params = QTableWidgetItem(self._format_job_params(job))
            self.table.setItem(row_idx, 2, item_params)

            # Статус
            item_status = QTableWidgetItem("В очереди")
            item_status.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row_idx, 3, item_status)

            # Прогресс бар
            pbar = QProgressBar()
            pbar.setRange(0, 100)
            pbar.setValue(0)
            pbar.setTextVisible(True)
            self._progress_bars[row_idx] = pbar
            self.table.setCellWidget(row_idx, 4, pbar)

            # Кнопка предпросмотра в 3D
            btn_preview = QPushButton("👁\uFE0E")
            btn_preview.setToolTip("Предпросмотр положения детекторов для этого ракурса в 3D-вьюпорте")
            btn_preview.clicked.connect(lambda _, idx=row_idx: self._on_preview_clicked(idx))
            self.table.setCellWidget(row_idx, 5, btn_preview)

        self._update_status_counts()

    def _on_preview_clicked(self, index: int) -> None:
        if 0 <= index < len(self._jobs):
            self.job_preview_requested.emit(self._jobs[index])

    def _on_focus_toggled(self, index: int, checked: bool) -> None:
        if checked:
            self._focused_index = index
            self.focused_job_changed.emit(index)

    def _on_table_selection_changed(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._jobs):
            # Автоматический предпросмотр при выборе строки
            self.job_preview_requested.emit(self._jobs[row])

    def on_job_started(self, task_id: int) -> None:
        """Оповещение о старте выполнения задачи воркером."""
        if 0 <= task_id < self.table.rowCount():
            item = self.table.item(task_id, 3)
            if item is not None:
                item.setText("Выполняется")
                item.setForeground(Qt.GlobalColor.yellow)
        self._update_status_counts()

    def on_job_progress(self, task_id: int, progress: float, counts: int, cps: float) -> None:
        """Оповещение о прогрессе задачи."""
        if task_id in self._progress_bars:
            pct = int(min(100.0, max(0.0, progress * 100.0)))
            self._progress_bars[task_id].setValue(pct)

    def on_job_finished(self, task_id: int) -> None:
        """Оповещение о завершении задачи."""
        if 0 <= task_id < self.table.rowCount():
            item = self.table.item(task_id, 3)
            if item is not None:
                item.setText("Завершено")
                item.setForeground(Qt.GlobalColor.green)
            if task_id in self._progress_bars:
                self._progress_bars[task_id].setValue(100)
        self._update_status_counts()

    def on_job_paused(self, task_id: int, is_local: bool = False) -> None:
        """Оповещение о приостановке выполнения задачи (глобальной или локальной)."""
        if 0 <= task_id < self.table.rowCount():
            item = self.table.item(task_id, 3)
            if item is not None:
                if is_local:
                    item.setText("Пауза (Локально)")
                    item.setForeground(Qt.GlobalColor.darkYellow)
                else:
                    item.setText("Пауза")
                    item.setForeground(Qt.GlobalColor.yellow)
        self._update_status_counts()

    def on_job_resumed(self, task_id: int) -> None:
        """Оповещение о возобновлении выполнения задачи."""
        if 0 <= task_id < self.table.rowCount():
            item = self.table.item(task_id, 3)
            if item is not None:
                item.setText("Выполняется")
                item.setForeground(Qt.GlobalColor.yellow)
        self._update_status_counts()

    def on_job_error(self, task_id: int, error_text: str) -> None:
        """Оповещение об ошибке задачи."""
        if 0 <= task_id < self.table.rowCount():
            item = self.table.item(task_id, 3)
            if item is not None:
                item.setText("Ошибка")
                item.setForeground(Qt.GlobalColor.red)
        self._update_status_counts()

    def _update_status_counts(self) -> None:
        total = self.table.rowCount()
        if total == 0:
            self.lbl_status.setText("Задачи не сгенерированы")
            return

        queued = 0
        running = 0
        paused = 0
        done = 0
        err = 0

        for row_idx in range(total):
            item = self.table.item(row_idx, 3)
            text = item.text() if item is not None else ""
            if text == "Выполняется":
                running += 1
            elif "Пауза" in text:
                paused += 1
            elif text == "Завершено":
                done += 1
            elif text == "Ошибка":
                err += 1
            else:
                queued += 1

        status_text = f"Всего задач: {total} | В очереди: {queued} | Выполняется: {running}"
        if paused > 0:
            status_text += f" | На паузе: {paused}"
        status_text += f" | Завершено: {done}"
        if err > 0:
            status_text += f" | Ошибок: {err}"
        self.lbl_status.setText(status_text)


__all__ = [
    "SimulationJobsWidget",
]

