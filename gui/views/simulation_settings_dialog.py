"""
Диалоговое окно настройки общих параметров симуляции, визуализации треков и привязки 3D-манипулятора.
"""
import os
from typing import Callable, Dict, List, Optional
import hepunits as units
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QFormLayout,
    QSpinBox, QDoubleSpinBox, QCheckBox, QDialogButtonBox, QWidget, QLabel
)

from gui.models.gui_settings import GuiSimulationSettings
from gui.views.widgets import BindableDoubleField


class SimulationSettingsDialog(QDialog):
    """
    Диалоговое окно настройки общих параметров симуляции, пула воркеров,
    параметров отрисовки 3D-треков частиц и дискретной привязки 3D-манипулятора.
    Поддерживает Property Binding параметров расчета к переменным протокола.
    """

    def __init__(
        self,
        current_settings: GuiSimulationSettings,
        parent: Optional[QWidget] = None,
        variable_provider: Optional[Callable[[], List[str]]] = None,
        bindings: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Параметры расчета и визуализации")
        self.resize(460, 440)
        self.setModal(True)

        self._settings: GuiSimulationSettings = current_settings
        self._variable_provider = variable_provider
        self._initial_bindings = bindings or {}
        self._init_ui()

    def _init_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(10)

        # Информационная сноска согласно SSOT
        info_label = QLabel(
            "ℹ Параметры времени экспозиции и ракурсов определяются "
            "активным протоколом исследования (ОФЭКТ / ПЭТ / CustomSweep).",
            self
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet(
            "color: #9ae66e; font-size: 11px; background-color: #1f2920; "
            "border: 1px solid #324b34; padding: 7px 10px; border-radius: 5px;"
        )
        main_layout.addWidget(info_label)

        # 1. Секция вычислительных ресурсов
        grp_calc = QGroupBox("Вычислительные ресурсы (SimulationManager)", self)
        form_calc = QFormLayout(grp_calc)
        form_calc.setHorizontalSpacing(10)
        form_calc.setVerticalSpacing(6)

        self.spin_particles = BindableDoubleField(
            min_val=1.0,
            max_val=1_000_000_000.0,
            step=1000.0,
            decimals=0,
            parent=grp_calc,
        )
        self.spin_particles.setValue(float(self._settings.particles_number))
        if self._variable_provider is not None:
            self.spin_particles.set_variable_provider(self._variable_provider)
        if "particles_number" in self._initial_bindings:
            self.spin_particles.bind_variable(self._initial_bindings["particles_number"])
        form_calc.addRow("Число частиц на задачу:", self.spin_particles)

        # Ёмкость каналов телеметрии: None (авто) = числу частиц, иначе не менее числа частиц
        buffer_row = QHBoxLayout()
        buffer_row.setContentsMargins(0, 0, 0, 0)
        buffer_row.setSpacing(8)
        self.chk_buffer_auto = QCheckBox("Авто", grp_calc)
        self.chk_buffer_auto.setToolTip("Автоматически приравнивать ёмкость буфера числу частиц на задачу")
        self.chk_buffer_auto.setChecked(self._settings.buffer_capacity is None)
        self.spin_buffer_capacity = QSpinBox(grp_calc)
        self.spin_buffer_capacity.setRange(1, 2_147_483_647)
        self.spin_buffer_capacity.setSingleStep(1000)
        self.spin_buffer_capacity.setToolTip(
            "Ёмкость каналов телеметрии SimulationManager, элементов. Не может быть меньше числа частиц на задачу."
        )
        self.spin_buffer_capacity.setMinimum(int(self._settings.particles_number))
        self.spin_buffer_capacity.setValue(
            int(self._settings.particles_number if self._settings.buffer_capacity is None else self._settings.buffer_capacity)
        )
        self.spin_buffer_capacity.setEnabled(not self.chk_buffer_auto.isChecked())
        self.chk_buffer_auto.toggled.connect(self._on_buffer_auto_toggled)
        self.spin_particles.valueChanged.connect(self._on_particles_changed)
        buffer_row.addWidget(self.chk_buffer_auto)
        buffer_row.addWidget(self.spin_buffer_capacity, 1)
        form_calc.addRow("Ёмкость буфера телеметрии:", buffer_row)

        self.spin_pool = QSpinBox(grp_calc)
        cpu_cnt = os.cpu_count() or 4
        self.spin_pool.setRange(1, max(1, cpu_cnt * 2))
        self.spin_pool.setValue(int(self._settings.pool_size))
        form_calc.addRow("Размер пула воркеров:", self.spin_pool)

        self.spin_min_energy = BindableDoubleField(
            min_val=0.01,
            max_val=100_000.0,
            step=1.0,
            decimals=2,
            suffix=" кэВ",
            parent=grp_calc,
        )
        self.spin_min_energy.setValue(float(self._settings.min_energy))
        if self._variable_provider is not None:
            self.spin_min_energy.set_variable_provider(self._variable_provider)
        if "min_energy" in self._initial_bindings:
            self.spin_min_energy.bind_variable(self._initial_bindings["min_energy"])
        form_calc.addRow("Минимальная энергия:", self.spin_min_energy)

        main_layout.addWidget(grp_calc)

        # 2. Секция визуализации треков и псевдорентгена
        grp_tracks = QGroupBox("Параметры 3D-визуализации и рентгеновского режима", self)
        form_tracks = QFormLayout(grp_tracks)
        form_tracks.setHorizontalSpacing(10)
        form_tracks.setVerticalSpacing(6)

        self.spin_max_batch = QSpinBox(grp_tracks)
        self.spin_max_batch.setRange(10, 100_000)
        self.spin_max_batch.setSingleStep(500)
        self.spin_max_batch.setValue(int(self._settings.max_tracks_per_batch))
        form_tracks.addRow("Максимум треков в пачке:", self.spin_max_batch)

        self.spin_max_points = QSpinBox(grp_tracks)
        self.spin_max_points.setRange(100, 1_000_000)
        self.spin_max_points.setSingleStep(5000)
        self.spin_max_points.setValue(int(self._settings.max_tracks_points))
        form_tracks.addRow("Максимум точек треков:", self.spin_max_points)

        self.chk_render_lines = QCheckBox("Отрисовывать треки сплошными линиями", grp_tracks)
        self.chk_render_lines.setChecked(bool(self._settings.render_as_lines))
        form_tracks.addRow(self.chk_render_lines)

        self.chk_show_escaped = QCheckBox("Отображать вылетевшие за пределы геометрии треки", grp_tracks)
        self.chk_show_escaped.setChecked(bool(self._settings.show_escaped_tracks))
        form_tracks.addRow(self.chk_show_escaped)

        self.spin_xray_energy = QDoubleSpinBox(grp_tracks)
        self.spin_xray_energy.setRange(1.0, 10000.0)
        self.spin_xray_energy.setSingleStep(5.0)
        self.spin_xray_energy.setSuffix(" кэВ")
        self.spin_xray_energy.setValue(float(self._settings.xray_energy / units.keV))
        form_tracks.addRow("Энергия ослабления (X-Ray):", self.spin_xray_energy)

        self.chk_pseudo_xray = QCheckBox("Режим отображения в псевдорентгене", grp_tracks)
        self.chk_pseudo_xray.setChecked(bool(self._settings.pseudo_xray_mode))
        form_tracks.addRow(self.chk_pseudo_xray)

        main_layout.addWidget(grp_tracks)

        # 3. Секция привязки 3D-манипулятора (Gizmo)
        grp_gizmo = QGroupBox("Дискретная привязка 3D-манипулятора (Gizmo)", self)
        form_gizmo = QFormLayout(grp_gizmo)
        form_gizmo.setHorizontalSpacing(10)
        form_gizmo.setVerticalSpacing(6)

        self.spin_grid_snap = QDoubleSpinBox(grp_gizmo)
        self.spin_grid_snap.setRange(0.1, 1000.0)
        self.spin_grid_snap.setSingleStep(5.0)
        self.spin_grid_snap.setSuffix(" мм")
        self.spin_grid_snap.setValue(float(self._settings.grid_snap_step))
        form_gizmo.addRow("Шаг сетки перемещения (Grid Snap):", self.spin_grid_snap)

        self.spin_angle_snap = QDoubleSpinBox(grp_gizmo)
        self.spin_angle_snap.setRange(1.0, 180.0)
        self.spin_angle_snap.setSingleStep(5.0)
        self.spin_angle_snap.setSuffix(" °")
        self.spin_angle_snap.setValue(float(self._settings.angle_snap_step))
        form_gizmo.addRow("Шаг угловой привязки (Angle Snap):", self.spin_angle_snap)

        self.spin_scale_snap = QDoubleSpinBox(grp_gizmo)
        self.spin_scale_snap.setRange(0.1, 100.0)
        self.spin_scale_snap.setSingleStep(1.0)
        self.spin_scale_snap.setSuffix(" мм")
        self.spin_scale_snap.setValue(float(self._settings.scale_snap_step))
        form_gizmo.addRow("Шаг привязки масштаба (Scale Snap):", self.spin_scale_snap)

        main_layout.addWidget(grp_gizmo)

        # 4. Стандартные кнопки диалога
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            Qt.Orientation.Horizontal,
            self,
        )
        btn_ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if btn_ok is not None:
            btn_ok.setText("Применить")
        btn_cancel = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if btn_cancel is not None:
            btn_cancel.setText("Отмена")
            btn_cancel.setStyleSheet(
                "QPushButton { background-color: #2c2c34; border: 1px solid #444450; color: #d4d4d8; }"
                "QPushButton:hover { background-color: #3a3a46; border-color: #5c5c6c; color: #ffffff; }"
            )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        main_layout.addWidget(buttons)

    def _on_buffer_auto_toggled(self, is_auto: bool) -> None:
        """Переключает ручной ввод ёмкости буфера телеметрии (в авто-режиме она равна числу частиц)."""
        self.spin_buffer_capacity.setEnabled(not is_auto)

    def _on_particles_changed(self, particles_number: float) -> None:
        """Поддерживает инвариант: ёмкость буфера телеметрии не меньше числа частиц на задачу."""
        self.spin_buffer_capacity.setMinimum(max(1, int(particles_number)))

    def get_bindings(self) -> Dict[str, str]:
        """
        Возвращает словарь активных привязок параметров расчета к переменным протокола.
        """
        bindings_map: Dict[str, str] = {}
        if self.spin_particles.bound_variable:
            bindings_map["particles_number"] = self.spin_particles.bound_variable
        if self.spin_min_energy.bound_variable:
            bindings_map["min_energy"] = self.spin_min_energy.bound_variable
        return bindings_map

    def get_settings(self) -> GuiSimulationSettings:
        """
        Возвращает обновленную типизированную модель конфигурации GuiSimulationSettings.
        """
        updated_dict = self._settings.to_dict()
        updated_dict.update({
            "particles_number": int(self.spin_particles.value()),
            "buffer_capacity": None if self.chk_buffer_auto.isChecked() else self.spin_buffer_capacity.value(),
            "pool_size": self.spin_pool.value(),
            "min_energy": float(self.spin_min_energy.value()),
            "max_tracks_per_batch": self.spin_max_batch.value(),
            "max_tracks_points": self.spin_max_points.value(),
            "render_as_lines": self.chk_render_lines.isChecked(),
            "show_escaped_tracks": self.chk_show_escaped.isChecked(),
            "grid_snap_step": self.spin_grid_snap.value(),
            "angle_snap_step": self.spin_angle_snap.value(),
            "scale_snap_step": self.spin_scale_snap.value(),
            "xray_energy": float(self.spin_xray_energy.value()) * units.keV,
            "pseudo_xray_mode": self.chk_pseudo_xray.isChecked(),
        })
        return GuiSimulationSettings(**updated_dict)


__all__ = [
    "SimulationSettingsDialog",
]

