"""
Секция пространственных трансформаций узла сцены (положение и ориентация).
"""
from typing import Any, Optional

import numpy as np
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from scipy.spatial.transform import Rotation

from gui.viewmodels.nodes.base_node_vm import NodeViewModel
from gui.viewport_3d.transform_gizmo import GizmoAxis, GizmoMode
from gui.views.inspectors.base_section import BaseInspectorSection
from gui.views.widgets import BindableDoubleField


class TransformInspectorSection(BaseInspectorSection):
    """Секция редактирования пространственных координат и углов поворота."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        """Инициализирует секцию положения и ориентации узла."""
        self._is_transform_connected: bool = False
        self._last_local_matrix: Optional[np.ndarray] = None
        super().__init__("Положение и ориентация", parent)

    def _init_ui(self) -> None:
        """Создает компактные поля ввода координат и углов Эйлера с цветовой индикацией осей."""
        root_layout = QVBoxLayout(self)

        self.spin_x = self._create_spinbox("translation.x", -5000.0, 5000.0, "mm")
        self.spin_y = self._create_spinbox("translation.y", -5000.0, 5000.0, "mm")
        self.spin_z = self._create_spinbox("translation.z", -5000.0, 5000.0, "mm")

        self.spin_rot_x = self._create_spinbox("rotation.alpha", -180.0, 180.0, "deg")
        self.spin_rot_y = self._create_spinbox("rotation.beta", -180.0, 180.0, "deg")
        self.spin_rot_z = self._create_spinbox("rotation.gamma", -180.0, 180.0, "deg")

        self.btn_reset_pos = QToolButton(self)
        self.btn_reset_rot = QToolButton(self)
        for title, btn, btn_txt, tip, slot, rows in (
            (
                "Позиция (мм)",
                self.btn_reset_pos,
                "↺ 0",
                "Сбросить позицию в (0, 0, 0)",
                self._on_reset_position,
                (("X", "X", self.spin_x), ("Y", "Y", self.spin_y), ("Z", "Z", self.spin_z)),
            ),
            (
                "Ориентация R / P / Y (°)",
                self.btn_reset_rot,
                "↺ 0°",
                "Сбросить углы поворота в (0°, 0°, 0°)",
                self._on_reset_rotation,
                (("R", "X", self.spin_rot_x), ("P", "Y", self.spin_rot_y), ("Y", "Z", self.spin_rot_z)),
            ),
        ):
            hdr = QHBoxLayout()
            hdr.setContentsMargins(0, 0, 0, 0)
            lbl = QLabel(title)
            lbl.setStyleSheet("color: #9ca3af; font-weight: 600; font-size: 11px;")
            hdr.addWidget(lbl)
            hdr.addStretch()
            btn.setText(btn_txt)
            btn.setFixedSize(36, 18)
            btn.setToolTip(tip)
            btn.clicked.connect(slot)
            hdr.addWidget(btn)
            root_layout.addLayout(hdr)

            form = QFormLayout()
            form.setContentsMargins(0, 0, 0, 2)
            for badge_txt, color_key, spin in rows:
                form.addRow(self.create_axis_badge(badge_txt, color_key), spin)
            root_layout.addLayout(form)

    def _reset_spins(self, spins: tuple[BindableDoubleField, ...]) -> None:
        """Атомарно сбрасывает переданные доступные спинбоксы в 0 без промежуточных пересчетов матрицы."""
        if self._is_updating_ui or not isinstance(self._current_vm, NodeViewModel):
            return
        changed = False
        old_state = self._is_updating_ui
        self._is_updating_ui = True
        try:
            for spin in spins:
                if spin.isEnabled() and not spin.isReadOnly() and spin.value() != 0.0:
                    spin.setValue(0.0)
                    changed = True
        finally:
            self._is_updating_ui = old_state
        if changed:
            self._on_transform_changed()

    def _on_reset_position(self) -> None:
        """Сбрасывает доступные для редактирования координаты позиции в 0."""
        self._reset_spins((self.spin_x, self.spin_y, self.spin_z))

    def _on_reset_rotation(self) -> None:
        """Сбрасывает доступные для редактирования углы поворота в 0."""
        self._reset_spins((self.spin_rot_x, self.spin_rot_y, self.spin_rot_z))

    def _create_spinbox(
        self,
        prop_name: str,
        min_val: float,
        max_val: float,
        unit: str,
    ) -> BindableDoubleField:
        """Создает связываемое числовое поле пространственной координаты или угла."""
        field = BindableDoubleField(min_val=min_val, max_val=max_val, step=1.0, decimals=2, unit=unit)
        field.set_variable_provider(self._get_protocol_variables)
        field.set_variable_created_callback(self._on_variable_created)
        field.valueChanged.connect(self._on_transform_changed)
        field.bindingChanged.connect(
            lambda var_name, property_key=prop_name: self._on_field_binding_changed(property_key, var_name)
        )
        return field

    def can_handle(self, view_model: Any) -> bool:
        """Проверяет, является ли модель представления узлом сцены NodeViewModel."""
        return isinstance(view_model, NodeViewModel)

    def bind_viewmodel(self, view_model: Any) -> None:
        """Связывает секцию с моделью узла и подписывается на изменения матрицы трансформации."""
        super().bind_viewmodel(view_model)
        if isinstance(self._current_vm, NodeViewModel) and not self._is_transform_connected:
            self._current_vm.transform_changed.connect(self.update_transform_fields)
            self._is_transform_connected = True

    def unbind(self) -> None:
        """Отписывается от сигналов матрицы трансформации и сбрасывает привязки полей."""
        if self._is_transform_connected and isinstance(self._current_vm, NodeViewModel):
            self._current_vm.transform_changed.disconnect(self.update_transform_fields)
            self._is_transform_connected = False
        self._last_local_matrix = None
        super().unbind()
        self.spin_x.unbind()
        self.spin_y.unbind()
        self.spin_z.unbind()
        self.spin_rot_x.unbind()
        self.spin_rot_y.unbind()
        self.spin_rot_z.unbind()

    def update_ui_from_vm(self) -> None:
        """Обновляет поля положения, ориентации и привязок из текущей модели представления."""
        self._last_local_matrix = None
        self.update_transform_fields()
        self._sync_transform_bindings()

    def on_property_changed_externally(self, prop_name: str, new_val: Any) -> None:
        """Обновляет привязки полей при внешнем изменении реестра привязок."""
        if prop_name == "bindings":
            self._sync_transform_bindings()

    def update_transform_fields(self) -> None:
        """Синхронизация числовых значений спинбоксов с матрицей трансформации узла."""
        if not isinstance(self._current_vm, NodeViewModel):
            return

        mat = self._current_vm.local_matrix
        if not isinstance(mat, np.ndarray) or mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
            return

        if self._last_local_matrix is not None and np.array_equal(mat, self._last_local_matrix):
            return

        old_state = self._is_updating_ui
        self._is_updating_ui = True
        try:
            self.spin_x.setValue(float(mat[0, 3]))
            self.spin_y.setValue(float(mat[1, 3]))
            self.spin_z.setValue(float(mat[2, 3]))

            rot_mat = mat[:3, :3]
            det = float(np.linalg.det(rot_mat))
            if abs(det - 1.0) < 1e-3 and np.allclose(rot_mat @ rot_mat.T, np.eye(3), atol=1e-3):
                rotation_obj = Rotation.from_matrix(rot_mat)
                euler = rotation_obj.as_euler("xyz", degrees=True)
                if np.all(np.isfinite(euler)):
                    self.spin_rot_x.setValue(float(euler[0]))
                    self.spin_rot_y.setValue(float(euler[1]))
                    self.spin_rot_z.setValue(float(euler[2]))
            self._last_local_matrix = mat.copy()
        finally:
            self._is_updating_ui = old_state

    def _sync_transform_bindings(self) -> None:
        """Синхронизирует привязки пространственных трансформаций и доступность осей по констрейнтам."""
        if not isinstance(self._current_vm, NodeViewModel):
            return

        constraint = self._current_vm.get_effective_kinematic_constraint()
        allowed_trans = constraint.get_allowed_axes(GizmoMode.TRANSLATE) if constraint is not None else None
        allowed_rot = constraint.get_allowed_axes(GizmoMode.ROTATE) if constraint is not None else None

        for spin, axis, allowed in (
            (self.spin_x, GizmoAxis.X, allowed_trans),
            (self.spin_y, GizmoAxis.Y, allowed_trans),
            (self.spin_z, GizmoAxis.Z, allowed_trans),
            (self.spin_rot_x, GizmoAxis.X, allowed_rot),
            (self.spin_rot_y, GizmoAxis.Y, allowed_rot),
            (self.spin_rot_z, GizmoAxis.Z, allowed_rot),
        ):
            spin.setEnabled(allowed is None or axis in allowed)

        old_state = self._is_updating_ui
        self._is_updating_ui = True
        try:
            bindings = self._current_vm.bindings
            if not bindings and self._scene_vm is not None and self._current_vm.core_node in self._scene_vm.bindings_registry:
                bindings = self._scene_vm.bindings_registry[self._current_vm.core_node]

            for spin, keys in (
                (self.spin_x, ("translation.x", "x")),
                (self.spin_y, ("translation.y", "y", "radius")),
                (self.spin_z, ("translation.z", "z")),
                (self.spin_rot_x, ("rotation.alpha", "alpha", "gantry_angle")),
                (self.spin_rot_y, ("rotation.beta", "beta")),
                (self.spin_rot_z, ("rotation.gamma", "gamma")),
            ):
                bound_var = next((bindings[k] for k in keys if bindings.get(k)), None)
                if bound_var:
                    spin.bind_variable(bound_var)
                else:
                    spin.unbind()
        finally:
            self._is_updating_ui = old_state

    def _on_transform_changed(self) -> None:
        """Формирует новую локальную матрицу трансформации при редактировании спинбоксов."""
        if self._is_updating_ui or not isinstance(self._current_vm, NodeViewModel):
            return
        mat = np.eye(4, dtype=float)
        rot_angles = [
            float(self.spin_rot_x.value()),
            float(self.spin_rot_y.value()),
            float(self.spin_rot_z.value()),
        ]
        if all(np.isfinite(val) for val in rot_angles):
            rot = Rotation.from_euler("xyz", rot_angles, degrees=True)
            mat[:3, :3] = rot.as_matrix()
        else:
            mat[:3, :3] = self._current_vm.local_matrix[:3, :3]

        mat[0, 3] = self.spin_x.value()
        mat[1, 3] = self.spin_y.value()
        mat[2, 3] = self.spin_z.value()
        self._current_vm.local_matrix = mat


__all__ = ["TransformInspectorSection"]
