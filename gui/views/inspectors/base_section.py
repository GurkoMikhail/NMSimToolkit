"""
Базовый класс секции инспектора свойств.
"""
from typing import Any, Optional, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QWidget,
)

from gui.viewmodels.nodes.base_node_vm import NodeViewModel
from gui.viewmodels.nodes.gantry_vm import GantryViewModel
from gui.viewmodels.procedure_viewmodel import (
    BaseProcedureViewModel,
    CustomSweepProcedureViewModel,
)
from gui.viewmodels.scene_viewmodel import SceneViewModel

AXIS_COLORS: dict[str, str] = {
    "X": "#e05555",
    "Y": "#4ec970",
    "Z": "#4a9eff",
    "R": "#e05555",
    "P": "#4ec970",
    "W": "#4a9eff",
}


class BaseInspectorSection(QGroupBox):
    """
    Абстрактная изолированная секция инспектора свойств.
    Управляет собственными виджетами ввода, компактной адаптивной геометрией,
    сворачиванием (аккордеон) и реактивным связыванием с моделью представления.
    """

    binding_changed = Signal(str, str)
    target_viewmodel_requested = Signal(object)

    def __init__(self, title: str, parent: Optional[QWidget] = None) -> None:
        """Инициализирует базовую секция инспектора с указанным заголовком."""
        super().__init__(f"▾  {title}", parent)
        self._base_title: str = title
        self._is_collapsed: bool = False
        self._current_vm: Optional[Any] = None
        self._scene_vm: Optional[SceneViewModel] = None
        self._procedure_vm: Optional[BaseProcedureViewModel] = None
        self._is_updating_ui: bool = False
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)
        self._init_ui()
        self._configure_compact_widgets()

    def _configure_compact_widgets(self) -> None:
        """Настраивает адаптивную политику сжатия для вложенных контролов и форм."""
        layout = self.layout()
        if layout is not None:
            layout.setContentsMargins(8, 12, 8, 8)
            layout.setSpacing(6)
        forms = [layout] if isinstance(layout, QFormLayout) else []
        forms.extend(self.findChildren(QFormLayout))
        for form in forms:
            form.setHorizontalSpacing(8)
            form.setVerticalSpacing(5)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        for combo in self.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(6)
            combo.setMinimumWidth(48)
            combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            if (view := combo.view()) is not None:
                view.setMinimumWidth(220)

        for spin in self.findChildren(QAbstractSpinBox):
            spin.setMinimumWidth(48)
            spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        for line_edit in self.findChildren(QLineEdit):
            if not isinstance(line_edit.parentWidget(), QAbstractSpinBox):
                line_edit.setMinimumWidth(48)
                line_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    @staticmethod
    def create_axis_badge(axis_label: str, color_key: Optional[str] = None) -> QLabel:
        """Создает компактный цветной индикатор оси (X, Y, Z, R, P, Y) в стиле CAD-редакторов."""
        bg_color = AXIS_COLORS.get((color_key or axis_label[:1]).upper(), "#52525c")
        badge = QLabel(axis_label)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setFixedSize(20 if len(axis_label) <= 2 else 34, 20)
        badge.setStyleSheet(
            f"QLabel {{ background-color: {bg_color}; color: #ffffff; font-weight: 700; "
            f"font-size: 10px; border-radius: 3px; padding: 0px 2px; }}"
        )
        return badge

    def create_vector_row(self, axis_widgets: Sequence[tuple[str, QWidget]]) -> QHBoxLayout:
        """Собирает компактную горизонтальную строку виджетов с цветными индикаторами осей."""
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 2)
        row.setSpacing(4)
        for axis_label, widget in axis_widgets:
            row.addWidget(self.create_axis_badge(axis_label))
            row.addWidget(widget, 1)
        return row

    @property
    def is_collapsed(self) -> bool:
        """Возвращает True, если секция в данный момент свернута."""
        return self._is_collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        """Сворачивает или разворачивает содержимое секции, сохраняя видимость заголовка."""
        self._is_collapsed = bool(collapsed)
        self.setTitle(f"{'▸' if self._is_collapsed else '▾'}  {self._base_title}")
        if self._is_collapsed:
            if (fw := self.focusWidget()) is not None and self.isAncestorOf(fw):
                fw.clearFocus()
            self.setMaximumHeight(26)
        else:
            self.setMaximumHeight(16777215)
        self.updateGeometry()

    def toggle_collapsed(self) -> None:
        """Переключает состояние сворачивания секции по клику на заголовок."""
        self.set_collapsed(not self._is_collapsed)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Обрабатывает клик по шапке секции для сворачивания/разворачивания."""
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() <= 24.0:
            self.toggle_collapsed()
            event.accept()
            return
        super().mousePressEvent(event)

    def _init_ui(self) -> None:
        """Построение виджетов и компоновки секции."""
        raise NotImplementedError

    def set_scene_viewmodel(self, scene_vm: Optional[SceneViewModel]) -> None:
        """Привязка модели сцены для доступа к узлам и контексту."""
        self._scene_vm = scene_vm

    def set_procedure_viewmodel(self, procedure_vm: Optional[BaseProcedureViewModel]) -> None:
        """Привязка активной модели протокола для синхронизации переменных."""
        self._procedure_vm = procedure_vm

    def bind_viewmodel(self, view_model: Any) -> None:
        """Связывание секции с целевой ViewModel и обновление отображения."""
        if self._current_vm is not view_model:
            self.unbind()
            self._current_vm = view_model
        self.update_ui_from_vm()

    def unbind(self) -> None:
        """Отписка от сигналов текущей ViewModel и очистка локального состояния."""
        self._current_vm = None

    def update_ui_from_vm(self) -> None:
        """Синхронизация значений полей UI из текущей ViewModel."""
        raise NotImplementedError

    def on_property_changed_externally(self, prop_name: str, new_val: Any) -> None:
        """Точечное обновление поля UI при изменении свойства ViewModel."""
        pass

    def can_handle(self, view_model: Any) -> bool:
        """Проверяет, применима ли данная секция к переданной модели представления."""
        raise NotImplementedError

    def _get_protocol_variables(self) -> list[str]:
        """Возвращает список доступных переменных активного протокола сканирования."""
        if self._procedure_vm is not None:
            variables_dict = self._procedure_vm.get_variables()
            if variables_dict:
                return [
                    variable_key
                    for variable_key in variables_dict.keys()
                    if variable_key not in ("current_angle", "current_time")
                ]
        return ["gantry_angle", "radius", "step_time"]

    def _on_variable_created(self, var_name: str) -> None:
        """Обработчик создания новой переменной сканирования через BindableDoubleField."""
        if isinstance(self._procedure_vm, CustomSweepProcedureViewModel):
            clean_name = str(var_name).strip().replace(" ", "_")
            if clean_name not in self._procedure_vm.all_variables:
                self._procedure_vm.set_variable(clean_name, [0.0], sweep_type="grid")

    def _on_field_binding_changed(self, prop_name: str, var_name: str) -> None:
        """Синхронизация привязки свойства узла в ViewModel, протоколе и сцене."""
        if self._is_updating_ui or not isinstance(self._current_vm, NodeViewModel):
            return

        clean_var_name = str(var_name) if var_name else ""
        if clean_var_name:
            self._current_vm.bindings[prop_name] = clean_var_name
            if self._procedure_vm is not None:
                self._procedure_vm.bind_node_property(self._current_vm.core_node, prop_name, clean_var_name)
            if self._scene_vm is not None:
                if self._current_vm.core_node not in self._scene_vm.bindings_registry:
                    self._scene_vm.bindings_registry[self._current_vm.core_node] = {}
                self._scene_vm.bindings_registry[self._current_vm.core_node][prop_name] = clean_var_name
        else:
            self._current_vm.bindings.pop(prop_name, None)
            if self._procedure_vm is not None:
                self._procedure_vm.unbind_node_property(self._current_vm.core_node, prop_name)
            if self._scene_vm is not None and self._current_vm.core_node in self._scene_vm.bindings_registry:
                self._scene_vm.bindings_registry[self._current_vm.core_node].pop(prop_name, None)

        # Синхронизация между spin_gantry_angle и spin_rot_x для станины GantryViewModel
        if isinstance(self._current_vm, GantryViewModel) and prop_name in ("rotation.alpha", "alpha", "gantry_angle"):
            if clean_var_name:
                self._current_vm.bindings["gantry_angle"] = clean_var_name
                self._current_vm.bindings["rotation.alpha"] = clean_var_name
                if self._procedure_vm is not None:
                    self._procedure_vm.bind_node_property(self._current_vm.core_node, "gantry_angle", clean_var_name)
                    self._procedure_vm.bind_node_property(self._current_vm.core_node, "rotation.alpha", clean_var_name)
                if self._scene_vm is not None:
                    self._scene_vm.bindings_registry[self._current_vm.core_node]["gantry_angle"] = clean_var_name
                    self._scene_vm.bindings_registry[self._current_vm.core_node]["rotation.alpha"] = clean_var_name
            else:
                self._current_vm.bindings.pop("gantry_angle", None)
                self._current_vm.bindings.pop("rotation.alpha", None)
                self._current_vm.bindings.pop("alpha", None)
                if self._procedure_vm is not None:
                    self._procedure_vm.unbind_node_property(self._current_vm.core_node, "gantry_angle")
                    self._procedure_vm.unbind_node_property(self._current_vm.core_node, "rotation.alpha")
                    self._procedure_vm.unbind_node_property(self._current_vm.core_node, "alpha")
                if self._scene_vm is not None and self._current_vm.core_node in self._scene_vm.bindings_registry:
                    self._scene_vm.bindings_registry[self._current_vm.core_node].pop("gantry_angle", None)
                    self._scene_vm.bindings_registry[self._current_vm.core_node].pop("rotation.alpha", None)
                    self._scene_vm.bindings_registry[self._current_vm.core_node].pop("alpha", None)

        self.binding_changed.emit(prop_name, clean_var_name)


__all__ = ["BaseInspectorSection"]
