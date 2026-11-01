"""
Хост-виджет инспектора свойств узлов сцены, протоколов и обработчиков данных.
Организован на базе компонентного реестра изолированных секций (gui.views.inspectors).
"""
import logging
from typing import Any, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from gui.viewmodels.data_handler_viewmodel import (
    BaseDataHandlerViewModel,
    DataManagerViewModel,
)
from gui.viewmodels.nodes.base_node_vm import NodeViewModel
from gui.viewmodels.procedure_viewmodel import BaseProcedureViewModel
from gui.viewmodels.scene_viewmodel import SceneViewModel
from gui.views.inspectors import (
    CollimatorInspectorSection,
    DataHandlerInspectorSection,
    DataManagerInspectorSection,
    DoseGridInspectorSection,
    GammaCameraInspectorSection,
    GantryInspectorSection,
    GeneralInspectorSection,
    InspectorRegistry,
    ProcedureInspectorSection,
    SourceInspectorSection,
    TransformInspectorSection,
    VolumeInspectorSection,
    VoxelVolumeInspectorSection,
)

_logger = logging.getLogger(__name__)


class PropertyInspector(QWidget):
    """
    Хост-виджет инспектора параметров выбранного объекта.
    Управляет динамическим монтажом и связыванием специализированных секций
    на базе компонентного реестра InspectorRegistry.
    """

    dose_voxel_size_changed = Signal(float)

    def __init__(self, parent: Optional[QWidget] = None, scene_vm: Optional[SceneViewModel] = None) -> None:
        super().__init__(parent)
        self.current_vm: Optional[Any] = None
        self.scene_vm: Optional[SceneViewModel] = None
        self.procedure_vm: Optional[BaseProcedureViewModel] = None
        self._is_node_vm_connected: bool = False
        self._is_changed_vm_connected: bool = False
        self._registry = InspectorRegistry()

        self._init_ui()
        if scene_vm is not None:
            self.set_scene_viewmodel(scene_vm)

    def _init_ui(self) -> None:
        self.setMinimumWidth(240)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(4)

        # Контекстная шапка выбранного объекта
        self.header_frame = QFrame(self)
        self.header_frame.setStyleSheet(
            "QFrame { background-color: #2b2b30; border: 1px solid #3c3c44; border-radius: 5px; }"
        )
        header_layout = QHBoxLayout(self.header_frame)
        header_layout.setContentsMargins(8, 5, 8, 5)
        header_layout.setSpacing(4)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(1)
        self.lbl_header_title = QLabel("Объект не выбран", self.header_frame)
        self.lbl_header_title.setStyleSheet("font-weight: 700; font-size: 12px; color: #f0f0f5; border: none;")
        self.lbl_header_subtitle = QLabel("Выберите элемент для настройки", self.header_frame)
        self.lbl_header_subtitle.setStyleSheet("font-size: 10px; color: #8b949e; border: none;")
        title_col.addWidget(self.lbl_header_title)
        title_col.addWidget(self.lbl_header_subtitle)
        header_layout.addLayout(title_col, 1)

        self.btn_expand_all = QToolButton(self.header_frame)
        self.btn_collapse_all = QToolButton(self.header_frame)
        for btn, text, tip, state in (
            (self.btn_expand_all, "▾", "Развернуть все секции", False),
            (self.btn_collapse_all, "▸", "Свернуть все секции", True),
        ):
            btn.setText(text)
            btn.setFixedSize(22, 22)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _=False, col=state: self._set_all_sections_collapsed(col))
            header_layout.addWidget(btn)

        main_layout.addWidget(self.header_frame)

        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        container = QWidget()
        container.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.content_layout = QVBoxLayout(container)
        self.content_layout.setContentsMargins(2, 2, 4, 4)
        self.content_layout.setSpacing(6)

        # Инстанцирование секций
        self.general_section = GeneralInspectorSection(parent=container)
        self.transform_section = TransformInspectorSection(parent=container)
        self.volume_section = VolumeInspectorSection(parent=container)
        self.dose_grid_section = DoseGridInspectorSection(parent=container)
        self.collimator_section = CollimatorInspectorSection(parent=container)
        self.voxel_section = VoxelVolumeInspectorSection(parent=container)
        self.source_section = SourceInspectorSection(parent=container)
        self.spect_section = GammaCameraInspectorSection(parent=container)
        self.gantry_section = GantryInspectorSection(parent=container)
        self.procedure_section = ProcedureInspectorSection(parent=container)
        self.data_handler_section = DataHandlerInspectorSection(parent=container)
        self.data_manager_section = DataManagerInspectorSection(parent=container)

        sections = [
            self.general_section,
            self.transform_section,
            self.volume_section,
            self.dose_grid_section,
            self.collimator_section,
            self.voxel_section,
            self.source_section,
            self.spect_section,
            self.gantry_section,
            self.procedure_section,
            self.data_handler_section,
            self.data_manager_section,
        ]

        for section in sections:
            self._registry.register_section(section)
            self.content_layout.addWidget(section)
            section.binding_changed.connect(self._on_section_binding_changed)
            section.target_viewmodel_requested.connect(self.set_target_viewmodel)

        self.dose_grid_section.dose_voxel_size_changed.connect(self.dose_voxel_size_changed)

        # Информативная заглушка при отсутствии выделения
        self.empty_state_label = QLabel(
            "Выберите узел сцены, протокол сканирования\nили обработчик данных для настройки параметров",
            container,
        )
        self.empty_state_label.setStyleSheet("color: #7d8590; padding: 24px 12px;")
        self.empty_state_label.setWordWrap(True)
        self.empty_state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.content_layout.addWidget(self.empty_state_label)

        self.content_layout.addStretch()
        self.scroll_area.setWidget(container)
        main_layout.addWidget(self.scroll_area, 1)

        self.clear_selection()

    def _set_all_sections_collapsed(self, collapsed: bool) -> None:
        """Сворачивает или разворачивает все видимые секции инспектора."""
        for section in self._registry.get_all_sections():
            if not section.isHidden():
                section.set_collapsed(collapsed)

    def _update_header_banner(self) -> None:
        """Обновляет контекстную шапку инспектора в соответствии с текущим выбранным объектом."""
        has_vm = self.current_vm is not None
        self.btn_expand_all.setEnabled(has_vm)
        self.btn_collapse_all.setEnabled(has_vm)
        if isinstance(self.current_vm, NodeViewModel):
            title, sub = self.current_vm.name, f"Узел сцены • {self.current_vm.node_type}"
        elif isinstance(self.current_vm, BaseProcedureViewModel):
            title, sub = f"Протокол {self.current_vm.procedure_type}", "Кинематика и расписание сканирования"
        elif isinstance(self.current_vm, BaseDataHandlerViewModel):
            title, sub = self.current_vm.name, f"Обработчик данных • {self.current_vm.handler_type}"
        elif isinstance(self.current_vm, DataManagerViewModel):
            title, sub = "Диспетчер данных HDF5", self.current_vm.filename
        else:
            title, sub = "Объект не выбран", "Ожидание выбора элемента"
        self.lbl_header_title.setText(title)
        self.lbl_header_subtitle.setText(sub)

    def set_procedure_viewmodel(self, procedure_vm: Optional[BaseProcedureViewModel]) -> None:
        """Привязка активной модели протокола для инспектирования параметров."""
        self.procedure_vm = procedure_vm
        for section in self._registry.get_all_sections():
            section.set_procedure_viewmodel(procedure_vm)

    def set_scene_viewmodel(self, scene_vm: Optional[SceneViewModel]) -> None:
        """Привязка модели сцены для доступа к узлам и контексту валидации."""
        self.scene_vm = scene_vm
        for section in self._registry.get_all_sections():
            section.set_scene_viewmodel(scene_vm)

    def set_target_viewmodel(self, vm: Optional[Any]) -> None:
        """Устанавливает целевую модель представления для инспекции."""
        if self.current_vm is vm:
            return

        if self.current_vm is not None:
            if self._is_node_vm_connected and isinstance(self.current_vm, NodeViewModel):
                self.current_vm.property_changed.disconnect(self._on_property_changed_externally)
                self._is_node_vm_connected = False
            elif self._is_changed_vm_connected and isinstance(
                self.current_vm,
                (BaseProcedureViewModel, BaseDataHandlerViewModel, DataManagerViewModel),
            ):
                self.current_vm.changed.disconnect(self._on_changed_vm_updated)
                self._is_changed_vm_connected = False

        self.current_vm = vm
        if self.current_vm is None:
            self.clear_selection()
            return

        if isinstance(self.current_vm, NodeViewModel):
            self.current_vm.property_changed.connect(self._on_property_changed_externally)
            self._is_node_vm_connected = True
        elif isinstance(self.current_vm, (BaseProcedureViewModel, BaseDataHandlerViewModel, DataManagerViewModel)):
            self.current_vm.changed.connect(self._on_changed_vm_updated)
            self._is_changed_vm_connected = True

        self.update_all_fields()

    def _on_changed_vm_updated(self) -> None:
        """Обновляет секции при внешнем сигнале changed, пропуская секции, инициировавшие изменение."""
        if self.current_vm is None:
            return
        self._update_header_banner()
        for section in self._registry.get_active_sections(self.current_vm):
            if not section._is_updating_ui:
                section.update_ui_from_vm()

    def clear_selection(self) -> None:
        """Сброс и скрытие всех секций при отсутствии выбранного объекта."""
        for section in self._registry.get_all_sections():
            section.unbind()
            section.setVisible(False)
        self.empty_state_label.setVisible(True)
        self._update_header_banner()

    def update_all_fields(self) -> None:
        """Синхронизация активных секций UI со значениями ViewModel."""
        if self.current_vm is None:
            self.clear_selection()
            return

        self.empty_state_label.setVisible(False)
        self._update_header_banner()
        active_sections = self._registry.get_active_sections(self.current_vm)
        for section in self._registry.get_all_sections():
            if section in active_sections:
                section.setVisible(True)
                section.setEnabled(True)
                section.bind_viewmodel(self.current_vm)
            else:
                section.unbind()
                section.setVisible(False)

        if isinstance(self.current_vm, NodeViewModel):
            self.volume_section.update_constraint_state(self.current_vm)

    def _on_property_changed_externally(self, prop_name: str, new_val: Any) -> None:
        """Трансляция событий изменения свойств активной модели в отображаемые секции."""
        if self.current_vm is None:
            return
        if prop_name == "name":
            self._update_header_banner()
        for section in self._registry.get_active_sections(self.current_vm):
            section.on_property_changed_externally(prop_name, new_val)

    def _on_section_binding_changed(self, prop_name: str, var_name: str) -> None:
        """Синхронизация между взаимосвязанными полями в разных секциях при смене привязки."""
        if self.current_vm is None:
            return
        for section in self._registry.get_active_sections(self.current_vm):
            section.on_property_changed_externally("bindings", None)


__all__ = [
    "PropertyInspector",
]

