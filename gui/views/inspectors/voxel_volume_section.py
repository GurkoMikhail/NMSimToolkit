"""
Секция параметров воксельного фантома (WoodcockVoxelVolume / VoxelVolumeViewModel).
"""
from typing import Any, Dict, Optional, Union

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import settings.database_setting as database_setting
from gui.models.distribution_import_params import ImportTargetKind
from gui.viewmodels.nodes.voxel_volume_vm import VoxelVolumeViewModel
from gui.viewport_3d.dicom_colormaps import get_available_colormaps
from gui.viewport_3d.material_palette import get_material_color
from gui.views.distribution_import_dialog import DistributionImportDialog
from gui.views.inspectors.base_section import BaseInspectorSection


class VoxelVolumeInspectorSection(BaseInspectorSection):
    """Секция настройки импорта фантомов, воксельного разрешения, палитры и таблицы NIST."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        """Инициализирует секцию параметров воксельного фантома."""
        super().__init__("Параметры фантома (DICOM / Voxel)", parent)

    def _init_ui(self) -> None:
        """Создает элементы управления файлом фантома, шагом вокселя, палитрой и таблицей NIST."""
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(8, 12, 8, 8)
        root_layout.setSpacing(6)

        form_layout = QFormLayout()
        form_layout.setContentsMargins(0, 0, 0, 2)
        form_layout.setHorizontalSpacing(8)
        form_layout.setVerticalSpacing(6)

        self.txt_voxel_path = QLineEdit()
        self.txt_voxel_path.setReadOnly(True)
        self.btn_browse_voxel = QPushButton("…")
        self.btn_browse_voxel.setFixedWidth(28)
        self.btn_browse_voxel.setToolTip("Выбрать файл воксельного фантома...")
        self.btn_browse_voxel.clicked.connect(self._on_browse_phantom_file)
        path_layout = QHBoxLayout()
        path_layout.setContentsMargins(0, 0, 0, 0)
        path_layout.setSpacing(4)
        path_layout.addWidget(self.txt_voxel_path, 1)
        path_layout.addWidget(self.btn_browse_voxel, 0)
        form_layout.addRow("Файл фантома:", path_layout)

        self.lbl_voxel_shape = QLabel("–")
        form_layout.addRow("Разрешение:", self.lbl_voxel_shape)

        lbl_voxel_step = QLabel("Шаг вокселей X × Y × Z (мм):")
        lbl_voxel_step.setStyleSheet("color: #9ca3af; font-weight: 600; font-size: 11px;")
        form_layout.addRow(lbl_voxel_step)

        self.spin_voxel_size_x = self._create_voxel_spin()
        self.spin_voxel_size_y = self._create_voxel_spin()
        self.spin_voxel_size_z = self._create_voxel_spin()
        form_layout.addRow(
            self.create_vector_row(
                [
                    ("X", self.spin_voxel_size_x),
                    ("Y", self.spin_voxel_size_y),
                    ("Z", self.spin_voxel_size_z),
                ]
            )
        )

        self.combo_colormap = QComboBox()
        self.combo_colormap.addItem("Physical Materials")
        self.combo_colormap.addItems(get_available_colormaps())
        self.combo_colormap.currentTextChanged.connect(self._on_colormap_changed)
        form_layout.addRow("Палитра:", self.combo_colormap)

        self.slider_lod = QSlider(Qt.Orientation.Horizontal)
        self.slider_lod.setRange(1, 10)
        self.slider_lod.setValue(5)
        self.slider_lod.valueChanged.connect(self._on_lod_changed)
        form_layout.addRow("Детализация (LOD):", self.slider_lod)

        self.spin_opacity_thresh = QDoubleSpinBox()
        self.spin_opacity_thresh.setRange(0.0, 1.0)
        self.spin_opacity_thresh.setSingleStep(0.01)
        self.spin_opacity_thresh.setValue(0.05)
        self.spin_opacity_thresh.setToolTip("Порог отсечения фона (Air Cutoff)")
        self.spin_opacity_thresh.valueChanged.connect(self._on_opacity_threshold_changed)
        form_layout.addRow("Порог фона (Air):", self.spin_opacity_thresh)

        self.spin_max_opacity = QDoubleSpinBox()
        self.spin_max_opacity.setRange(0.0, 1.0)
        self.spin_max_opacity.setSingleStep(0.05)
        self.spin_max_opacity.setValue(0.40)
        self.spin_max_opacity.setToolTip("Максимальная непрозрачность вокселей (Opacity)")
        self.spin_max_opacity.valueChanged.connect(self._on_max_opacity_changed)
        form_layout.addRow("Непрозрачность:", self.spin_max_opacity)

        self.combo_opacity_preset = QComboBox()
        for preset_label, preset_id in (
            ("Отсечение фона (Air)", "air_cutoff"),
            ("Линейный (Linear)", "linear"),
            ("Мягкие ткани (Tissue)", "soft_tissue"),
            ("Рентген (X-Ray)", "xray_translucent"),
            ("Ступенчатый (Step)", "step"),
        ):
            self.combo_opacity_preset.addItem(preset_label, preset_id)
        self.combo_opacity_preset.currentIndexChanged.connect(self._on_opacity_preset_changed)
        form_layout.addRow("Профиль прозр.:", self.combo_opacity_preset)
        root_layout.addLayout(form_layout)

        lbl_materials = QLabel("Сопоставление материалов NIST:")
        lbl_materials.setStyleSheet("color: #9ca3af; font-weight: 600; font-size: 11px;")
        root_layout.addWidget(lbl_materials)

        self.tbl_material_mapping = QTableWidget()
        self.tbl_material_mapping.setColumnCount(3)
        self.tbl_material_mapping.setHorizontalHeaderLabels(["ID", "Цвет", "Материал NIST"])
        self.tbl_material_mapping.verticalHeader().setVisible(False)
        self.tbl_material_mapping.verticalHeader().setDefaultSectionSize(28)
        self.tbl_material_mapping.horizontalHeader().setMinimumSectionSize(32)
        self.tbl_material_mapping.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.tbl_material_mapping.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        self.tbl_material_mapping.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.Stretch
        )
        self.tbl_material_mapping.setMinimumHeight(130)
        root_layout.addWidget(self.tbl_material_mapping)

    def _create_voxel_spin(self) -> QDoubleSpinBox:
        """Создает спинбокс для размера вокселя по одной из осей."""
        spin = QDoubleSpinBox()
        spin.setRange(0.01, 100.0)
        spin.setSingleStep(0.5)
        spin.setValue(4.0)
        spin.setSuffix(" мм")
        spin.valueChanged.connect(self._on_voxel_size_changed)
        return spin

    def can_handle(self, view_model: Any) -> bool:
        """Проверяет, является ли модель представления воксельным фантомом VoxelVolumeViewModel."""
        return isinstance(view_model, VoxelVolumeViewModel)

    def unbind(self) -> None:
        """Очищает таблицу сопоставления материалов при отвязке модели представления."""
        super().unbind()
        self.tbl_material_mapping.setRowCount(0)

    def update_ui_from_vm(self) -> None:
        """Синхронизирует все поля секции с текущей моделью VoxelVolumeViewModel."""
        view_model = self._current_vm
        if not isinstance(view_model, VoxelVolumeViewModel):
            return

        old_state = self._is_updating_ui
        self._is_updating_ui = True
        try:
            self.txt_voxel_path.setText(str(view_model.file_path))
            self.lbl_voxel_shape.setText(
                f"{view_model.dimensions[0]} × {view_model.dimensions[1]} × {view_model.dimensions[2]}"
            )
            if len(view_model.voxel_size) >= 3:
                self.spin_voxel_size_x.setValue(float(view_model.voxel_size[0]))
                self.spin_voxel_size_y.setValue(float(view_model.voxel_size[1]))
                self.spin_voxel_size_z.setValue(float(view_model.voxel_size[2]))
            colormap_index = self.combo_colormap.findText(view_model.colormap_name)
            if colormap_index >= 0:
                self.combo_colormap.setCurrentIndex(colormap_index)
            self._update_voxel_opacity_controls_state(view_model.colormap_name)
            self.slider_lod.setValue(int(round(float(view_model.lod_factor) * 5.0)))
            self.spin_opacity_thresh.setValue(float(view_model.opacity_threshold))
            self.spin_max_opacity.setValue(float(view_model.max_opacity))
            preset_idx = self.combo_opacity_preset.findData(view_model.opacity_preset)
            if preset_idx >= 0:
                self.combo_opacity_preset.setCurrentIndex(preset_idx)
            self._update_material_mapping_table()
        finally:
            self._is_updating_ui = old_state

    def on_property_changed_externally(self, prop_name: str, new_val: Any) -> None:
        """Точечно обновляет поля секции при внешнем изменении свойств VoxelVolumeViewModel."""
        if not isinstance(self._current_vm, VoxelVolumeViewModel):
            return

        self._is_updating_ui = True
        try:
            if prop_name == "colormap_name":
                colormap_index = self.combo_colormap.findText(str(new_val))
                if colormap_index >= 0:
                    self.combo_colormap.setCurrentIndex(colormap_index)
                    self._update_voxel_opacity_controls_state(str(new_val))
            elif prop_name == "opacity_threshold":
                self.spin_opacity_thresh.setValue(float(new_val))
            elif prop_name == "max_opacity":
                self.spin_max_opacity.setValue(float(new_val))
            elif prop_name == "lod_factor":
                self.slider_lod.setValue(int(round(float(new_val) * 5.0)))
            elif prop_name == "file_path":
                dims = self._current_vm.dimensions
                self.txt_voxel_path.setText(str(new_val))
                self.lbl_voxel_shape.setText(f"{dims[0]} × {dims[1]} × {dims[2]}")
            elif prop_name == "material_distribution":
                self._update_material_mapping_table()
            elif prop_name == "voxel_size":
                self._update_voxel_size_fields(new_val)
        finally:
            self._is_updating_ui = False

    def _update_voxel_size_fields(self, new_val: Any) -> None:
        """Обновляет три спинбокса шага вокселей по осям X, Y, Z."""
        if not isinstance(self._current_vm, VoxelVolumeViewModel):
            return
        volume_size = new_val if isinstance(new_val, (list, tuple, np.ndarray)) else self._current_vm.voxel_size
        if len(volume_size) >= 3:
            self._is_updating_ui = True
            try:
                self.spin_voxel_size_x.setValue(float(volume_size[0]))
                self.spin_voxel_size_y.setValue(float(volume_size[1]))
                self.spin_voxel_size_z.setValue(float(volume_size[2]))
            finally:
                self._is_updating_ui = False

    def _update_voxel_opacity_controls_state(self, colormap_name: str) -> None:
        """Включает или отключает элементы настройки прозрачности в зависимости от палитры."""
        is_physical_mode = (str(colormap_name) == "Physical Materials")
        self.spin_opacity_thresh.setEnabled(not is_physical_mode)
        self.spin_max_opacity.setEnabled(not is_physical_mode)
        self.combo_opacity_preset.setEnabled(not is_physical_mode)

    def _on_colormap_changed(self, cmap_name: str) -> None:
        """Обрабатывает выбор цветовой палитры отображения воксельного фантома."""
        if self._is_updating_ui or not isinstance(self._current_vm, VoxelVolumeViewModel):
            return
        self._current_vm.colormap_name = cmap_name
        self._update_voxel_opacity_controls_state(cmap_name)

    def _on_lod_changed(self, value: int) -> None:
        """Обрабатывает изменение ползунка уровня детализации (LOD)."""
        if self._is_updating_ui or not isinstance(self._current_vm, VoxelVolumeViewModel):
            return
        self._current_vm.lod_factor = float(value) / 5.0

    def _on_opacity_threshold_changed(self, value: float) -> None:
        """Обрабатывает изменение порога отсечения воздуха (Air Cutoff)."""
        if self._is_updating_ui or not isinstance(self._current_vm, VoxelVolumeViewModel):
            return
        self._current_vm.opacity_threshold = float(value)

    def _on_max_opacity_changed(self, value: float) -> None:
        """Обрабатывает изменение максимальной непрозрачности вокселей."""
        if self._is_updating_ui or not isinstance(self._current_vm, VoxelVolumeViewModel):
            return
        self._current_vm.max_opacity = float(value)

    def _on_opacity_preset_changed(self, index: int) -> None:
        """Обрабатывает смену пресета кривой непрозрачности."""
        if self._is_updating_ui or not isinstance(self._current_vm, VoxelVolumeViewModel):
            return
        preset = self.combo_opacity_preset.currentData() or "air_cutoff"
        self._current_vm.opacity_preset = str(preset)

    def _on_voxel_size_changed(self) -> None:
        """Передает измененные размеры вокселя (X, Y, Z) в модель представления."""
        if self._is_updating_ui or not isinstance(self._current_vm, VoxelVolumeViewModel):
            return
        self._current_vm.voxel_size = (
            float(self.spin_voxel_size_x.value()),
            float(self.spin_voxel_size_y.value()),
            float(self.spin_voxel_size_z.value()),
        )

    def _on_browse_phantom_file(self) -> None:
        """Диалог выбора и загрузки файла 3D-распределения воксельного фантома."""
        if not isinstance(self._current_vm, VoxelVolumeViewModel):
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выбрать файл воксельного фантома",
            "",
            "Файлы данных (*.npy *.dat *.raw *.bin *.h5);;Все файлы (*.*)",
        )
        if not path:
            return

        dialog = DistributionImportDialog(
            parent=self,
            file_path=path,
            target_kind=ImportTargetKind.PHANTOM,
            default_voxel_size=self._current_vm.voxel_size,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            params = dialog.get_parameters()
            file_path_str = str(params.file_path)
            self.txt_voxel_path.setText(file_path_str)
            success = self._current_vm.reload_distribution(
                path=file_path_str,
                shape=params.shape,
                order=params.order,
                dtype=params.dtype,
                encoding=params.encoding,
                voxel_size=params.voxel_size,
                mapping=params.material_mapping,
                fill_value=params.fill_value,
            )
            if success:
                if isinstance(params.voxel_size, tuple):
                    voxel_x, voxel_y, voxel_z = (
                        float(params.voxel_size[0]),
                        float(params.voxel_size[1]),
                        float(params.voxel_size[2]),
                    )
                else:
                    scalar_voxel = float(params.voxel_size)
                    voxel_x, voxel_y, voxel_z = scalar_voxel, scalar_voxel, scalar_voxel

                self._is_updating_ui = True
                try:
                    self.spin_voxel_size_x.setValue(voxel_x)
                    self.spin_voxel_size_y.setValue(voxel_y)
                    self.spin_voxel_size_z.setValue(voxel_z)
                    dims = self._current_vm.dimensions
                    self.lbl_voxel_shape.setText(f"{dims[0]} × {dims[1]} × {dims[2]}")
                finally:
                    self._is_updating_ui = False

                if self._scene_vm is not None:
                    mapping_for_scene: Optional[Dict[float, Union[str, float]]] = (
                        dict(params.material_mapping) if params.material_mapping is not None else None
                    )
                    self._scene_vm.update_distribution_path(
                        self._current_vm.core_node,
                        file_path_str,
                        mapping=mapping_for_scene,
                        order=params.order,
                        encoding=params.encoding,
                        dtype=params.dtype,
                        fill_value=params.fill_value,
                    )
                self._update_material_mapping_table()

    def _on_mapping_material_changed(self, material_id: int, material_name: str) -> None:
        """Обработчик смены материала NIST в строке таблицы маппинга фантома по принципу LBYL."""
        if self._is_updating_ui or not isinstance(self._current_vm, VoxelVolumeViewModel):
            return
        if material_id < 0 or material_id >= len(self._current_vm.material_list):
            return
        if material_name != "Vacuum" and material_name not in database_setting.material_database:
            return
        self._is_updating_ui = True
        try:
            self._current_vm.set_material_mapping(material_id, material_name)
        finally:
            self._is_updating_ui = False
        color_item = self.tbl_material_mapping.item(material_id, 1)
        if color_item is not None:
            red, green, blue = get_material_color(material_name)
            color_item.setBackground(QBrush(QColor.fromRgbF(red, green, blue)))
        if self._scene_vm is not None:
            mapping_dict: Dict[float, Union[str, float]] = {
                float(idx): mat.name
                for idx, mat in enumerate(self._current_vm.material_list)
            }
            self._scene_vm.update_distribution_mapping(self._current_vm.core_node, mapping_dict)

    def _update_material_mapping_table(self) -> None:
        """Заполнение таблицы сопоставления дискретных ID фантома материалам базы NIST."""
        if not isinstance(self._current_vm, VoxelVolumeViewModel):
            self.tbl_material_mapping.setRowCount(0)
            return
        materials = self._current_vm.material_list
        all_materials = sorted(database_setting.material_database.keys())
        self.tbl_material_mapping.blockSignals(True)
        try:
            self.tbl_material_mapping.setRowCount(len(materials))
            for material_id, material in enumerate(materials):
                id_item = QTableWidgetItem(str(material_id))
                id_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                id_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                self.tbl_material_mapping.setItem(material_id, 0, id_item)

                color_item = QTableWidgetItem()
                red, green, blue = get_material_color(material.name)
                color_item.setBackground(QBrush(QColor.fromRgbF(red, green, blue)))
                color_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                self.tbl_material_mapping.setItem(material_id, 1, color_item)

                material_combo = QComboBox()
                material_combo.setSizeAdjustPolicy(
                    QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
                )
                material_combo.setMinimumContentsLength(6)
                combo_view = material_combo.view()
                if combo_view is not None:
                    combo_view.setMinimumWidth(220)
                material_combo.addItems(all_materials)
                found_index = material_combo.findText(material.name)
                if found_index >= 0:
                    material_combo.setCurrentIndex(found_index)
                material_combo.currentTextChanged.connect(
                    lambda text, target_material_id=material_id: self._on_mapping_material_changed(
                        target_material_id, text
                    )
                )
                self.tbl_material_mapping.setCellWidget(material_id, 2, material_combo)
        finally:
            self.tbl_material_mapping.blockSignals(False)


__all__ = ["VoxelVolumeInspectorSection"]
