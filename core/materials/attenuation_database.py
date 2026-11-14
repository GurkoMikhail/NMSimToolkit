"""
Модуль базы данных массовых коэффициентов ослабления (MAC) по таблицам NIST XCOM.
"""

from pathlib import Path
from typing import Any, Dict, Iterable, NamedTuple, Tuple

import h5py
import hepunits as units
import numpy as np
from numpy.typing import NDArray

from core.materials.atomic_properties import element_symbol
from core.materials.materials import Material
from core.other.typing_definitions import Float, Index

_TABLES_DIR = Path(__file__).resolve().parents[2] / "tables"

EADL_DESIGNATOR_TO_LABEL: Dict[int, str] = {
    1: "K",
    3: "L1",
    5: "L2",
    6: "L3",
    8: "M1",
    10: "M2",
    11: "M3",
    13: "M4",
    14: "M5",
    16: "N1",
    18: "N2",
    19: "N3",
    21: "N4",
    22: "N5",
    24: "N6",
    25: "N7",
    27: "O1",
    29: "O2",
    30: "O3",
    32: "O4",
    33: "O5",
    35: "O6",
    36: "O7",
    41: "P1",
    43: "P2",
    44: "P3",
    46: "P4",
    47: "P5",
    58: "Q1",
}
EADL_LABEL_TO_DESIGNATOR: Dict[str, int] = {
    label: designator for designator, label in EADL_DESIGNATOR_TO_LABEL.items()
}

SCHEMA_VERSION: str = "2.2"

RELAXATION_DATASET_NAMES: Tuple[str, ...] = (
    "subshell_label",
    "subshell_designator",
    "binding_energy",
    "subshell_fraction",
    "fluorescence_yield",
    "decay_constant",
    "rad_offsets",
    "rad_vacancy_designator",
    "rad_energy",
    "rad_probability",
    "auger_offsets",
    "auger_vacancy_primary",
    "auger_vacancy_secondary",
    "auger_energy",
    "auger_probability",
)


class ElementRelaxationData(NamedTuple):
    """
    Табличные параметры атомной релаксации и парциальных фотоионизационных весов химического элемента
    (гибридная схема NIST XCOM Edges + ENDF/B-VIII.0 EADL + EPDL).
    Подоболочки упорядочены по строгому возрастанию энергии связи binding_energy (в МэВ).
    """

    subshell_label: NDArray[np.str_]
    subshell_designator: NDArray[np.int32]
    binding_energy: NDArray[Float]
    subshell_fraction: NDArray[Float]
    fluorescence_yield: NDArray[Float]
    decay_constant: NDArray[Float]
    rad_offsets: NDArray[Index]
    rad_vacancy_designator: NDArray[np.int32]
    rad_energy: NDArray[Float]
    rad_probability: NDArray[Float]
    auger_offsets: NDArray[Index]
    auger_vacancy_primary: NDArray[np.int32]
    auger_vacancy_secondary: NDArray[np.int32]
    auger_energy: NDArray[Float]
    auger_probability: NDArray[Float]

processes_names: Dict[str, str] = {
    'Photoelectric absorption': 'PhotoelectricEffect',
    'Incoherent scattering': 'ComptonScattering',
    'Coherent scattering': 'CoherentScattering',
}
processes_dtype = np.dtype([(name, Float) for name in processes_names.values()])
MAC_dtype = np.dtype([('Energy', Float), ('Coefficient', processes_dtype)])


def _interpolate_element_on_material_grid(
    material_energy: NDArray[Float],
    element_energy: NDArray[Float],
    element_coeff: NDArray[Float],
) -> NDArray[Float]:
    """
    Вычисляет массовый коэффициент ослабления отдельного элемента на объединенной сетке материала
    методом векторизованной кусочной log-log интерполяции между краями поглощения с учетом
    односторонних пределов на парах узлов краев.
    """
    mat_size = material_energy.size
    el_size = element_energy.size
    if mat_size == 0:
        return np.empty(0, dtype=Float)
    if el_size == 0:
        raise ValueError("Таблица элемента для интерполяции пуста.")

    node_indices = np.arange(mat_size, dtype=Index)
    mat_left_pos = np.searchsorted(material_energy, material_energy, side='left')
    offset = node_indices - mat_left_pos

    left_pos = np.searchsorted(element_energy, material_energy, side='left')
    right_pos = np.searchsorted(element_energy, material_energy, side='right')
    multiplicity = right_pos - left_pos

    result = np.zeros(mat_size, dtype=Float)

    mult_edge = multiplicity >= 2
    if np.any(mult_edge):
        edge_idx = np.where(offset == 0, left_pos, right_pos - 1)
        result[mult_edge] = element_coeff[edge_idx[mult_edge]]

    mult_single = multiplicity == 1
    if np.any(mult_single):
        result[mult_single] = element_coeff[left_pos[mult_single]]

    interp_mask = multiplicity == 0
    if np.any(interp_mask):
        below_mask = interp_mask & (right_pos <= 0)
        if np.any(below_mask):
            result[below_mask] = element_coeff[0]

        above_mask = interp_mask & (right_pos >= el_size)
        if np.any(above_mask):
            result[above_mask] = element_coeff[el_size - 1]

        mid_mask = interp_mask & (right_pos > 0) & (right_pos < el_size)
        if np.any(mid_mask):
            r_mid = right_pos[mid_mask]
            qe = material_energy[mid_mask]
            e0 = element_energy[r_mid - 1]
            e1 = element_energy[r_mid]
            v0 = element_coeff[r_mid - 1]
            v1 = element_coeff[r_mid]

            mid_res = np.empty(qe.size, dtype=Float)
            log_mask = (v0 > 0.0) & (v1 > 0.0) & (e0 > 0.0) & (e1 > e0)
            if np.any(log_mask):
                log_e0 = np.log(e0[log_mask])
                log_e1 = np.log(e1[log_mask])
                log_v0 = np.log(v0[log_mask])
                log_v1 = np.log(v1[log_mask])
                log_frac = (np.log(qe[log_mask]) - log_e0) / (log_e1 - log_e0)
                mid_res[log_mask] = np.exp(log_v0 + log_frac * (log_v1 - log_v0))

            lin_mask = (~log_mask) & (e1 > e0)
            if np.any(lin_mask):
                lin_frac = (qe[lin_mask] - e0[lin_mask]) / (e1[lin_mask] - e0[lin_mask])
                mid_res[lin_mask] = v0[lin_mask] + lin_frac * (v1[lin_mask] - v0[lin_mask])

            const_mask = (~log_mask) & (~lin_mask)
            if np.any(const_mask):
                mid_res[const_mask] = v0[const_mask]

            result[mid_mask] = mid_res

    return result


class AttenuationDataBase(Dict[Material, NDArray[Any]]):
    """База данных массовых коэффициентов ослабления для материалов и химических элементов."""

    _base_name: str
    _elements_MAC: Dict[str, NDArray[Any]]
    _elements_edges: Dict[str, Tuple[NDArray[Float], NDArray[np.str_]]]
    _elements_relaxation: Dict[str, ElementRelaxationData]
    _material_element_macs: Dict[Material, Tuple[NDArray[Float], Dict[str, NDArray[Float]]]]
    _energy_range: NDArray[Float]

    def __init__(self, base_name: str = 'NIST XCOM Elements MAC') -> None:
        super().__init__()
        self._base_name = base_name
        self._elements_MAC = {}
        self._elements_edges = {}
        self._elements_relaxation = {}
        self._material_element_macs = {}
        self._energy_range = np.array([1.0 * units.keV, 20.0 * units.MeV], dtype=Float)
        self._load_elements_MAC()

    @property
    def base_name(self) -> str:
        """Имя файла HDF5-базы массовых коэффициентов ослабления."""
        return self._base_name

    @base_name.setter
    def base_name(self, value: str) -> None:
        self._base_name = value
        self._load_elements_MAC()

    @property
    def energy_range(self) -> NDArray[Float]:
        """Канонический энергетический диапазон загруженной базы данных сечений."""
        return self._energy_range

    @property
    def elements_MAC(self) -> Dict[str, NDArray[Any]]:
        """Словарь таблиц массовых коэффициентов ослабления химических элементов."""
        return self._elements_MAC

    @property
    def elements_edges(self) -> Dict[str, Tuple[NDArray[Float], NDArray[np.str_]]]:
        """Словарь краев поглощения химических элементов: {символ: (energies, labels)}."""
        return self._elements_edges

    @property
    def elements_relaxation(self) -> Dict[str, ElementRelaxationData]:
        """Словарь таблиц атомной релаксации химических элементов: {символ: ElementRelaxationData}."""
        return self._elements_relaxation

    @staticmethod
    def _resolve_element_symbol(element: int | str) -> str:
        """Преобразует атомный номер Z или химический символ в каноническую строку символа элемента."""
        if isinstance(element, (int, np.integer)):
            atomic_z = int(element)
            if atomic_z not in element_symbol:
                raise ValueError(f"Неизвестный атомный номер элемента: Z={atomic_z}.")
            return element_symbol[atomic_z]
        if isinstance(element, str):
            return element
        raise TypeError(
            f"Аргумент element должен быть атомным номером (int) или символом (str), получено: {type(element)}."
        )

    def get_element_edges(self, element: int | str) -> Tuple[NDArray[Float], NDArray[np.str_]]:
        """
        Возвращает кортеж (edge_energies, edge_labels) краев поглощения для элемента
        по атомному номеру Z или химическому символу.
        """
        symbol = self._resolve_element_symbol(element)
        if symbol not in self._elements_edges:
            raise ValueError(f"Химический элемент '{symbol}' отсутствует в базе краев поглощения.")
        return self._elements_edges[symbol]

    def get_element_relaxation(self, element: int | str) -> ElementRelaxationData:
        """
        Возвращает структуру ElementRelaxationData с параметрами атомной релаксации и парциальных долей
        подоболочек для элемента по атомному номеру Z или химическому символу.
        """
        symbol = self._resolve_element_symbol(element)
        if symbol not in self._elements_relaxation:
            raise ValueError(f"Химический элемент '{symbol}' отсутствует в базе атомной релаксации.")
        return self._elements_relaxation[symbol]

    @staticmethod
    def _validate_and_extract_relaxation(
        element: str,
        element_group: Any,
        num_energies: int,
    ) -> ElementRelaxationData:
        """
        Проверяет наличие подгруппы 'Relaxation' и обязательных датасетов элемента в HDF5
        и извлекает массивы в структуру ElementRelaxationData.
        """
        if 'Relaxation' not in element_group or not isinstance(element_group['Relaxation'], h5py.Group):
            raise ValueError(f"В группе элемента '{element}' отсутствует обязательная подгруппа 'Relaxation'.")

        rel_group = element_group['Relaxation']
        for ds_name in RELAXATION_DATASET_NAMES:
            if ds_name not in rel_group:
                raise ValueError(
                    f"В подгруппе 'Relaxation' элемента '{element}' отсутствует обязательный датасет '{ds_name}'."
                )

        raw_subshell_labels = rel_group['subshell_label'][:]
        subshell_label = np.asarray(
            [
                lbl.decode('utf-8') if isinstance(lbl, (bytes, np.bytes_)) else str(lbl)
                for lbl in raw_subshell_labels
            ],
            dtype=np.str_,
        )
        binding_energy = np.asarray(rel_group['binding_energy'][:], dtype=Float)
        num_shells = int(binding_energy.size)
        subshell_fraction = np.asarray(rel_group['subshell_fraction'][:], dtype=Float)
        expected_shape = (num_energies, num_shells)
        if subshell_fraction.shape != expected_shape:
            raise ValueError(
                f"Неверная форма 'subshell_fraction' для элемента '{element}': "
                f"ожидалась {expected_shape}, получена {subshell_fraction.shape}."
            )
        if not np.all(np.isfinite(subshell_fraction)) or np.any(subshell_fraction < 0.0):
            raise ValueError(
                f"Массив 'subshell_fraction' элемента '{element}' содержит отрицательные или нечисловые значения."
            )
        if num_shells > 0 and np.any(np.sum(subshell_fraction, axis=1) > 1.0 + 1e-12):
            raise ValueError(
                f"Сумма долей подоболочек 'subshell_fraction' элемента '{element}' превышает 1.0."
            )

        return ElementRelaxationData(
            subshell_label=subshell_label,
            subshell_designator=np.asarray(rel_group['subshell_designator'][:], dtype=np.int32),
            binding_energy=binding_energy,
            subshell_fraction=subshell_fraction,
            fluorescence_yield=np.asarray(rel_group['fluorescence_yield'][:], dtype=Float),
            decay_constant=np.asarray(rel_group['decay_constant'][:], dtype=Float),
            rad_offsets=np.asarray(rel_group['rad_offsets'][:], dtype=Index),
            rad_vacancy_designator=np.asarray(rel_group['rad_vacancy_designator'][:], dtype=np.int32),
            rad_energy=np.asarray(rel_group['rad_energy'][:], dtype=Float),
            rad_probability=np.asarray(rel_group['rad_probability'][:], dtype=Float),
            auger_offsets=np.asarray(rel_group['auger_offsets'][:], dtype=Index),
            auger_vacancy_primary=np.asarray(rel_group['auger_vacancy_primary'][:], dtype=np.int32),
            auger_vacancy_secondary=np.asarray(rel_group['auger_vacancy_secondary'][:], dtype=np.int32),
            auger_energy=np.asarray(rel_group['auger_energy'][:], dtype=Float),
            auger_probability=np.asarray(rel_group['auger_probability'][:], dtype=Float),
        )

    @staticmethod
    def _validate_and_extract_element(
        element: str,
        element_group: Any,
    ) -> Tuple[NDArray[Any], NDArray[Float], NDArray[np.str_], ElementRelaxationData]:
        """
        Валидирует схему группы элемента в HDF5 (монотонность сетки, наличие и согласованность
        подгрупп Edges и Relaxation, скачки фотоэффекта на краях) и возвращает структурированный
        массив MAC_dtype вместе с метаданными краев и атомной релаксации.
        """
        if not isinstance(element_group, h5py.Group):
            raise ValueError(f"Объект '{element}' в HDF5-базе не является группой h5py.Group.")

        if 'Energy' not in element_group:
            raise ValueError(f"В группе элемента '{element}' отсутствует обязательный датасет 'Energy'.")

        if 'Edges' not in element_group or not isinstance(element_group['Edges'], h5py.Group):
            raise ValueError(f"В группе элемента '{element}' отсутствует обязательная подгруппа 'Edges'.")

        edges_group = element_group['Edges']
        if 'energy' not in edges_group or 'label' not in edges_group:
            raise ValueError(
                f"В подгруппе 'Edges' элемента '{element}' должны присутствовать датасеты 'energy' и 'label'."
            )

        energy = np.asarray(element_group['Energy'][:], dtype=Float)
        if energy.ndim != 1 or energy.size < 2:
            raise ValueError(
                f"Сетка энергий элемента '{element}' должна быть одномерным массивом длины >= 2."
            )
        if not np.all(np.isfinite(energy)) or float(energy[0]) <= 0.0:
            raise ValueError(
                f"Сетка энергий элемента '{element}' должна содержать строго положительные конечные числа."
            )

        if np.any(np.diff(energy) < 0.0):
            raise ValueError(f"Сетка энергий элемента '{element}' не является монотонно неубывающей.")

        unique_energies, counts = np.unique(energy, return_counts=True)

        edge_energy = np.asarray(edges_group['energy'][:], dtype=Float)
        raw_labels = edges_group['label'][:]
        edge_label = np.asarray(
            [lbl.decode('utf-8') if isinstance(lbl, (bytes, np.bytes_)) else str(lbl) for lbl in raw_labels],
            dtype=np.str_,
        )

        if edge_energy.ndim != 1 or edge_label.ndim != 1 or edge_energy.size != edge_label.size:
            raise ValueError(
                f"Датасеты 'Edges/energy' и 'Edges/label' элемента '{element}' имеют несогласованные размеры."
            )
        if edge_energy.size > 1 and np.any(np.diff(edge_energy) <= 0.0):
            raise ValueError(f"Массив 'Edges/energy' элемента '{element}' должен строго возрастать.")

        duplicate_energies = unique_energies[counts >= 2]
        if duplicate_energies.size != edge_energy.size or not np.allclose(
            duplicate_energies, edge_energy, rtol=1e-12, atol=0.0
        ):
            raise ValueError(
                f"Дублирующиеся узлы краев в 'Energy' элемента '{element}' не совпадают с 'Edges/energy'."
            )

        mapped_processes: Dict[str, NDArray[Float]] = {}
        for hdf_name, internal_name in processes_names.items():
            if hdf_name not in element_group:
                raise ValueError(
                    f"В группе элемента '{element}' отсутствует обязательный датасет процесса '{hdf_name}'."
                )
            proc_arr = np.asarray(element_group[hdf_name][:], dtype=Float)
            if proc_arr.ndim != 1 or proc_arr.size != energy.size:
                raise ValueError(
                    f"Размер датасета '{hdf_name}' элемента '{element}' ({proc_arr.shape}) "
                    f"не совпадает с размером сетки 'Energy' ({energy.shape})."
                )
            if not np.all(np.isfinite(proc_arr)) or np.any(proc_arr < 0.0):
                raise ValueError(
                    f"Значения процесса '{hdf_name}' элемента '{element}' должны быть конечными и неотрицательными."
                )
            mapped_processes[internal_name] = proc_arr

        pe_values = mapped_processes['PhotoelectricEffect']
        for edge_val in duplicate_energies:
            left_pos = int(np.searchsorted(energy, edge_val, side='left'))
            right_pos = int(np.searchsorted(energy, edge_val, side='right'))
            if np.any(pe_values[left_pos + 1 : right_pos] <= pe_values[left_pos]):
                raise ValueError(
                    f"На паре узлов края E={edge_val} элемента '{element}' значение выше края "
                    f"({pe_values[right_pos - 1]}) должно быть строго больше значения ниже края ({pe_values[left_pos]})."
                )

        relaxation_data = AttenuationDataBase._validate_and_extract_relaxation(
            element=element,
            element_group=element_group,
            num_energies=int(energy.size),
        )

        mac_table: NDArray[Any] = np.zeros(energy.size, dtype=MAC_dtype)
        mac_table['Energy'] = energy
        for process_name, value in mapped_processes.items():
            mac_table['Coefficient'][process_name] = value

        return mac_table, edge_energy, edge_label, relaxation_data

    def _load_elements_MAC(self) -> None:
        candidate_path = Path(self._base_name)
        if candidate_path.suffix == '.h5' and candidate_path.is_file():
            table_path = candidate_path
        else:
            table_path = _TABLES_DIR / f'{self._base_name}.h5'
        if not table_path.is_file():
            raise ValueError(f"Файл базы данных коэффициентов ослабления не найден: '{table_path}'.")

        loaded_mac: Dict[str, NDArray[Any]] = {}
        loaded_edges: Dict[str, Tuple[NDArray[Float], NDArray[np.str_]]] = {}
        loaded_relaxation: Dict[str, ElementRelaxationData] = {}
        min_energies = []
        max_energies = []

        with h5py.File(table_path, 'r') as file:
            if 'schema_version' in file.attrs:
                raw_version = file.attrs['schema_version']
                file_version = (
                    raw_version.decode('utf-8') if isinstance(raw_version, (bytes, np.bytes_)) else str(raw_version)
                )
                if file_version != SCHEMA_VERSION:
                    raise ValueError(
                        f"Несовместимая версия схемы HDF5-базы '{table_path}': "
                        f"ожидалась '{SCHEMA_VERSION}', получена '{file_version}'."
                    )

            if len(file.keys()) == 0:
                raise ValueError(f"Файл базы данных '{table_path}' не содержит групп элементов.")

            for element, element_group in file.items():
                element_name = str(element)
                mac_table, edge_energy, edge_label, relaxation_data = self._validate_and_extract_element(
                    element_name, element_group
                )
                loaded_mac[element_name] = mac_table
                loaded_edges[element_name] = (edge_energy, edge_label)
                loaded_relaxation[element_name] = relaxation_data
                min_energies.append(float(mac_table['Energy'][0]))
                max_energies.append(float(mac_table['Energy'][-1]))

            if 'energy_range' in file.attrs:
                attr_range = np.asarray(file.attrs['energy_range'], dtype=Float)
                if attr_range.shape != (2,) or attr_range[0] <= 0.0 or attr_range[0] >= attr_range[1]:
                    raise ValueError(f"Некорректный атрибут 'energy_range' в файле '{table_path}'.")
                self._energy_range = attr_range
            else:
                self._energy_range = np.array([max(min_energies), min(max_energies)], dtype=Float)

        self.clear()
        self._material_element_macs.clear()
        self._elements_MAC = loaded_mac
        self._elements_edges = loaded_edges
        self._elements_relaxation = loaded_relaxation

    def __contains__(self, key: object) -> bool:
        """Проверяет, поддерживается ли материал базой сечений (в кэше или лениво)."""
        if super().__contains__(key):
            return True
        if not isinstance(key, Material) or len(key.composition_dict) == 0:
            return False
        return all(element in self._elements_MAC for element in key.composition_dict.keys())

    def __missing__(self, material: Material) -> NDArray[Any]:
        """Лениво интерполирует и кэширует таблицу ослабления для материала по первому обращению."""
        if not isinstance(material, Material):
            raise KeyError(material)
        self.add_material(material)
        return self[material]

    def add_materials(self, materials: Iterable[Material]) -> None:
        """Пакетно добавляет коллекцию материалов в базу данных."""
        for mat in materials:
            self.add_material(mat)

    def add_material(self, material: Material) -> None:
        """Добавляет единичный материал в базу данных коэффициентов ослабления."""
        comp_items = list(material.composition_dict.items())
        num_elements = len(comp_items)
        if num_elements == 0:
            raise ValueError(f"Материал '{material.name}' имеет пустой элементный состав.")

        process_field_names = tuple(processes_names.values())
        max_multiplicity: Dict[float, int] = {}

        for element, _ in comp_items:
            if element not in self._elements_MAC:
                raise ValueError(
                    f"Химический элемент '{element}' материала '{material.name}' отсутствует в базе сечений."
                )
            el_energy = self._elements_MAC[element]['Energy']
            unique_vals, counts = np.unique(el_energy, return_counts=True)
            for e_val, count in zip(unique_vals, counts):
                key_val = float(e_val)
                prev_count = max_multiplicity.get(key_val, 0)
                if int(count) > prev_count:
                    max_multiplicity[key_val] = int(count)

        merged_energy_list = []
        for e_val in sorted(max_multiplicity.keys()):
            for _ in range(max_multiplicity[e_val]):
                merged_energy_list.append(e_val)

        array_of_energy = np.asarray(merged_energy_list, dtype=Float)
        array_of_mac: NDArray[Any] = np.zeros(array_of_energy.size, dtype=MAC_dtype)
        array_of_mac['Energy'] = array_of_energy

        element_macs_by_process: Dict[str, NDArray[Float]] = {}
        for process_name in process_field_names:
            elem_mac_matrix = np.zeros((array_of_energy.size, num_elements), dtype=Float)
            total_coeff = np.zeros(array_of_energy.size, dtype=Float)
            for elem_offset, (element, weight) in enumerate(comp_items):
                el_table = self._elements_MAC[element]
                interpolated_el = _interpolate_element_on_material_grid(
                    array_of_energy,
                    el_table['Energy'],
                    el_table['Coefficient'][process_name],
                )
                elem_mac_matrix[:, elem_offset] = interpolated_el
                total_coeff += Float(weight) * interpolated_el
            array_of_mac['Coefficient'][process_name] = total_coeff
            element_macs_by_process[process_name] = elem_mac_matrix

        self._material_element_macs[material] = (array_of_energy, element_macs_by_process)
        self[material] = array_of_mac

    def get_element_mac_matrix(
        self,
        material: Material,
        process_name: str,
        target_energy_grid: NDArray[Float],
    ) -> NDArray[Float]:
        """
        Возвращает матрицу поэлементных массовых коэффициентов ослабления формы
        (len(target_energy_grid), num_elements), повторно используя кэш add_material
        при совпадении полной сетки или её непрерывного среза.
        """
        if process_name not in processes_names.values():
            raise ValueError(f"Неизвестный физический процесс '{process_name}'.")

        if material not in self._material_element_macs:
            _ = self[material]

        full_grid, proc_map = self._material_element_macs[material]
        cached_matrix = proc_map[process_name]

        target_len = target_energy_grid.size
        if target_len == full_grid.size and np.array_equal(target_energy_grid, full_grid):
            return cached_matrix

        if target_len > 0 and full_grid.size >= target_len:
            left_lo = int(np.searchsorted(full_grid, target_energy_grid[0], side='left'))
            right_hi = int(np.searchsorted(full_grid, target_energy_grid[0], side='right'))
            for start_idx in range(left_lo, right_hi):
                end_idx = start_idx + target_len
                if end_idx <= full_grid.size and np.array_equal(full_grid[start_idx:end_idx], target_energy_grid):
                    return cached_matrix[start_idx:end_idx, :]

        comp_items = list(material.composition_dict.items())
        fallback_matrix = np.zeros((target_len, len(comp_items)), dtype=Float)
        for elem_offset, (element, _) in enumerate(comp_items):
            if element not in self._elements_MAC:
                raise ValueError(
                    f"Химический элемент '{element}' материала '{material.name}' отсутствует в базе сечений."
                )
            el_table = self._elements_MAC[element]
            fallback_matrix[:, elem_offset] = _interpolate_element_on_material_grid(
                target_energy_grid,
                el_table['Energy'],
                el_table['Coefficient'][process_name],
            )
        return fallback_matrix


__all__ = [
    "_interpolate_element_on_material_grid",
    "AttenuationDataBase",
    "EADL_DESIGNATOR_TO_LABEL",
    "EADL_LABEL_TO_DESIGNATOR",
    "ElementRelaxationData",
    "RELAXATION_DATASET_NAMES",
    "SCHEMA_VERSION",
    "processes_names",
    "processes_dtype",
    "MAC_dtype",
]