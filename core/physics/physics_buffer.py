"""
Модуль структур буфера физических данных сцены (PhysicsBuffer, ElementCSR и AtomicRelaxationBank).
"""

from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from core.materials.material_bank import MaterialBank, MaterialPointerDType
from core.other.typing_definitions import CFuncAddress, Charge, Float, Index

MAX_RELAXATION_Z: int = 100


class ElementCSR(NamedTuple):
    """
    CSR-представление элементного состава материалов: смещения element_offsets,
    атомные номера element_Z и таблица нормированных парциальных долей элементов
    element_partial_fractions формы (num_grid_rows, num_processes, max_elements)
    на строках финальной энергетической сетки MaterialBank.
    """

    element_offsets: NDArray[Index]
    element_Z: NDArray[Charge]
    element_partial_fractions: NDArray[Float]


class AtomicRelaxationBank(NamedTuple):
    """
    Предкомпилированный банк атомной релаксации и парциальных долей фотоионизации
    подоболочек EPDL (Z = 0..100) с таблицами Воза для O(1) выборки каскада в Numba.
    Подоболочки каждого элемента упорядочены по строгому возрастанию энергии связи binding_energy
    и индексируются через shell_offsets.
    """

    shell_offsets: NDArray[Index]
    elem_grid_offsets: NDArray[Index]
    elem_energy_grid: NDArray[Float]
    elem_log_energy_grid: NDArray[Float]
    elem_prob_offsets: NDArray[Index]
    subshell_fraction: NDArray[Float]
    binding_energy: NDArray[Float]
    fluorescence_yield: NDArray[Float]
    decay_constant: NDArray[Float]
    line_offsets: NDArray[Index]
    line_energy: NDArray[Float]
    line_prob: NDArray[Float]
    line_alias: NDArray[np.int32]
    line_vacancy_shell: NDArray[Index]
    auger_offsets: NDArray[Index]
    auger_energy: NDArray[Float]
    auger_prob: NDArray[Float]
    auger_alias: NDArray[np.int32]
    auger_vacancy_shell_1: NDArray[Index]
    auger_vacancy_shell_2: NDArray[Index]


class WoodcockMajorantBank(NamedTuple):
    """
    Банк точных мажорантных сечений ВудКока, скомпилированных по уникальным
    наборам материалов объемов (на объединенной энергетической сетке с сохранением
    дублей узлов краев поглощения).
    """

    volume_set_map: NDArray[Index]
    set_pointers: NDArray[Any]
    energy_grid: NDArray[Float]
    log_energy_grid: NDArray[Float]
    majorant_lac: NDArray[Float]
    log_majorant_lac: NDArray[Float]
    lookup_bin_start: NDArray[Index]

    @classmethod
    def empty(cls, num_volumes: int = 0) -> "WoodcockMajorantBank":
        """Создает пустой WoodcockMajorantBank для сцен без гетерогенных объемов ВудКока."""
        return cls(
            volume_set_map=np.full(num_volumes, -1, dtype=Index),
            set_pointers=np.zeros(0, dtype=MaterialPointerDType),
            energy_grid=np.zeros(0, dtype=Float),
            log_energy_grid=np.zeros(0, dtype=Float),
            majorant_lac=np.zeros(0, dtype=Float),
            log_majorant_lac=np.zeros(0, dtype=Float),
            lookup_bin_start=np.zeros(0, dtype=Index),
        )


class PhysicsBuffer(NamedTuple):
    """
    Буфер скомпилированных физических данных сцены, содержащий:
    - динамический банк материалов (MaterialBank),
    - карту однородных материалов объемов (или -1 для объемов ВудКока),
    - банк точных мажорантных сечений ВудКока по наборам материалов (WoodcockMajorantBank),
    - массив адресов скомпилированных C-функций гетерогенных материалов (@cfunc),
    - CSR-таблицу элементного состава материалов (ElementCSR),
    - предкомпилированный банк атомной релаксации с таблицами Воза (AtomicRelaxationBank).
    """

    material_bank: MaterialBank
    majorant_material_map: NDArray[Index]
    woodcock_majorant_bank: WoodcockMajorantBank
    woodcock_function_pointers: NDArray[CFuncAddress]
    element_csr: ElementCSR
    relaxation_bank: AtomicRelaxationBank
    enable_atomic_relaxation: bool = False
    photon_production_cut: Float = Float(np.inf)


__all__ = [
    "AtomicRelaxationBank",
    "ElementCSR",
    "MAX_RELAXATION_Z",
    "PhysicsBuffer",
    "WoodcockMajorantBank",
]
