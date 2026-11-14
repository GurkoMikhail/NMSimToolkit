"""
Модуль классов физических процессов взаимодействия излучения с веществом (фотоэффект,
комптоновское и когерентное рассеяние) для SoA-архитектуры.
"""

from abc import ABC
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from core.materials.attenuation_database import AttenuationDataBase
from core.materials.attenuation_functions import AttenuationFunction
from core.other.typing_definitions import Float, Index, ParticleSpecies, ProcessID, ProcessType
from core.particles.particles import ParticleBank
from core.physics.interaction_buffers import (
    InteractionBuffer,
    RNGContext,
    SecondaryActivationBuffer,
)
from core.physics.physics_buffer import PhysicsBuffer
from core.physics.processes_kernels import (
    make_coherent_kernel,
    make_compton_kernel,
    make_photoelectric_kernel,
)
import settings.database_setting as settings


class Process(ABC):
    """Абстрактный базовый класс физического процесса взаимодействия частиц с веществом."""

    process_id: Optional[ProcessID] = None
    process_col_idx: Index = Index(0)
    _energy_range: NDArray[Float]
    attenuation_function: AttenuationFunction
    attenuation_database: AttenuationDataBase
    _kernel: Any = None

    def __init__(
        self,
        attenuation_database: Optional[AttenuationDataBase] = None,
        process_col_idx: Index = Index(0),
    ) -> None:
        """Инициализирует физический процесс и строит функцию ослабления на сетке энергий."""
        self.attenuation_database = (
            settings.attenuation_database if attenuation_database is None else attenuation_database
        )
        self.process_col_idx = Index(process_col_idx)
        self._energy_range = np.copy(self.attenuation_database.energy_range)
        self._construct_attenuation_function()

    def _construct_attenuation_function(self) -> None:
        self.attenuation_function = AttenuationFunction(self, self.attenuation_database)

    @property
    def name(self) -> str:
        """Строковое имя физического процесса."""
        return self.__class__.__name__

    @property
    def energy_range(self) -> NDArray[Float]:
        """Рабочий энергетический диапазон таблиц сечений процесса."""
        return self._energy_range

    @energy_range.setter
    def energy_range(self, value: NDArray[Float]) -> None:
        new_range = np.asarray(value, dtype=Float)
        if new_range.shape != (2,) or new_range[0] <= 0.0 or new_range[0] >= new_range[1]:
            raise ValueError(f"Некорректный энергетический диапазон процесса '{self.name}': {new_range}.")
        db_range = self.attenuation_database.energy_range
        if new_range[0] < db_range[0] or new_range[1] > db_range[1]:
            raise ValueError(
                f"Энергетический диапазон процесса '{self.name}' ({new_range}) выходит за границы "
                f"диапазона таблиц базы данных ({db_range})."
            )
        self._energy_range = new_range
        self._construct_attenuation_function()

    def apply(
        self,
        bank: ParticleBank,
        target_indices: NDArray[Index],
        interaction_buffer: InteractionBuffer,
        physics_buffer: PhysicsBuffer,
        material_ids: NDArray[Index],
        rng_ctx: RNGContext,
        process_col_idx: Optional[Index] = None,
        activation_buffer: Optional[SecondaryActivationBuffer] = None,
    ) -> None:
        """Применяет Numba-ядро процесса к выбранным частицам и обновляет состояние навигации."""
        col_idx = self.process_col_idx if process_col_idx is None else Index(process_col_idx)
        resolved_act_buf = (
            SecondaryActivationBuffer.disabled() if activation_buffer is None else activation_buffer
        )
        self._kernel(
            bank,
            target_indices,
            material_ids,
            interaction_buffer,
            resolved_act_buf,
            physics_buffer,
            rng_ctx,
            col_idx,
        )


class PhotoelectricEffect(Process):
    """Фотоэлектрическое поглощение фотонов."""

    process_id = ProcessID(ProcessType.PHOTOELECTRIC)

    def __init__(
        self,
        attenuation_database: Optional[Any] = None,
        process_col_idx: Index = Index(0),
    ) -> None:
        super().__init__(attenuation_database, process_col_idx=process_col_idx)
        self._kernel = make_photoelectric_kernel(self.process_id)


class CoherentScattering(Process):
    """Когерентное (рэлеевское) рассеяние фотонов."""

    process_id = ProcessID(ProcessType.COHERENT)

    def __init__(
        self,
        attenuation_database: Optional[Any] = None,
        process_col_idx: Index = Index(0),
    ) -> None:
        super().__init__(attenuation_database, process_col_idx=process_col_idx)
        self._kernel = make_coherent_kernel(self.process_id)


class ComptonScattering(Process):
    """Некогерентное (комптоновское) рассеяние фотонов на электронах оболочки."""

    process_id = ProcessID(ProcessType.COMPTON)

    def __init__(
        self,
        attenuation_database: Optional[Any] = None,
        process_col_idx: Index = Index(0),
    ) -> None:
        super().__init__(attenuation_database, process_col_idx=process_col_idx)
        self._kernel = make_compton_kernel(self.process_id)


def get_process_mapping() -> dict[int, str]:
    """
    Возвращает словарь соответствия числового кода процесса его строковому имени,
    динамически инспектируя иерархию зарегистрированных подклассов Process.
    """
    mapping_result: dict[int, str] = {}

    def _collect_subclasses(base_class: type[Process]) -> None:
        for subclass_item in base_class.__subclasses__():
            if subclass_item.process_id is not None:
                mapping_result[int(subclass_item.process_id)] = subclass_item.__name__
            _collect_subclasses(subclass_item)

    _collect_subclasses(Process)
    return dict(sorted(mapping_result.items()))


def get_species_mapping() -> dict[int, str]:
    """
    Возвращает словарь соответствия числового кода типа частицы ее строковому имени
    на основе канонического перечисления ParticleSpecies.
    """
    return {int(species): species.name.capitalize() for species in ParticleSpecies}


__all__ = [
    "Process",
    "PhotoelectricEffect",
    "CoherentScattering",
    "ComptonScattering",
    "get_process_mapping",
    "get_species_mapping",
]
