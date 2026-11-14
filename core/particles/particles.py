"""
Модуль фасада пула частиц (ParticleBank), объединяющего кинематическое, начальное и навигационное состояния.
"""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from core.geometry.navigation_state import NavigationState
from core.other.typing_definitions import Index
from core.particles.initial_state import InitialState
from core.particles.kinematic_state import KinematicState


class ParticleBank(NamedTuple):
    """
    Фасад для управления пулом объектов частиц на базе SoA-структуры.

    Разделяет высокоуровневое управление жизненным циклом и Numba-кернелы расчетов.
    """

    state: KinematicState
    initial_state: InitialState
    navigation_state: NavigationState
    count_array: NDArray[Index]
    capacity: int

    @classmethod
    def allocate(cls, capacity: int) -> 'ParticleBank':
        """
        Выделяет память под пул частиц заданной емкости вместе с внутренними массивами.
        """
        state = KinematicState.allocate(capacity)
        initial_state = InitialState.allocate(capacity)
        navigation_state = NavigationState.allocate(capacity)
        count_array = np.zeros(1, dtype=Index)
        return cls(
            state=state,
            initial_state=initial_state,
            navigation_state=navigation_state,
            count_array=count_array,
            capacity=capacity,
        )

    @property
    def count(self) -> int:  # type: ignore[override]
        """Общее количество инжектированных за время симуляции частиц."""
        return int(self.count_array[0])

    @property
    def active_indices(self) -> NDArray[Index]:
        """Возвращает массив индексов активных в данный момент частиц в пуле."""
        return np.nonzero(self.state.is_active)[0]


__all__ = ["ParticleBank"]
