"""
Модуль Numba-ядер кинематических операций над частицами (перемещение, поворот направления)
и обновления состояния геометрической навигации.
"""

import math

from numba import njit
import numpy as np

from core.geometry.navigation_state import NavigationState
from core.other.typing_definitions import Float, Index
from core.particles.kinematic_state import KinematicState


@njit(inline='always')
def _move_particle(state: KinematicState, p_idx: Index, distance: Float) -> None:
    """
    Встраиваемая функция перемещения одной частицы на расстояние distance вдоль ее вектора направления.
    """
    state.distance_traveled[p_idx] += distance
    state.position.x[p_idx] += state.direction.x[p_idx] * distance
    state.position.y[p_idx] += state.direction.y[p_idx] * distance
    state.position.z[p_idx] += state.direction.z[p_idx] * distance


@njit(inline='always')
def _rotate_particle(state: KinematicState, p_idx: Index, theta: Float, phi: Float) -> None:
    """
    Встраиваемая функция поворота вектора направления одной частицы на сферические углы (theta, phi)
    с принудительной перенормировкой длины для устранения накопления ошибки округления.
    """
    dir_x = state.direction.x[p_idx]
    dir_y = state.direction.y[p_idx]
    dir_z = state.direction.z[p_idx]

    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    delta1 = sin_theta * np.cos(phi)
    delta2 = sin_theta * np.sin(phi)

    delta = 1.0
    if dir_z < 0.0:
        delta = -1.0

    proj_b = dir_x * delta1 + dir_y * delta2
    abs_z = np.abs(dir_z)
    tmp = cos_theta - proj_b / (1.0 + abs_z)

    new_dx = dir_x * tmp + delta1
    new_dy = dir_y * tmp + delta2
    new_dz = dir_z * cos_theta - delta * proj_b
    norm_sq = new_dx * new_dx + new_dy * new_dy + new_dz * new_dz
    if norm_sq > 0.0:
        inv_norm = 1.0 / math.sqrt(norm_sq)
        new_dx *= inv_norm
        new_dy *= inv_norm
        new_dz *= inv_norm

    state.direction.x[p_idx] = new_dx
    state.direction.y[p_idx] = new_dy
    state.direction.z[p_idx] = new_dz


@njit(inline='always')
def _invalidate_navigation_state(nav_state: NavigationState, p_idx: Index) -> None:
    """
    Сбрасывает состояние геометрической навигации одной частицы для принудительного поиска объема.
    """
    nav_state.current_volume[p_idx] = -1
    nav_state.boundary_distance[p_idx] = 0.0


__all__ = [
    "_move_particle",
    "_rotate_particle",
    "_invalidate_navigation_state",
]

