"""
Модуль описания физических материалов и массивов материалов для воксельных и гетерогенных объемов.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType
from typing import Dict, List, Tuple

import hepunits as units
import numpy as np
from numpy.typing import NDArray

from core.materials.atomic_properties import atomic_number
from core.other.nonunique_array import NonuniqueArray
from core.other.typing_definitions import Float, Index

DEFAULT_VACUUM_COMPOSITION: Mapping[str, Float] = MappingProxyType({"H": Float(1.0)})


@dataclass(eq=True, frozen=True)
class Material:
    """Неизменяемое представление физического материала с химическим составом и плотностью."""

    name: str = 'Vacuum'
    type: str = ''
    density: Float = Float(0.4 * (10 ** (-29)) * units.g / units.cm3)
    composition: Mapping[str, Float] = field(
        default=DEFAULT_VACUUM_COMPOSITION,
        compare=True,
        hash=False,
    )
    ZtoA_ratio: Float = Float(0.0)
    ID: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.composition, MappingProxyType):
            object.__setattr__(
                self,
                "composition",
                MappingProxyType({str(el): Float(weight) for el, weight in self.composition.items()}),
            )

    @cached_property
    def Zeff(self) -> Float:
        """Вычисляет эффективный атомный номер материала по массовым долям элементов."""
        z_eff = 0.0
        for element, weight in self.composition_dict.items():
            z_eff += atomic_number[element] * float(weight)
        return Float(z_eff)

    @cached_property
    def composition_dict(self) -> Dict[str, Float]:
        """Возвращает химический состав материала в виде словаря {элемент: массовая_доля}."""
        return dict(self.composition)

    @cached_property
    def composition_array(self) -> NDArray[Float]:
        """Возвращает массив массовых долей элементов по индексу атомного номера Z (0..92)."""
        comp_arr = np.zeros(shape=93, dtype=Float)
        for element, weight in self.composition_dict.items():
            atomic_z = atomic_number[element]
            comp_arr[atomic_z] = weight
        return comp_arr


class MaterialArray(NonuniqueArray):
    """
    Индексированный массив материалов для воксельных фантомов с обратным отображением индексов.
    """

    def __new__(cls, shape: Tuple[int, ...]) -> 'MaterialArray':
        obj = super().__new__(cls, shape)
        obj.element_list = [Material()]
        return obj

    @property
    def material_list(self) -> List[Material]:
        """Список уникальных материалов в массиве."""
        return self.element_list

    @property
    def Zeff(self) -> NDArray[Float]:
        """Массив эффективных атомных номеров по форме сетки."""
        z_eff_arr = np.zeros(self.shape, dtype=Float)
        for material, indices in self.inverse_indices.items():
            z_eff_arr[indices] = material.Zeff
        return z_eff_arr

    @property
    def density(self) -> NDArray[Float]:
        """Массив плотностей материалов по форме сетки."""
        density_arr = np.zeros(self.shape, dtype=Float)
        for material, indices in self.inverse_indices.items():
            density_arr[indices] = material.density
        return density_arr

    @property
    def ID(self) -> NDArray[Index]:
        """Массив числовых идентификаторов материалов по форме сетки."""
        material_id_arr = np.zeros(self.shape, dtype=Index)
        for material, indices in self.inverse_indices.items():
            material_id_arr[indices] = material.ID
        return material_id_arr


__all__ = [
    "DEFAULT_VACUUM_COMPOSITION",
    "Material",
    "MaterialArray",
]

