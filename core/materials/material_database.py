"""
Модуль загрузки и хранения базы данных материалов из HDF5-таблиц NIST.
"""

from itertools import count
from pathlib import Path
from types import MappingProxyType
from typing import Dict

from h5py import File
import numpy as np

from core.materials.atomic_properties import element_symbol
from core.materials.materials import Material
from core.other.typing_definitions import Float

_TABLES_DIR: Path = Path(__file__).resolve().parents[2] / "tables"


class MaterialDataBase(Dict[str, Material]):
    """Словарь-база данных материалов, загружаемых из HDF5-файла."""

    _counter: count
    _base_name: str

    def __init__(self, base_name: str = 'NIST Materials') -> None:
        super().__init__()
        self._base_name = base_name
        self._load_materials()

    @property
    def base_name(self) -> str:
        """Имя используемого файла базы данных материалов."""
        return self._base_name

    @base_name.setter
    def base_name(self, value: str) -> None:
        self._base_name = value
        self._load_materials()

    def _resolve_table_path(self) -> Path:
        candidate_path = Path(self._base_name)
        if candidate_path.suffix == ".h5" and candidate_path.is_file():
            return candidate_path
        return _TABLES_DIR / f"{self._base_name}.h5"

    def _load_materials(self) -> None:
        self.clear()
        self._counter = count(1)
        vacuum_material = Material()
        self.update({vacuum_material.name: vacuum_material})

        table_path = self._resolve_table_path()
        with File(table_path, 'r') as file:
            for group_name, material_type_group in file.items():
                for material_name, material_group in material_type_group.items():
                    material_type = str(group_name)
                    density = Float(np.copy(material_group['Density']))
                    composition_dict: Dict[str, Float] = {}
                    if group_name == 'Elemental media':
                        atomic_z = int(np.copy(material_group['Z']))
                        composition_dict.update({element_symbol[atomic_z]: Float(1.0)})
                    else:
                        for element, weight in material_group['Composition'].items():
                            composition_dict.update({str(element): Float(np.copy(weight))})
                    if 'Z\\A' in material_group:
                        z_to_a_ratio = Float(np.copy(material_group['Z\\A']))
                    else:
                        z_to_a_ratio = Float(0.5)
                    mat_id = next(self._counter)
                    material = Material(
                        str(material_name),
                        material_type,
                        density,
                        MappingProxyType(composition_dict),
                        z_to_a_ratio,
                        mat_id,
                    )
                    self.update({str(material_name): material})


__all__ = ["MaterialDataBase"]


