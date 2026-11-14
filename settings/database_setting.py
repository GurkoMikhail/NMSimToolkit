"""Ленивые глобальные экземпляры баз данных материалов и массовых коэффициентов ослабления."""

from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from core.materials.attenuation_database import AttenuationDataBase
from core.materials.material_database import MaterialDataBase

TABLES_DIR: Path = Path(__file__).resolve().parents[1] / "tables"

if TYPE_CHECKING:
    material_database: MaterialDataBase
    attenuation_database: AttenuationDataBase

_material_database: Optional[MaterialDataBase] = None
_attenuation_database: Optional[AttenuationDataBase] = None


def __getattr__(name: str) -> Any:
    """Отложенно загружает базы данных материалов и сечений при первом обращении к атрибуту модуля."""
    global _material_database, _attenuation_database
    if name == "material_database":
        if _material_database is None:
            _material_database = MaterialDataBase()
        return _material_database
    if name == "attenuation_database":
        if _attenuation_database is None:
            _attenuation_database = AttenuationDataBase()
        return _attenuation_database
    raise AttributeError(f"Модуль '{__name__}' не содержит атрибута '{name}'.")


def __dir__() -> list[str]:
    """Возвращает публичный список экспортируемых атрибутов модуля."""
    return sorted(list(globals().keys()) + ["material_database", "attenuation_database"])
