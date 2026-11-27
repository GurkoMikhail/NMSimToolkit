"""
Модуль потоковых обработчиков данных симуляции (Data Handlers).
Реализует фильтрацию событий по чувствительным объемам, сборку полных историй частиц
и форматирование датасетов для записи в HDF5.
"""

import abc
from collections import deque
from dataclasses import dataclass
import json
import logging
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

import h5py
import numpy as np
from numpy.typing import NDArray

from core.data.dataset_write_buffer import DEFAULT_BUFFER_SIZE, DatasetWriteBuffer
from core.data.genealogy_tracker import GenealogyTracker
from core.geometry.flattened_scene import FlattenedScene
from core.geometry.volumes import Volume
from core.other.typing_definitions import ID
from core.physics.interaction_buffers import ChunkType
from core.physics.processes import get_process_mapping, get_species_mapping
from core.scene.nodes import CompositeNode, SpatialNode

_logger = logging.getLogger(__name__)

# Атрибуты датасетов группы 'initial_states': имя поля -> {имя атрибута -> значение}.
_INITIAL_STATES_ATTRS: Mapping[str, Mapping[str, str]] = {
    'emission_position': {'units': 'mm'},
    'emission_energy': {'units': 'MeV'},
    'energy': {'units': 'MeV'},
    'emission_time': {'units': 'ns'},
    'time': {'units': 'ns'},
}


# Поля физического времени, всегда сохраняемые строго в float64 для исключения потери точности наносекунд
_TIME_FIELDS: FrozenSet[str] = frozenset({'emission_time', 'time'})


class BaseDataHandler(abc.ABC):
    """
    Базовый абстрактный класс потребителя потоковых данных симуляции (Data Handler).
    Задает единый контракт обработки чанков данных и финализации результатов.
    """

    def __init__(
        self,
        floating_point_precision: str = "float32",
        compression: Optional[str] = None,
        compression_opts: int = 4,
    ) -> None:
        self.writer_callback: Optional[Callable[[Callable[[h5py.File], None]], None]] = None
        self.floating_point_precision: str = floating_point_precision
        self.compression: Optional[str] = compression
        self.compression_opts: int = compression_opts

    @property
    @abc.abstractmethod
    def consumed_chunk_types(self) -> FrozenSet[ChunkType]:
        """
        Множество типов чанков данных (ChunkType), потребляемых данным обработчиком.
        """
        pass

    def set_writer_callback(self, callback: Callable[[Callable[[h5py.File], None]], None]) -> None:
        """
        Регистрация функции обратного вызова для безопасной записи результатов в HDF5.
        """
        self.writer_callback = callback

    @abc.abstractmethod
    def process_chunk(self, chunk: Dict[str, Any]) -> None:
        """
        Обработка порции данных моделирования (начальные состояния частиц, взаимодействия).

        :param chunk: Словарь с типом данных ('type') и пакетом массивов ('data').
        """
        pass

    def finalize(self) -> None:
        """
        Финализация записи данных в хранилище при завершении моделирования.
        По умолчанию не выполняет действий, переопределяется в специализированных подклассах.
        """
        pass

    def close(self) -> None:
        """
        Освобождение внешних ресурсов обработчика (например, SharedMemory) при завершении работы.
        По умолчанию не выполняет действий, переопределяется в специализированных подклассах.
        """
        pass


class DirectStreamHandler(BaseDataHandler):
    """
    Обработчик прямой потоковой записи всех начальных состояний и взаимодействий частиц в HDF5.
    """

    _CONSUMED_CHUNK_TYPES: FrozenSet[ChunkType] = frozenset({
        ChunkType.INITIAL_STATES,
        ChunkType.INTERACTIONS,
    })

    def __init__(
        self,
        floating_point_precision: str = "float32",
        compression: Optional[str] = None,
        compression_opts: int = 4,
        *,
        buffer_size: int = DEFAULT_BUFFER_SIZE,
    ) -> None:
        """
        :param buffer_size: Объём буфера записи на группу датасетов в байтах;
            задаёт и порог сброса в файл, и размер чанка HDF5.
        """
        super().__init__(
            floating_point_precision=floating_point_precision,
            compression=compression,
            compression_opts=compression_opts,
        )
        self._write_buffer = DatasetWriteBuffer(buffer_size, compression, compression_opts)
        self._interactions_attrs: Mapping[str, Mapping[str, str]] = self._build_interactions_attrs()

    @staticmethod
    def _build_interactions_attrs() -> Mapping[str, Mapping[str, str]]:
        """
        Схема атрибутов датасетов групп 'interactions/<объём>': имя поля -> {имя атрибута -> значение}.
        Вычисляется один раз при создании обработчика.
        """
        return {
            'process_code': {'mapping': json.dumps(get_process_mapping())},
            'species_code': {'mapping': json.dumps(get_species_mapping())},
            'global_position': {'units': 'mm'},
            'energy_deposit': {'units': 'MeV'},
            'distance_traveled': {'units': 'mm'},
            'scattering_angles': {'units': 'rad'},
        }

    @property
    def consumed_chunk_types(self) -> FrozenSet[ChunkType]:
        return self._CONSUMED_CHUNK_TYPES

    def _format_raw_interactions(
        self, interactions: Dict[str, np.ndarray], fill_missing: bool = False
    ) -> Dict[str, np.ndarray]:
        """
        Приводит необработанный SoA-пакет взаимодействий к канонической схеме датасетов HDF5:
        векторы (N, 3), process_code/species_code (uint8), volume_id/material_id (uint32),
        scattering_angles (N, 2), плавающая точность float32/float64.
        """
        target_float_dtype = np.float32 if self.floating_point_precision == "float32" else np.float64
        result: Dict[str, np.ndarray] = {}

        if 'pos_x' in interactions and 'pos_y' in interactions and 'pos_z' in interactions:
            result['global_position'] = np.column_stack((
                interactions['pos_x'],
                interactions['pos_y'],
                interactions['pos_z'],
            )).astype(target_float_dtype)
        elif 'global_position' in interactions:
            result['global_position'] = interactions['global_position'].astype(target_float_dtype)

        if 'dir_x' in interactions and 'dir_y' in interactions and 'dir_z' in interactions:
            result['global_direction'] = np.column_stack((
                interactions['dir_x'],
                interactions['dir_y'],
                interactions['dir_z'],
            )).astype(target_float_dtype)
        elif 'global_direction' in interactions:
            result['global_direction'] = interactions['global_direction'].astype(target_float_dtype)

        if 'process_id' in interactions:
            result['process_code'] = interactions['process_id'].astype(np.uint8)
        elif 'process_code' in interactions:
            result['process_code'] = interactions['process_code'].astype(np.uint8)

        if 'species' in interactions:
            result['species_code'] = interactions['species'].astype(np.uint8)
        elif 'species_code' in interactions:
            result['species_code'] = interactions['species_code'].astype(np.uint8)

        if 'particle_ID' in interactions:
            result['particle_ID'] = interactions['particle_ID']

        if 'energy_deposit' in interactions:
            result['energy_deposit'] = interactions['energy_deposit'].astype(target_float_dtype)

        if 'distance_traveled' in interactions:
            result['distance_traveled'] = interactions['distance_traveled'].astype(target_float_dtype)

        if 'volume_id' in interactions:
            result['volume_id'] = interactions['volume_id'].astype(np.uint32)

        if 'material_id' in interactions:
            result['material_id'] = interactions['material_id'].astype(np.uint32)

        if 'Z' in interactions:
            result['Z'] = interactions['Z'].astype(np.int8)

        if 'scattering_theta' in interactions and 'scattering_phi' in interactions:
            result['scattering_angles'] = np.column_stack((
                interactions['scattering_theta'],
                interactions['scattering_phi'],
            )).astype(target_float_dtype)
        elif 'scattering_angles' in interactions:
            result['scattering_angles'] = interactions['scattering_angles'].astype(target_float_dtype)

        for key, arr in interactions.items():
            if key not in (
                'pos_x', 'pos_y', 'pos_z', 'dir_x', 'dir_y', 'dir_z',
                'process_id', 'process_code', 'species', 'species_code',
                'particle_ID', 'energy_deposit', 'distance_traveled',
                'volume_id', 'material_id', 'Z',
                'scattering_theta', 'scattering_phi', 'scattering_angles',
                'global_position', 'global_direction',
            ):
                result[key] = arr

        if fill_missing:
            n_events = len(next(iter(interactions.values()))) if interactions else 0
            if 'global_position' not in result:
                result['global_position'] = np.zeros((n_events, 3), dtype=target_float_dtype)
            if 'global_direction' not in result:
                result['global_direction'] = np.zeros((n_events, 3), dtype=target_float_dtype)
            if 'process_code' not in result:
                result['process_code'] = np.zeros(n_events, dtype=np.uint8)
            if 'species_code' not in result:
                result['species_code'] = np.zeros(n_events, dtype=np.uint8)
            if 'energy_deposit' not in result:
                result['energy_deposit'] = np.zeros(n_events, dtype=target_float_dtype)
            if 'scattering_angles' not in result:
                result['scattering_angles'] = np.zeros((n_events, 2), dtype=target_float_dtype)
            if 'material_id' not in result:
                result['material_id'] = np.zeros(n_events, dtype=np.uint32)
            if 'Z' not in result:
                result['Z'] = np.zeros(n_events, dtype=np.int8)
            if 'distance_traveled' not in result:
                result['distance_traveled'] = np.zeros(n_events, dtype=target_float_dtype)

        return result

    def process_chunk(self, chunk: Dict[str, Any]) -> None:
        chunk_type = chunk.get('type')
        data = chunk.get('data')
        if data is None:
            return

        if chunk_type == ChunkType.INITIAL_STATES:
            self._write_initial_states(data)
        elif chunk_type == ChunkType.INTERACTIONS:
            formatted_data = self._format_raw_interactions(data)
            self._write_interactions({'All_Volumes': formatted_data})

    def _write_initial_states(self, initial_states: Dict[str, np.ndarray]) -> None:
        target_float_dtype = np.float32 if self.floating_point_precision == "float32" else np.float64
        states_copy = dict(initial_states)

        if 'parent_ID' not in states_copy and 'particle_ID' in states_copy:
            states_copy['parent_ID'] = np.full(len(states_copy['particle_ID']), -1, dtype=ID)
        elif 'parent_ID' in states_copy:
            states_copy['parent_ID'] = np.asarray(states_copy['parent_ID'], dtype=ID)

        if 'pos_x' in states_copy and 'pos_y' in states_copy and 'pos_z' in states_copy:
            pos_x = states_copy.pop('pos_x')
            pos_y = states_copy.pop('pos_y')
            pos_z = states_copy.pop('pos_z')
            states_copy['emission_position'] = np.column_stack((pos_x, pos_y, pos_z))

        if 'dir_x' in states_copy and 'dir_y' in states_copy and 'dir_z' in states_copy:
            dir_x = states_copy.pop('dir_x')
            dir_y = states_copy.pop('dir_y')
            dir_z = states_copy.pop('dir_z')
            states_copy['emission_direction'] = np.column_stack((dir_x, dir_y, dir_z))

        prepared_states: Dict[str, np.ndarray] = {}
        for state_key, state_arr in states_copy.items():
            if isinstance(state_arr, np.ndarray) and state_arr.dtype.kind == "f":
                if state_key in _TIME_FIELDS:
                    prepared_states[state_key] = state_arr.astype(np.float64, copy=False)
                else:
                    prepared_states[state_key] = state_arr.astype(target_float_dtype, copy=False)
            else:
                prepared_states[state_key] = state_arr

        self._write_buffer.append('initial_states', prepared_states, _INITIAL_STATES_ATTRS)
        self._flush_full_chunks()

    def _write_interactions(self, volume_data_map: Dict[str, Dict[str, np.ndarray]]) -> None:
        for volume_name, volume_data in volume_data_map.items():
            self._write_buffer.append(f'interactions/{volume_name}', volume_data, self._interactions_attrs)
        self._flush_full_chunks()

    def _flush_full_chunks(self) -> None:
        """
        Передаёт в писатель сброс целых чанков, если хотя бы в одной группе накоплено их достаточно.
        Без зарегистрированного writer_callback запись не выполняется.
        """
        if self._write_buffer.has_full_chunks and self.writer_callback is not None:
            self.writer_callback(self._write_buffer.write_full_chunks)

    def finalize(self) -> None:
        """
        Сбрасывает в файл всё накопленное в буфере записи, включая неполные хвосты групп.
        """
        if self.writer_callback is not None:
            self.writer_callback(self._write_buffer.write_all)


class SensitiveVolumeHandler(DirectStreamHandler):
    """
    Обработчик записи взаимодействий частиц только в заданных чувствительных объемах (и их поддеревьях).
    """

    _CONSUMED_CHUNK_TYPES: FrozenSet[ChunkType] = frozenset({ChunkType.INTERACTIONS})

    def __init__(
        self,
        sensitive_volumes: Sequence[SpatialNode],
        floating_point_precision: str = "float32",
        compression: Optional[str] = None,
        compression_opts: int = 4,
        *,
        buffer_size: int = DEFAULT_BUFFER_SIZE,
    ) -> None:
        super().__init__(
            floating_point_precision=floating_point_precision,
            compression=compression,
            compression_opts=compression_opts,
            buffer_size=buffer_size,
        )
        self.sensitive_volumes = self._filter_topmost_nodes(sensitive_volumes)

        unique_roots: Set[SpatialNode] = set()
        self.unique_top_volumes: Set[SpatialNode] = set()
        for node in self.sensitive_volumes:
            unique_roots.add(node.root)
            if isinstance(node, Volume):
                self.unique_top_volumes.add(node.top_volume)
            else:
                self.unique_top_volumes.add(node)

        self.scene_root: Optional[SpatialNode] = None
        if len(unique_roots) > 1:
            raise ValueError("All sensitive volumes must share the same root simulation volume!")
        elif len(unique_roots) == 1:
            self.scene_root = unique_roots.pop()

        self.volume_mapping: Dict[int, SpatialNode] = {}
        self.target_volumes: List[int] = []
        self._is_target_lut: NDArray[np.bool_] = np.zeros(0, dtype=np.bool_)
        self._group_names: Tuple[str, ...] = ()
        self._volume_to_group_lut: NDArray[np.int32] = np.zeros(0, dtype=np.int32)
        self._build_volume_mapping()

    @staticmethod
    def _filter_topmost_nodes(nodes: Sequence[SpatialNode]) -> List[SpatialNode]:
        """
        Отсекает дочерние узлы, если их родительские узлы (предки) уже присутствуют в списке.
        Сохраняет порядок первого вхождения верхних узлов.
        """
        unique_nodes: List[SpatialNode] = list(dict.fromkeys(nodes))
        node_set = set(unique_nodes)
        filtered_nodes: List[SpatialNode] = []
        for node in unique_nodes:
            is_child_of_selected = False
            current = node.parent
            while current is not None:
                if current in node_set:
                    is_child_of_selected = True
                    break
                current = current.parent
            if not is_child_of_selected:
                filtered_nodes.append(node)
        return filtered_nodes

    def _build_volume_mapping(self) -> None:
        """
        Формирует маппинг индексов объемов FlattenedScene на целевые узлы записи
        и предвычисляет векторные таблицы соответствия (LUT) для фильтрации и маршрутизации за O(1).
        Чувствительные узлы (Volume / CompositeNode) и их дочерние подузлы связываются
        с соответствующим верхним чувствительным узлом для сохранения.
        Все остальные фоновые объемы сцены связываются с корнем сцены (scene_root).
        """
        if self.scene_root is not None and isinstance(self.scene_root, CompositeNode):
            flat_list = FlattenedScene(self.scene_root).flat_list

            sensitive_set = set(self.sensitive_volumes)
            target_ids: Set[int] = set()

            for volume_idx, (vol, _, _) in enumerate(flat_list):
                matched_sensitive: Optional[SpatialNode] = None
                if vol in sensitive_set:
                    matched_sensitive = vol
                else:
                    curr_node: Optional[SpatialNode] = vol.parent
                    while curr_node is not None:
                        if curr_node in sensitive_set:
                            matched_sensitive = curr_node
                            break
                        curr_node = curr_node.parent

                if matched_sensitive is not None:
                    target_ids.add(volume_idx)
                    self.volume_mapping[volume_idx] = matched_sensitive
                elif self.scene_root is not None:
                    self.volume_mapping[volume_idx] = self.scene_root

            self.target_volumes = list(target_ids)

            write_nodes = [node for node in self._get_volumes_to_write() if node.name]
            self._group_names = tuple(node.name for node in write_nodes if node.name is not None)
            name_to_group_idx: Dict[str, int] = {
                group_name: group_idx for group_idx, group_name in enumerate(self._group_names)
            }

            num_volumes = len(flat_list)
            is_target_lut = np.zeros(num_volumes, dtype=np.bool_)
            for target_idx in target_ids:
                is_target_lut[target_idx] = True

            volume_to_group_lut = np.full(num_volumes, -1, dtype=np.int32)
            for volume_idx, mapped_node in self.volume_mapping.items():
                if mapped_node.name and mapped_node.name in name_to_group_idx:
                    volume_to_group_lut[volume_idx] = name_to_group_idx[mapped_node.name]

            self._is_target_lut = is_target_lut
            self._volume_to_group_lut = volume_to_group_lut

    def _mask_target_volumes(self, volume_ids: np.ndarray) -> np.ndarray:
        """Возвращает булеву маску попадания volume_id в целевые чувствительные объёмы за O(1)."""
        lut_len = len(self._is_target_lut)
        if lut_len == 0 or len(volume_ids) == 0:
            return np.zeros(len(volume_ids), dtype=np.bool_)
        vid_arr = np.asarray(volume_ids, dtype=np.int64)
        in_range = (vid_arr >= 0) & (vid_arr < lut_len)
        if np.all(in_range):
            return self._is_target_lut[vid_arr]
        mask = np.zeros(len(vid_arr), dtype=np.bool_)
        mask[in_range] = self._is_target_lut[vid_arr[in_range]]
        return mask

    def process_chunk(self, chunk: Dict[str, Any]) -> None:
        chunk_type = chunk.get('type')
        data = chunk.get('data')
        if chunk_type == ChunkType.INTERACTIONS and data is not None:
            self._process_interactions(data)

    def _process_interactions(self, interactions: Dict[str, np.ndarray]) -> None:
        mask_sensitive = self._mask_target_volumes(interactions['volume_id'])

        if np.any(mask_sensitive):
            interactions_to_write = {field_key: field_val[mask_sensitive] for field_key, field_val in interactions.items()}
            self._format_and_write_interactions(interactions_to_write)

    def _get_volumes_to_write(self) -> List[SpatialNode]:
        return list(self.sensitive_volumes)

    def _format_and_write_interactions(self, interactions: Dict[str, np.ndarray]) -> None:
        if not self._group_names:
            return

        formatted = self._format_raw_interactions(interactions, fill_missing=True)
        vid_arr = np.asarray(interactions['volume_id'], dtype=np.int64)
        lut_len = len(self._volume_to_group_lut)
        in_range = (vid_arr >= 0) & (vid_arr < lut_len)
        if np.all(in_range):
            group_indices = self._volume_to_group_lut[vid_arr]
        else:
            group_indices = np.full(len(vid_arr), -1, dtype=np.int32)
            group_indices[in_range] = self._volume_to_group_lut[vid_arr[in_range]]

        volume_data_map: Dict[str, Dict[str, np.ndarray]] = {}
        for group_idx, group_name in enumerate(self._group_names):
            mask = group_indices == group_idx
            if np.any(mask):
                volume_data_map[group_name] = {
                    field_key: field_arr[mask] for field_key, field_arr in formatted.items()
                }

        if volume_data_map:
            self._write_interactions(volume_data_map)


@dataclass(slots=True)
class _RetainedChunk:
    """
    Удерживаемый SoA-чанк телеметрии в очереди ожидания до завершения всех его причинных семей.
    """

    fields: Dict[str, np.ndarray]
    particle_ids: NDArray[np.int64]


class HistoryAssemblerHandler(SensitiveVolumeHandler):
    """
    Обработчик сборки полных причинных историй частиц, попавших в чувствительные объемы детекторов.
    Группирует первичных предков и вторичные поколения в семейные деревья по parent_ID через
    Data-Oriented реестр GenealogyTracker, удерживает незавершённые ветви при наличии ожидающих
    потомков и сбрасывает в HDF5 полные семьи только после завершения всех их участников.
    """

    _CONSUMED_CHUNK_TYPES: FrozenSet[ChunkType] = frozenset({
        ChunkType.INITIAL_STATES,
        ChunkType.INTERACTIONS,
        ChunkType.DEAD_PARTICLES,
    })

    def __init__(
        self,
        sensitive_volumes: Sequence[SpatialNode],
        save_initial_states: bool = True,
        floating_point_precision: str = "float32",
        compression: Optional[str] = None,
        compression_opts: int = 4,
        *,
        buffer_size: int = DEFAULT_BUFFER_SIZE,
        min_coincidence_detectors: int = 1,
        min_energy_deposit: float = 0.0,
    ) -> None:
        super().__init__(
            sensitive_volumes=sensitive_volumes,
            floating_point_precision=floating_point_precision,
            compression=compression,
            compression_opts=compression_opts,
            buffer_size=buffer_size,
        )
        self.save_initial_states = save_initial_states
        if min_coincidence_detectors > 1:
            lut_len = len(self._volume_to_group_lut)
            for target_vol_idx in self.target_volumes:
                group_idx = (
                    int(self._volume_to_group_lut[target_vol_idx])
                    if 0 <= target_vol_idx < lut_len
                    else -1
                )
                if group_idx < 0:
                    raise ValueError(
                        "Для фильтра совпадений (min_coincidence_detectors > 1) все целевые "
                        "чувствительные объёмы обязаны иметь непустое имя группы записи."
                    )
                if group_idx >= 64:
                    raise ValueError(
                        f"Индекс группы чувствительного объёма ({group_idx}) превышает предел "
                        f"64-битной маски совпадений hit_mask [0, 63]."
                    )

        self._tracker = GenealogyTracker(
            min_detectors=min_coincidence_detectors,
            min_energy_deposit=min_energy_deposit,
        )
        self._initial_chunks: deque[_RetainedChunk] = deque()
        self._interaction_chunks: deque[_RetainedChunk] = deque()

    @property
    def consumed_chunk_types(self) -> FrozenSet[ChunkType]:
        return self._CONSUMED_CHUNK_TYPES

    @property
    def tracked_particles_count(self) -> int:
        """Количество частиц, отслеживаемых в реестре семей в данный момент."""
        return self._tracker.tracked_particles_count

    @property
    def deferred_families_count(self) -> int:
        """Количество вымерших семей, ожидающих эмиссии вторичных потомков."""
        return self._tracker.deferred_families_count

    @property
    def retained_initial_chunks_count(self) -> int:
        """Количество удерживаемых в памяти чанков начальных состояний."""
        return len(self._initial_chunks)

    @property
    def retained_interaction_chunks_count(self) -> int:
        """Количество удерживаемых в памяти чанков взаимодействий."""
        return len(self._interaction_chunks)

    def has_tracked_particle(self, particle_id: int) -> bool:
        """Проверяет, удерживается ли частица с указанным particle_ID в активном реестре."""
        return self._tracker.has_particle(particle_id)

    def process_chunk(self, chunk: Dict[str, Any]) -> None:
        chunk_type = chunk.get('type')
        data = chunk.get('data')
        if data is None:
            return

        if chunk_type == ChunkType.INITIAL_STATES:
            self._register_initial_chunk(data)
        elif chunk_type == ChunkType.INTERACTIONS:
            self._register_interactions_chunk(data)
        elif chunk_type == ChunkType.DEAD_PARTICLES:
            dead_ids = np.asarray(data)
            if len(dead_ids) > 0 or self._tracker.has_deferred_families:
                pending_parent_ids = chunk.get('pending_parent_ids')
                self._process_dead_particles(dead_ids, pending_parent_ids)

    def _get_volumes_to_write(self) -> List[SpatialNode]:
        volumes_to_write: List[SpatialNode] = list(self.sensitive_volumes)
        if self.scene_root is not None and self.scene_root not in volumes_to_write:
            volumes_to_write.append(self.scene_root)
        unique_nodes: List[SpatialNode] = []
        seen_names: Set[Optional[str]] = set()
        for node in volumes_to_write:
            if node.name not in seen_names:
                unique_nodes.append(node)
                seen_names.add(node.name)
        return unique_nodes

    def _register_initial_chunk(self, data: Mapping[str, np.ndarray]) -> None:
        """Регистрирует участников чанка, связывает потомков с родителями и (опционально) удерживает начальные состояния."""
        raw_pids = data['particle_ID']
        n_rows = len(raw_pids)
        if n_rows == 0:
            return

        pids_i64 = np.asarray(raw_pids, dtype=np.int64)
        parents_i64 = (
            np.asarray(data['parent_ID'], dtype=np.int64)
            if 'parent_ID' in data
            else None
        )
        self._tracker.register_initial(pids_i64, parents_i64)

        if self.save_initial_states:
            chunk_fields: Dict[str, np.ndarray] = {
                field_key: np.asarray(field_val) for field_key, field_val in data.items()
            }
            if 'parent_ID' not in chunk_fields:
                chunk_fields['parent_ID'] = np.full(n_rows, -1, dtype=ID)
            self._initial_chunks.append(_RetainedChunk(fields=chunk_fields, particle_ids=pids_i64))

    def _register_interactions_chunk(self, data: Mapping[str, np.ndarray]) -> None:
        """Регистрирует взаимодействия чанка в GenealogyTracker и помещает SoA-пакет в очередь удержания."""
        raw_pids = data['particle_ID']
        n_rows = len(raw_pids)
        if n_rows == 0:
            return

        pids_i64 = np.asarray(raw_pids, dtype=np.int64)
        chunk_fields: Dict[str, np.ndarray] = {
            field_key: np.asarray(field_val) for field_key, field_val in data.items()
        }
        self._tracker.register_interactions(
            particle_ids=pids_i64,
            volume_ids=chunk_fields['volume_id'],
            is_target_lut=self._is_target_lut,
            volume_to_group_lut=self._volume_to_group_lut,
            energy_deposits=chunk_fields.get('energy_deposit'),
        )
        self._interaction_chunks.append(_RetainedChunk(fields=chunk_fields, particle_ids=pids_i64))

    def _drain_chunk_queue(
        self,
        chunk_queue: deque[_RetainedChunk],
        *,
        sort_by_particle_id: bool,
        force_finalize: bool,
    ) -> Optional[Dict[str, np.ndarray]]:
        """
        Извлекает из очереди удерживаемых SoA-чанков записи завершившихся зачётных семей (EMIT)
        в хронологическом порядке, сжимая чанки с оставшимися активными ветвями до RETAIN-среза.
        """
        num_chunks = len(chunk_queue)
        if num_chunks == 0:
            return None

        emitted_batches: List[Dict[str, np.ndarray]] = []
        for _ in range(num_chunks):
            retained_chunk = chunk_queue.popleft()
            n_rows = retained_chunk.particle_ids.shape[0]
            emit_idx, retain_idx = self._tracker.classify_chunk_rows(
                retained_chunk.particle_ids,
                force_finalize=force_finalize,
            )

            emit_len = emit_idx.shape[0]
            if emit_len > 0:
                if emit_len == n_rows:
                    emitted_batches.append(dict(retained_chunk.fields))
                else:
                    emitted_batches.append({
                        field_name: field_arr[emit_idx]
                        for field_name, field_arr in retained_chunk.fields.items()
                    })

            retain_len = retain_idx.shape[0]
            if not force_finalize and retain_len > 0:
                if retain_len == n_rows:
                    chunk_queue.append(retained_chunk)
                else:
                    compact_fields = {
                        field_name: field_arr[retain_idx]
                        for field_name, field_arr in retained_chunk.fields.items()
                    }
                    chunk_queue.append(
                        _RetainedChunk(
                            fields=compact_fields,
                            particle_ids=retained_chunk.particle_ids[retain_idx],
                        )
                    )

        if not emitted_batches:
            return None

        if len(emitted_batches) == 1:
            merged = emitted_batches[0]
        else:
            field_names = tuple(emitted_batches[0].keys())
            merged = {
                field_name: np.concatenate([batch[field_name] for batch in emitted_batches])
                for field_name in field_names
            }

        if sort_by_particle_id and 'particle_ID' in merged and len(merged['particle_ID']) > 1:
            sort_idx = np.argsort(merged['particle_ID'], kind='stable')
            merged = {field_name: field_arr[sort_idx] for field_name, field_arr in merged.items()}

        return merged

    def _process_dead_particles(
        self,
        dead_ids: np.ndarray,
        pending_parent_ids: Optional[np.ndarray] = None,
    ) -> None:
        """
        Обновляет статус семей по списку dead_ids и pending_parent_ids; при появлении полностью
        завершившихся семей дренирует зачётные записи в HDF5 и освобождает слоты реестра.
        """
        ready_count = self._tracker.mark_dead_and_pending(dead_ids, pending_parent_ids)
        if ready_count <= 0:
            return

        initial_states_to_write: Optional[Dict[str, np.ndarray]] = None
        interactions_to_write: Optional[Dict[str, np.ndarray]] = None
        try:
            if self.save_initial_states:
                initial_states_to_write = self._drain_chunk_queue(
                    self._initial_chunks,
                    sort_by_particle_id=False,
                    force_finalize=False,
                )
            interactions_to_write = self._drain_chunk_queue(
                self._interaction_chunks,
                sort_by_particle_id=True,
                force_finalize=False,
            )
        finally:
            self._tracker.release_ready_families()

        if initial_states_to_write is not None:
            self._write_initial_states(initial_states_to_write)
        if interactions_to_write is not None:
            self._format_and_write_interactions(interactions_to_write)

    def finalize(self) -> None:
        """
        Принудительно сбрасывает оставшиеся в очередях зачётные семейные истории при завершении
        симуляции, очищает внутренний реестр и фиксирует все накопленные буферы записи в HDF5.
        """
        if self._tracker.tracked_particles_count > 0:
            if self.save_initial_states:
                initial_states_to_write = self._drain_chunk_queue(
                    self._initial_chunks,
                    sort_by_particle_id=False,
                    force_finalize=True,
                )
                if initial_states_to_write is not None:
                    self._write_initial_states(initial_states_to_write)

            interactions_to_write = self._drain_chunk_queue(
                self._interaction_chunks,
                sort_by_particle_id=True,
                force_finalize=True,
            )
            if interactions_to_write is not None:
                self._format_and_write_interactions(interactions_to_write)

        self._initial_chunks.clear()
        self._interaction_chunks.clear()
        self._tracker.reset()

        super().finalize()


__all__ = [
    "BaseDataHandler",
    "DirectStreamHandler",
    "SensitiveVolumeHandler",
    "HistoryAssemblerHandler",
]
