"""
Модуль потоковых обработчиков данных симуляции (Data Handlers).
Реализует фильтрацию событий по чувствительным объемам, сборку полных историй частиц
и форматирование датасетов для записи в HDF5.
"""

import abc
import json
import logging
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

import h5py
import numpy as np
from numpy.typing import NDArray

from core.data.dataset_write_buffer import DEFAULT_BUFFER_SIZE, DatasetWriteBuffer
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
            for def_key, def_arr in (
                ('global_position', np.zeros((n_events, 3), dtype=target_float_dtype)),
                ('global_direction', np.zeros((n_events, 3), dtype=target_float_dtype)),
                ('process_code', np.zeros(n_events, dtype=np.uint8)),
                ('species_code', np.zeros(n_events, dtype=np.uint8)),
                ('energy_deposit', np.zeros(n_events, dtype=target_float_dtype)),
                ('scattering_angles', np.zeros((n_events, 2), dtype=target_float_dtype)),
                ('material_id', np.zeros(n_events, dtype=np.uint32)),
                ('Z', np.zeros(n_events, dtype=np.int8)),
                ('distance_traveled', np.zeros(n_events, dtype=target_float_dtype)),
            ):
                result.setdefault(def_key, def_arr)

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
        sensitive_volumes: List[SpatialNode],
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


class _FamilyTree:
    """
    Причинное семейное дерево частиц: корневой предок и все порождённые поколения.
    Отслеживает активных участников и накопленные срезы телеметрии до полного вымирания ветви.
    """

    __slots__ = ("members", "alive", "has_scored", "initial_slices", "interaction_slices")

    def __init__(self) -> None:
        self.members: Set[int] = set()
        self.alive: Set[int] = set()
        self.has_scored: bool = False
        self.initial_slices: Dict[int, Tuple[Mapping[str, np.ndarray], List[int]]] = {}
        self.interaction_slices: Dict[int, Tuple[Mapping[str, np.ndarray], List[int]]] = {}


class HistoryAssemblerHandler(SensitiveVolumeHandler):
    """
    Обработчик сборки полных причинных историй частиц, попавших в чувствительные объемы детекторов.
    Группирует первичных предков и вторичные поколения в семейные деревья по parent_ID,
    удерживает завершившиеся ветви при наличии ожидающих потомков и сбрасывает в HDF5 полные деревья
    только после завершения всех участников зарегистрированной семьи.
    """

    _CONSUMED_CHUNK_TYPES: FrozenSet[ChunkType] = frozenset({
        ChunkType.INITIAL_STATES,
        ChunkType.INTERACTIONS,
        ChunkType.DEAD_PARTICLES,
    })

    def __init__(
        self,
        sensitive_volumes: List[SpatialNode],
        save_initial_states: bool = True,
        floating_point_precision: str = "float32",
        compression: Optional[str] = None,
        compression_opts: int = 4,
        *,
        buffer_size: int = DEFAULT_BUFFER_SIZE,
    ) -> None:
        super().__init__(
            sensitive_volumes=sensitive_volumes,
            floating_point_precision=floating_point_precision,
            compression=compression,
            compression_opts=compression_opts,
            buffer_size=buffer_size,
        )
        self.save_initial_states = save_initial_states

        self._pid_to_tree: Dict[int, _FamilyTree] = {}
        self._deferred_trees: Set[_FamilyTree] = set()
        self._next_chunk_seq: int = 0

    @property
    def consumed_chunk_types(self) -> FrozenSet[ChunkType]:
        return self._CONSUMED_CHUNK_TYPES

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
            if len(dead_ids) > 0 or self._deferred_trees:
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

    def _get_or_create_tree(self, particle_id: int) -> _FamilyTree:
        """Возвращает существующее семейное дерево частицы или создаёт новое."""
        tree = self._pid_to_tree.get(particle_id)
        if tree is None:
            tree = _FamilyTree()
            tree.members.add(particle_id)
            tree.alive.add(particle_id)
            self._pid_to_tree[particle_id] = tree
        return tree

    def _merge_trees(self, tree_a: _FamilyTree, tree_b: _FamilyTree) -> _FamilyTree:
        """Объединяет два семейных дерева по стратегии union-by-size и возвращает объединённое дерево."""
        if tree_a is tree_b:
            return tree_a
        if len(tree_b.members) > len(tree_a.members):
            tree_a, tree_b = tree_b, tree_a

        tree_a.members.update(tree_b.members)
        tree_a.alive.update(tree_b.alive)
        tree_a.has_scored = tree_a.has_scored or tree_b.has_scored

        for seq_id, (chunk_ref, row_indices) in tree_b.initial_slices.items():
            existing = tree_a.initial_slices.get(seq_id)
            if existing is None:
                tree_a.initial_slices[seq_id] = (chunk_ref, row_indices)
            else:
                existing[1].extend(row_indices)

        for seq_id, (chunk_ref, row_indices) in tree_b.interaction_slices.items():
            existing = tree_a.interaction_slices.get(seq_id)
            if existing is None:
                tree_a.interaction_slices[seq_id] = (chunk_ref, row_indices)
            else:
                existing[1].extend(row_indices)

        for member_id in tree_b.members:
            self._pid_to_tree[member_id] = tree_a

        self._deferred_trees.discard(tree_b)
        if tree_a.alive:
            self._deferred_trees.discard(tree_a)

        return tree_a

    def _register_initial_chunk(self, data: Mapping[str, np.ndarray]) -> None:
        """Регистрирует участников чанка, связывает потомков с родителями и (опционально) сохраняет начальные состояния."""
        particle_ids = data['particle_ID']
        n_rows = len(particle_ids)
        if n_rows == 0:
            return

        pids = np.asarray(particle_ids, dtype=np.int64).tolist()
        parents = (
            np.asarray(data['parent_ID'], dtype=np.int64).tolist()
            if 'parent_ID' in data
            else [-1] * n_rows
        )

        chunk_copy: Optional[Dict[str, np.ndarray]] = None
        seq_id = -1
        if self.save_initial_states:
            chunk_copy = {key: np.array(val, copy=False) for key, val in data.items()}
            if 'parent_ID' not in chunk_copy:
                chunk_copy['parent_ID'] = np.full(n_rows, -1, dtype=ID)
            seq_id = self._next_chunk_seq
            self._next_chunk_seq += 1

        # Проход 1: регистрация всех участников чанка и (при save_initial_states=True) их начальных записей
        for row_idx in range(n_rows):
            pid = pids[row_idx]
            tree = self._get_or_create_tree(pid)
            tree.alive.add(pid)
            self._deferred_trees.discard(tree)

            if chunk_copy is not None:
                entry = tree.initial_slices.get(seq_id)
                if entry is None:
                    tree.initial_slices[seq_id] = (chunk_copy, [row_idx])
                else:
                    entry[1].append(row_idx)

        # Проход 2: слияние потомков с родителями независимо от порядка строк внутри чанка
        for row_idx in range(n_rows):
            parent_pid = parents[row_idx]
            if parent_pid < 0:
                continue
            parent_tree = self._pid_to_tree.get(parent_pid)
            if parent_tree is None:
                continue
            child_tree = self._pid_to_tree[pids[row_idx]]
            if parent_tree is not child_tree:
                self._merge_trees(parent_tree, child_tree)

    def _register_interactions_chunk(self, data: Mapping[str, np.ndarray]) -> None:
        """Регистрирует взаимодействия чанка по семейным деревьям и отмечает попадание в детекторы."""
        particle_ids = data['particle_ID']
        n_rows = len(particle_ids)
        if n_rows == 0:
            return

        chunk_copy: Dict[str, np.ndarray] = {key: np.array(val, copy=False) for key, val in data.items()}
        scored_mask = self._mask_target_volumes(chunk_copy['volume_id'])
        scored_list = scored_mask.tolist()
        pids = np.asarray(chunk_copy['particle_ID'], dtype=np.int64).tolist()

        seq_id = self._next_chunk_seq
        self._next_chunk_seq += 1

        for row_idx in range(n_rows):
            pid = pids[row_idx]
            tree = self._get_or_create_tree(pid)
            if scored_list[row_idx]:
                tree.has_scored = True

            entry = tree.interaction_slices.get(seq_id)
            if entry is None:
                tree.interaction_slices[seq_id] = (chunk_copy, [row_idx])
            else:
                entry[1].append(row_idx)

    @staticmethod
    def _gather_records_from_slices(
        slice_maps: Sequence[Mapping[int, Tuple[Mapping[str, np.ndarray], List[int]]]],
        *,
        sort_by_particle_id: bool = False,
    ) -> Optional[Dict[str, np.ndarray]]:
        """Объединяет векторные срезы чанков в единый SoA-пакет в строгом хронологическом порядке."""
        grouped: Dict[int, Tuple[Mapping[str, np.ndarray], List[int]]] = {}
        for slice_map in slice_maps:
            for seq_id, (chunk_ref, row_indices) in slice_map.items():
                existing = grouped.get(seq_id)
                if existing is None:
                    grouped[seq_id] = (chunk_ref, list(row_indices))
                else:
                    existing[1].extend(row_indices)

        if not grouped:
            return None

        ordered_seq_ids = sorted(grouped.keys())
        first_chunk = grouped[ordered_seq_ids[0]][0]
        field_names = tuple(first_chunk.keys())

        if len(ordered_seq_ids) == 1:
            chunk_ref, row_indices = grouped[ordered_seq_ids[0]]
            idx_arr = np.asarray(row_indices, dtype=np.intp)
            idx_arr.sort()
            merged = {field_name: chunk_ref[field_name][idx_arr] for field_name in field_names}
        else:
            per_field_parts: Dict[str, List[np.ndarray]] = {field_name: [] for field_name in field_names}
            for seq_id in ordered_seq_ids:
                chunk_ref, row_indices = grouped[seq_id]
                idx_arr = np.asarray(row_indices, dtype=np.intp)
                idx_arr.sort()
                for field_name in field_names:
                    per_field_parts[field_name].append(chunk_ref[field_name][idx_arr])
            merged = {
                field_name: np.concatenate(per_field_parts[field_name])
                for field_name in field_names
            }

        if sort_by_particle_id and 'particle_ID' in merged and len(merged['particle_ID']) > 1:
            sort_idx = np.argsort(merged['particle_ID'], kind='stable')
            merged = {field_name: field_arr[sort_idx] for field_name, field_arr in merged.items()}

        return merged

    def _write_trees(self, trees: Sequence[_FamilyTree]) -> None:
        """Записывает в буфер HDF5 начальные состояния и взаимодействия зарегистрированных деревьев."""
        scored_trees = [tree for tree in trees if tree.has_scored]
        if not scored_trees:
            return

        if self.save_initial_states:
            initial_states_to_write = self._gather_records_from_slices(
                [tree.initial_slices for tree in scored_trees],
                sort_by_particle_id=False,
            )
            if initial_states_to_write is not None:
                self._write_initial_states(initial_states_to_write)

        interactions_to_write = self._gather_records_from_slices(
            [tree.interaction_slices for tree in scored_trees],
            sort_by_particle_id=True,
        )
        if interactions_to_write is not None:
            self._format_and_write_interactions(interactions_to_write)

    def _process_dead_particles(
        self,
        dead_ids: np.ndarray,
        pending_parent_ids: Optional[np.ndarray] = None,
    ) -> None:
        """
        Обновляет живых участников семейных деревьев по списку dead_ids.
        Полностью вымершие деревья без ожидающих потомков сбрасываются в HDF5 (если scored)
        и освобождаются из памяти; при наличии потомков в pending_parent_ids дерево откладывается.
        """
        pending_set: Set[int] = (
            set(np.asarray(pending_parent_ids, dtype=np.int64).tolist())
            if pending_parent_ids is not None and len(pending_parent_ids) > 0
            else set()
        )

        candidate_trees: List[_FamilyTree] = []
        seen_tree_ids: Set[int] = set()

        for deferred_tree in list(self._deferred_trees):
            tree_key = id(deferred_tree)
            if tree_key not in seen_tree_ids:
                seen_tree_ids.add(tree_key)
                candidate_trees.append(deferred_tree)

        if len(dead_ids) > 0:
            dead_list = np.asarray(dead_ids, dtype=np.int64).tolist()
            for pid in dead_list:
                tree = self._pid_to_tree.get(pid)
                if tree is None:
                    continue
                tree.alive.discard(pid)
                if not tree.alive:
                    tree_key = id(tree)
                    if tree_key not in seen_tree_ids:
                        seen_tree_ids.add(tree_key)
                        candidate_trees.append(tree)

        ready_trees: List[_FamilyTree] = []
        for tree in candidate_trees:
            if tree.alive:
                self._deferred_trees.discard(tree)
                continue
            if pending_set and (tree.members & pending_set):
                self._deferred_trees.add(tree)
            else:
                self._deferred_trees.discard(tree)
                ready_trees.append(tree)

        if ready_trees:
            self._write_trees(ready_trees)
            for tree in ready_trees:
                for member_id in tree.members:
                    self._pid_to_tree.pop(member_id, None)

    def finalize(self) -> None:
        """
        Принудительный сброс оставшихся в буферах семейных историй при завершении симуляции
        и очистка внутренних накопителей; затем запись всего накопленного в буфере записи в файл.
        """
        remaining_trees: List[_FamilyTree] = []
        seen_tree_ids: Set[int] = set()

        for tree in self._pid_to_tree.values():
            tree_key = id(tree)
            if tree_key not in seen_tree_ids:
                seen_tree_ids.add(tree_key)
                remaining_trees.append(tree)

        for tree in self._deferred_trees:
            tree_key = id(tree)
            if tree_key not in seen_tree_ids:
                seen_tree_ids.add(tree_key)
                remaining_trees.append(tree)

        if remaining_trees:
            self._write_trees(remaining_trees)

        self._pid_to_tree.clear()
        self._deferred_trees.clear()

        super().finalize()


__all__ = [
    "BaseDataHandler",
    "DirectStreamHandler",
    "SensitiveVolumeHandler",
    "HistoryAssemblerHandler",
]
