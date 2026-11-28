"""
Модульные и стресс-тесты Data-Oriented трекера генеалогии (GenealogyTracker)
и расширенных режимов сборки историй в HistoryAssemblerHandler.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any, Sequence
import unittest

import h5py
import numpy as np

from core.data.data_handlers import HistoryAssemblerHandler
from core.data.data_manager import DataManager
from core.data.genealogy_tracker import MAX_SLOT_CAPACITY, GenealogyTracker
from core.geometry.flattened_scene import FlattenedScene
from core.geometry.geometries import Box
from core.geometry.volumes import Volume
from core.materials.materials import Material
from core.other.typing_definitions import ID
from core.physics.interaction_buffers import ChunkType
from core.transport.simulation_managers import SimulationManager
from verification.common.history_classifier import (
    CollimatorExitPlaneHandler,
    PhotonComponent,
)
from verification.common.transport_and_telemetry import (
    audit_manager_telemetry_energy_balance,
    resolve_compact_family_roots,
)
from verification.run_verification import _validate_domain_experiments


def _make_init_chunk(pids: Sequence[int], parent_ids: Sequence[int]) -> dict[str, Any]:
    count = len(pids)
    return {
        "type": ChunkType.INITIAL_STATES,
        "data": {
            "particle_ID": np.array(pids, dtype=ID),
            "parent_ID": np.array(parent_ids, dtype=ID),
            "emission_time": np.linspace(0.0, 1.0, count, dtype=np.float64),
            "emission_energy": np.full(count, 0.140, dtype=np.float64),
            "pos_x": np.zeros(count, dtype=np.float64),
            "pos_y": np.zeros(count, dtype=np.float64),
            "pos_z": np.zeros(count, dtype=np.float64),
            "dir_x": np.zeros(count, dtype=np.float64),
            "dir_y": np.zeros(count, dtype=np.float64),
            "dir_z": np.ones(count, dtype=np.float64),
        },
    }


def _make_inter_chunk(
    pids: Sequence[int],
    volume_ids: Sequence[int],
    energy_deposits: Sequence[float] | None = None,
) -> dict[str, Any]:
    count = len(pids)
    edep = (
        np.full(count, 0.05, dtype=np.float64)
        if energy_deposits is None
        else np.array(energy_deposits, dtype=np.float64)
    )
    return {
        "type": ChunkType.INTERACTIONS,
        "data": {
            "particle_ID": np.array(pids, dtype=ID),
            "volume_id": np.array(volume_ids, dtype=np.uint32),
            "pos_x": np.zeros(count, dtype=np.float64),
            "pos_y": np.zeros(count, dtype=np.float64),
            "pos_z": np.zeros(count, dtype=np.float64),
            "dir_x": np.zeros(count, dtype=np.float64),
            "dir_y": np.zeros(count, dtype=np.float64),
            "dir_z": np.ones(count, dtype=np.float64),
            "energy_deposit": edep,
            "process_id": np.ones(count, dtype=np.uint8),
            "scattering_theta": np.zeros(count, dtype=np.float64),
            "scattering_phi": np.zeros(count, dtype=np.float64),
            "material_id": np.zeros(count, dtype=np.uint32),
            "Z": np.full(count, 53, dtype=np.int8),
            "species": np.zeros(count, dtype=np.uint8),
            "distance_traveled": np.ones(count, dtype=np.float64),
        },
    }


class TestGenealogyTrackerAndAssembler(unittest.TestCase):
    """Тесты инвариантов GenealogyTracker и краевых режимов HistoryAssemblerHandler."""

    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.h5_path = Path(self._tmp_dir.name) / "genealogy_test.h5"

        self.world = Volume(geometry=Box(1000.0, 1000.0, 1000.0), material=Material(name="Air"), name="World")
        self.collimator = Volume(geometry=Box(400.0, 400.0, 20.0), material=Material(name="Pb"), name="Collimator")
        self.det_1 = Volume(geometry=Box(400.0, 400.0, 10.0), material=Material(name="NaI"), name="Detector_1")
        self.det_2 = Volume(geometry=Box(400.0, 400.0, 10.0), material=Material(name="NaI"), name="Detector_2")
        self.world.add_child(self.collimator)
        self.world.add_child(self.det_1)
        self.world.add_child(self.det_2)

        flat_nodes = [vol for vol, _, _ in FlattenedScene(self.world).flat_list]
        self.world_id = next(idx for idx, vol in enumerate(flat_nodes) if vol is self.world)
        self.collimator_id = next(idx for idx, vol in enumerate(flat_nodes) if vol is self.collimator)
        self.det_1_id = next(idx for idx, vol in enumerate(flat_nodes) if vol is self.det_1)
        self.det_2_id = next(idx for idx, vol in enumerate(flat_nodes) if vol is self.det_2)

    def tearDown(self) -> None:
        self._tmp_dir.cleanup()

    def _bind_writer(self, handler: HistoryAssemblerHandler) -> DataManager:
        manager = DataManager(filename=self.h5_path, handlers=[handler], swmr=False)
        return manager

    def test_four_generation_cascade_reverse_order_in_chunk(self) -> None:
        """
        Четырёхпоколенный каскад K -> L -> M -> N (1000 -> 1001 -> 1002 -> 1003),
        записанный в обратном порядке внутри одного чанка INITIAL_STATES:
        попадание младшего правнука (1003) в детектор сохраняет всю семью из 4 частиц.
        """
        handler = HistoryAssemblerHandler(sensitive_volumes=[self.det_1], save_initial_states=True)
        self._bind_writer(handler)

        handler.process_chunk(_make_init_chunk([1003, 1002, 1001, 1000], [1002, 1001, 1000, -1]))
        handler.process_chunk(
            _make_inter_chunk(
                [1000, 1001, 1002, 1003],
                [self.collimator_id, self.world_id, self.collimator_id, self.det_1_id],
            )
        )
        handler.process_chunk({
            "type": ChunkType.DEAD_PARTICLES,
            "data": np.array([1000, 1001, 1002, 1003], dtype=ID),
        })

        self.assertEqual(handler.tracked_particles_count, 0)
        handler.finalize()

        with h5py.File(self.h5_path, "r") as h5_file:
            saved_init_pids = h5_file["initial_states/particle_ID"][:].tolist()
            self.assertEqual(saved_init_pids, [1003, 1002, 1001, 1000])
            world_pids = set(h5_file["interactions/World/particle_ID"][:].tolist())
            det_pids = set(h5_file["interactions/Detector_1/particle_ID"][:].tolist())
            self.assertEqual(world_pids, {1000, 1001, 1002})
            self.assertEqual(det_pids, {1003})

    def test_deferred_family_released_when_pending_secondary_dropped_at_stop_time(self) -> None:
        """
        Если родитель удерживался из-за pending_parent_ids, но его вторичный потомок
        был отброшен по условию emission_time >= stop_time (никогда не прислал INITIAL_STATES),
        следующий такт DEAD_PARTICLES без этого родителя в pending_parent_ids обязан
        корректно сбросить и освободить отложенную семью без утечки слотов.
        """
        handler = HistoryAssemblerHandler(sensitive_volumes=[self.det_1], save_initial_states=True)
        self._bind_writer(handler)

        # Семья 700 (зачётная) и семья 800 (фоновая) обе имеют отложенных потомков на такте 1
        handler.process_chunk(_make_init_chunk([700, 800], [-1, -1]))
        handler.process_chunk(_make_inter_chunk([700, 800], [self.det_1_id, self.collimator_id]))
        handler.process_chunk({
            "type": ChunkType.DEAD_PARTICLES,
            "data": np.array([700, 800], dtype=ID),
            "pending_parent_ids": np.array([700, 800], dtype=ID),
        })
        self.assertEqual(handler.deferred_families_count, 2)
        self.assertEqual(handler.tracked_particles_count, 2)

        # На такте 2 потомки 700 и 800 отброшены по stop_time; приходит пустой DEAD_PARTICLES
        handler.process_chunk({
            "type": ChunkType.DEAD_PARTICLES,
            "data": np.empty(0, dtype=ID),
            "pending_parent_ids": np.empty(0, dtype=ID),
        })
        self.assertEqual(handler.deferred_families_count, 0)
        self.assertEqual(handler.tracked_particles_count, 0)

        handler.finalize()
        with h5py.File(self.h5_path, "r") as h5_file:
            saved_pids = set(h5_file["initial_states/particle_ID"][:].tolist())
            self.assertEqual(saved_pids, {700})

    def test_long_lived_head_family_compacts_retained_chunks_and_high_pid_offset(self) -> None:
        """
        Долгоживущая частица со стартовым смещением Stateful Resume (pid = 10^12)
        не блокирует сброс последующих чанков, сжимает свой чанк до RETAIN-среза
        и не мешает многократному росту и очистке хеш-таблицы без tombstones-деградации.
        """
        tracker = GenealogyTracker(initial_capacity=64)
        base_pid = 10**12

        # Запускаем 40 циклов по 200 частиц с удалением, проверяя отсутствие накопления tombstones
        for batch_idx in range(40):
            start_pid = base_pid + batch_idx * 10000
            pids = np.arange(start_pid, start_pid + 200, dtype=np.int64)
            parents = np.full(200, -1, dtype=np.int64)
            parents[1::2] = pids[0::2]
            tracker.register_initial(pids, parents)
            ready = tracker.mark_dead_and_pending(pids)
            self.assertEqual(ready, 100)
            tracker.release_ready_families()
            self.assertEqual(tracker.tracked_particles_count, 0)

        # Проверка сжатия удерживаемых чанков в HistoryAssemblerHandler при долгоживущем предке
        handler = HistoryAssemblerHandler(sensitive_volumes=[self.det_1], save_initial_states=True)
        self._bind_writer(handler)

        long_pid = base_pid + 9_999_999
        bg_pids = [base_pid + idx for idx in range(1, 501)]
        handler.process_chunk(_make_init_chunk([long_pid, *bg_pids], [-1] * 501))
        handler.process_chunk(
            _make_inter_chunk([long_pid, *bg_pids], [self.collimator_id] + [self.world_id] * 500)
        )
        # Фоновые 500 частиц умирают, а long_pid продолжает лететь
        handler.process_chunk({
            "type": ChunkType.DEAD_PARTICLES,
            "data": np.array(bg_pids, dtype=ID),
        })
        self.assertEqual(handler.tracked_particles_count, 1)
        self.assertEqual(handler.retained_initial_chunks_count, 1)
        self.assertEqual(handler.retained_interaction_chunks_count, 1)

        # Позднее рождается потомок long_pid + 1, попадает в детектор, и оба умирают
        child_pid = long_pid + 1
        handler.process_chunk(_make_init_chunk([child_pid], [long_pid]))
        handler.process_chunk(_make_inter_chunk([child_pid], [self.det_1_id]))
        handler.process_chunk({
            "type": ChunkType.DEAD_PARTICLES,
            "data": np.array([long_pid, child_pid], dtype=ID),
        })
        self.assertEqual(handler.tracked_particles_count, 0)
        self.assertEqual(handler.retained_initial_chunks_count, 0)

        handler.finalize()
        with h5py.File(self.h5_path, "r") as h5_file:
            saved_pids = h5_file["initial_states/particle_ID"][:].tolist()
            self.assertEqual(saved_pids, [long_pid, child_pid])

    def test_coincidence_multiplicity_and_energy_threshold_filtering(self) -> None:
        """
        Проверка расширяемых критериев отбора семей:
        min_coincidence_detectors=2 и min_energy_deposit отбирают только совпадения
        между двумя детекторами с надпороговым суммарным энерговыделением (сценарий ПЭТ).
        """
        handler = HistoryAssemblerHandler(
            sensitive_volumes=[self.det_1, self.det_2],
            save_initial_states=True,
            min_coincidence_detectors=2,
            min_energy_deposit=0.400,
        )
        self._bind_writer(handler)

        # Семья 10 (11 + 12): попала только в det_1 (отсекается по кратности < 2)
        # Семья 20 (21 + 22): попала в det_1 и det_2, но суммарная энергия 0.10 < 0.40 (отсекается по порогу)
        # Семья 30 (31 + 32): аннигиляционная пара 2 x 0.511 МэВ в det_1 и det_2 (принимается!)
        handler.process_chunk(
            _make_init_chunk(
                [10, 11, 12, 20, 21, 22, 30, 31, 32],
                [-1, 10, 10, -1, 20, 20, -1, 30, 30],
            )
        )
        handler.process_chunk(
            _make_inter_chunk(
                [11, 12, 21, 22, 31, 32],
                [self.det_1_id, self.det_1_id, self.det_1_id, self.det_2_id, self.det_1_id, self.det_2_id],
                energy_deposits=[0.511, 0.511, 0.05, 0.05, 0.511, 0.511],
            )
        )
        handler.process_chunk({
            "type": ChunkType.DEAD_PARTICLES,
            "data": np.array([10, 11, 12, 20, 21, 22, 30, 31, 32], dtype=ID),
        })
        handler.finalize()

        with h5py.File(self.h5_path, "r") as h5_file:
            saved_pids = set(h5_file["initial_states/particle_ID"][:].tolist())
            self.assertEqual(saved_pids, {30, 31, 32})

    def test_interactions_without_initial_states_and_external_parent_id(self) -> None:
        """
        Корректная обработка чанка INTERACTIONS без предшествующего INITIAL_STATES,
        дублирующихся dead_ids и внешнего несуществующего parent_ID.
        """
        handler = HistoryAssemblerHandler(sensitive_volumes=[self.det_1], save_initial_states=False)
        self._bind_writer(handler)

        # Ребёнок 901 ссылается на несуществующего внешнего родителя 899 (из прошлого запуска)
        handler.process_chunk(_make_init_chunk([901], [899]))
        # Частица 902 приходит сразу в INTERACTIONS без INITIAL_STATES
        handler.process_chunk(_make_inter_chunk([901, 902], [self.world_id, self.det_1_id]))
        handler.process_chunk({
            "type": ChunkType.DEAD_PARTICLES,
            "data": np.array([901, 901, 902, 902], dtype=ID),
        })
        self.assertEqual(handler.tracked_particles_count, 0)
        handler.finalize()

        with h5py.File(self.h5_path, "r") as h5_file:
            det_pids = set(h5_file["interactions/Detector_1/particle_ID"][:].tolist())
            self.assertEqual(det_pids, {902})
            self.assertNotIn("World", h5_file["interactions"])

    def test_multistep_rehash_with_live_trees_deferred_roots_and_fragmented_free_slots(self) -> None:
        """
        Многоступенчатое расширение ёмкости (64 -> 128 -> 256) при наличии в таблице
        живых многопоколенных семей, отложенных корней (deferred_roots) и фрагментированного
        стека свободных слотов (free_slots).
        """
        tracker = GenealogyTracker(initial_capacity=64)
        self.assertEqual(tracker.slot_capacity, 64)

        target_lut = np.array([False, True], dtype=np.bool_)
        group_lut = np.array([-1, 0], dtype=np.int32)

        # Создаём 10 семей по 4 частицы (40 слотов из 64)
        init_pids = []
        init_parents = []
        for fam_idx in range(10):
            root_id = 1000 + fam_idx * 10
            init_pids.extend([root_id, root_id + 1, root_id + 2, root_id + 3])
            init_parents.extend([-1, root_id, root_id + 1, root_id + 2])
        tracker.register_initial(np.array(init_pids, dtype=np.int64), np.array(init_parents, dtype=np.int64))

        # Семьи 0..4 умирают и освобождаются (фрагментируя стек free_slots: 20 свободных + 24 исходных)
        dead_first = [1000 + fam_idx * 10 + step for fam_idx in range(5) for step in range(4)]
        ready_cnt = tracker.mark_dead_and_pending(np.array(dead_first, dtype=np.int64))
        self.assertEqual(ready_cnt, 5)
        tracker.release_ready_families()
        self.assertEqual(tracker.tracked_particles_count, 20)

        # Семья 5 (root=1050) отмечается в детекторе, умирает, но удерживается в deferred_roots
        tracker.register_interactions(
            np.array([1053], dtype=np.int64),
            np.array([1], dtype=np.int64),
            target_lut,
            group_lut,
            np.array([0.14], dtype=np.float64),
        )
        fam5_pids = np.array([1050, 1051, 1052, 1053], dtype=np.int64)
        ready_cnt = tracker.mark_dead_and_pending(fam5_pids, np.array([1053], dtype=np.int64))
        self.assertEqual(ready_cnt, 0)
        self.assertEqual(tracker.deferred_families_count, 1)

        # Семья 6 (root=1060) остаётся живой и зачётной
        tracker.register_interactions(
            np.array([1062], dtype=np.int64),
            np.array([1], dtype=np.int64),
            target_lut,
            group_lut,
            np.array([0.14], dtype=np.float64),
        )

        # Вставляем 60 новых частиц -> расширение 64 -> 128 с переносом живых деревьев и deferred_roots
        batch_a = np.arange(5000, 5060, dtype=np.int64)
        tracker.register_initial(batch_a)
        self.assertEqual(tracker.slot_capacity, 128)
        self.assertEqual(tracker.deferred_families_count, 1)

        # Вставляем ещё 80 новых частиц -> второе расширение 128 -> 256
        batch_b = np.arange(6000, 6080, dtype=np.int64)
        tracker.register_initial(batch_b)
        self.assertEqual(tracker.slot_capacity, 256)
        self.assertEqual(tracker.tracked_particles_count, 20 + 60 + 80)

        # Завершаем все оставшиеся живые семьи (6..9, batch_a, batch_b) и освобождаем deferred семью 5
        remaining_fams = [1000 + fam_idx * 10 + step for fam_idx in range(6, 10) for step in range(4)]
        all_dead = np.concatenate([np.array(remaining_fams, dtype=np.int64), batch_a, batch_b])
        ready_cnt = tracker.mark_dead_and_pending(all_dead)
        self.assertEqual(ready_cnt, 1 + 4 + 60 + 80)

        probe_rows = np.array([1050, 1053, 1060, 1063, 1070, 5000, 6079], dtype=np.int64)
        emit_idx, retain_idx = tracker.classify_chunk_rows(probe_rows)
        self.assertEqual(retain_idx.tolist(), [])
        self.assertEqual(probe_rows[emit_idx].tolist(), [1050, 1053, 1060, 1063])

        tracker.release_ready_families()
        self.assertEqual(tracker.tracked_particles_count, 0)
        self.assertEqual(tracker.deferred_families_count, 0)

    def test_cumulative_ready_roots_transaction_and_exception_safety(self) -> None:
        """
        Проверка инварианта транзакции CNT_READY > 0 ([CRITICAL-1]):
        1. Повторные вызовы mark_dead_and_pending до release_ready_families накапливают ready_roots без потерь.
        2. Попытка мутировать реестр (register_initial / register_interactions) до освобождения бросает RuntimeError.
        3. Исключение при записи в HDF5 внутри HistoryAssemblerHandler всё равно освобождает слоты в finally.
        """
        tracker = GenealogyTracker(initial_capacity=64)
        target_lut = np.array([True], dtype=np.bool_)
        group_lut = np.array([0], dtype=np.int32)

        tracker.register_initial(np.array([1, 2], dtype=np.int64))
        tracker.register_interactions(
            np.array([1, 2], dtype=np.int64),
            np.array([0, 0], dtype=np.int64),
            target_lut,
            group_lut,
        )

        # Первый вызов mark_dead_and_pending завершает семью 1, второй — семью 2, третий — пустой
        self.assertEqual(tracker.mark_dead_and_pending(np.array([1], dtype=np.int64)), 1)
        with self.assertRaises(RuntimeError):
            tracker.register_initial(np.array([3], dtype=np.int64))
        with self.assertRaises(RuntimeError):
            tracker.register_interactions(
                np.array([2], dtype=np.int64),
                np.array([0], dtype=np.int64),
                target_lut,
                group_lut,
            )

        self.assertEqual(tracker.mark_dead_and_pending(np.array([2], dtype=np.int64)), 2)
        self.assertEqual(tracker.mark_dead_and_pending(np.empty(0, dtype=np.int64)), 2)

        emit_idx, _ = tracker.classify_chunk_rows(np.array([1, 2], dtype=np.int64))
        self.assertEqual(emit_idx.tolist(), [0, 1])
        tracker.release_ready_families()
        self.assertEqual(tracker.tracked_particles_count, 0)

        # Проверка гарантии finally при сбое writer_callback в HistoryAssemblerHandler
        handler = HistoryAssemblerHandler(sensitive_volumes=[self.det_1], save_initial_states=True, buffer_size=1)

        def failing_writer(_op: Any) -> None:
            raise OSError("Искусственный сбой записи HDF5")

        handler.set_writer_callback(failing_writer)
        handler.process_chunk(_make_init_chunk([42], [-1]))
        handler.process_chunk(_make_inter_chunk([42], [self.det_1_id]))
        with self.assertRaises(OSError):
            handler.process_chunk({"type": ChunkType.DEAD_PARTICLES, "data": np.array([42], dtype=ID)})

        self.assertEqual(handler.tracked_particles_count, 0)
        # Следующий чанк регистрируется штатно без блокировки RuntimeError
        handler.process_chunk(_make_init_chunk([43], [-1]))
        self.assertEqual(handler.tracked_particles_count, 1)

    def test_coincidence_over_64_detectors_and_rayleigh_zero_edep_guard(self) -> None:
        """
        1. При min_coincidence_detectors > 1 сцена с > 64 чувствительными группами или безымянным
           чувствительным объёмом немедленно выбрасывает ValueError ([CRITICAL-2]).
        2. При min_energy_deposit > 0 упругое рассеяние (edep == 0) не выставляет ложный бит детектора ([MINOR-3]).
        """
        many_world = Volume(geometry=Box(2000.0, 2000.0, 2000.0), material=Material(name="Air"), name="World")
        detectors_65 = []
        for idx in range(65):
            det_vol = Volume(geometry=Box(10.0, 10.0, 10.0), material=Material(name="NaI"), name=f"Det_{idx}")
            many_world.add_child(det_vol)
            detectors_65.append(det_vol)

        with self.assertRaises(ValueError):
            HistoryAssemblerHandler(sensitive_volumes=detectors_65, min_coincidence_detectors=2)

        unnamed_world = Volume(geometry=Box(500.0, 500.0, 500.0), material=Material(name="Air"), name="World")
        unnamed_det = Volume(geometry=Box(10.0, 10.0, 10.0), material=Material(name="NaI"), name="")
        unnamed_world.add_child(unnamed_det)
        with self.assertRaises(ValueError):
            HistoryAssemblerHandler(sensitive_volumes=[unnamed_det], min_coincidence_detectors=2)

        # Упругое рассеяние с нулевым edep во втором кристалле не даёт ложного ПЭТ-совпадения
        handler = HistoryAssemblerHandler(
            sensitive_volumes=[self.det_1, self.det_2],
            save_initial_states=True,
            min_coincidence_detectors=2,
            min_energy_deposit=0.400,
        )
        self._bind_writer(handler)
        handler.process_chunk(_make_init_chunk([70, 71, 72], [-1, 70, 70]))
        handler.process_chunk(
            _make_inter_chunk(
                [71, 72],
                [self.det_1_id, self.det_2_id],
                energy_deposits=[0.511, 0.0],
            )
        )
        handler.process_chunk({"type": ChunkType.DEAD_PARTICLES, "data": np.array([70, 71, 72], dtype=ID)})
        handler.finalize()
        with h5py.File(self.h5_path, "r") as h5_file:
            self.assertNotIn("initial_states", h5_file)

    def test_lbyl_shape_and_capacity_contracts(self) -> None:
        """Проверка предусловий LBYL на размерности входных массивов и пределы ёмкости ([MAJOR-1], [MINOR-2])."""
        with self.assertRaises(ValueError):
            GenealogyTracker(initial_capacity=0)
        with self.assertRaises(ValueError):
            GenealogyTracker(initial_capacity=MAX_SLOT_CAPACITY + 1)

        tracker = GenealogyTracker(initial_capacity=64, min_energy_deposit=0.1)
        target_lut = np.array([True], dtype=np.bool_)
        group_lut = np.array([0], dtype=np.int32)

        with self.assertRaises(ValueError):
            tracker.register_initial(np.zeros((2, 2), dtype=np.int64))
        with self.assertRaises(ValueError):
            tracker.register_initial(np.array([1, 2], dtype=np.int64), np.array([-1], dtype=np.int64))
        with self.assertRaises(ValueError):
            tracker.register_interactions(
                np.array([1, 2], dtype=np.int64),
                np.array([0], dtype=np.int64),
                target_lut,
                group_lut,
                np.array([0.2, 0.2], dtype=np.float64),
            )
        with self.assertRaises(ValueError):
            tracker.register_interactions(
                np.array([1, 2], dtype=np.int64),
                np.array([0, 0], dtype=np.int64),
                target_lut,
                group_lut,
                np.array([0.2], dtype=np.float64),
            )
        with self.assertRaises(ValueError):
            tracker.register_interactions(
                np.array([1], dtype=np.int64),
                np.array([0], dtype=np.int64),
                target_lut,
                group_lut,
                None,
            )
        with self.assertRaises(ValueError):
            tracker.classify_chunk_rows(np.zeros((1, 2), dtype=np.int64))

    def test_collect_pending_parent_ids_from_activation_buffer_and_uncollided_bank(self) -> None:
        """
        Проверка SimulationManager._collect_pending_parent_ids ([MAJOR-3]):
        собираются только неотрицательные parent_ID из активной части SecondaryActivationBuffer
        и из слотов ParticleBank с (is_active=True & is_uncollided=True).
        """
        dummy_world = Volume(geometry=Box(100.0, 100.0, 100.0), material=Material(name="Air"), name="World")
        manager = SimulationManager(scene=dummy_world, particles_number=8)

        # Пустое состояние возвращает кэшированный пустой массив
        self.assertEqual(manager._collect_pending_parent_ids().tolist(), [])

        act_buf = manager.secondary_source.activation_buffer
        act_buf.parent_ID[0] = np.int64(501)
        act_buf.parent_ID[1] = np.int64(-1)
        act_buf.cursor[0] = np.int64(2)

        # Слот 0: активная непростолкновённая вторичная частица (берётся: 502)
        manager.bank.state.is_active[0] = True
        manager.bank.state.is_uncollided[0] = True
        manager.bank.initial_state.parent_ID[0] = np.int64(502)

        # Слот 1: активная, но уже испытавшая столкновение (не берётся: INITIAL_STATES уже записан)
        manager.bank.state.is_active[1] = True
        manager.bank.state.is_uncollided[1] = False
        manager.bank.initial_state.parent_ID[1] = np.int64(503)

        # Слот 2: неактивная (не берётся)
        manager.bank.state.is_active[2] = False
        manager.bank.state.is_uncollided[2] = True
        manager.bank.initial_state.parent_ID[2] = np.int64(504)

        # Слот 3: активная первичная частица с parent_ID = -1 (не берётся)
        manager.bank.state.is_active[3] = True
        manager.bank.state.is_uncollided[3] = True
        manager.bank.initial_state.parent_ID[3] = np.int64(-1)

        collected = set(manager._collect_pending_parent_ids().tolist())
        self.assertEqual(collected, {501, 502})

    def test_compact_family_roots_and_high_offset_energy_audit(self) -> None:
        """
        Проверка компактного резолвера корней resolve_compact_family_roots и аудита энергии
        при гигантском стартовом смещении particle_id_start = 10^12 (без аллокации max_pid + 1).
        """
        offset = 10**12
        # Неотсортированное 4-поколенное дерево: offset+10 -> offset+11 -> offset+12 -> offset+13
        pids = np.array([offset + 13, offset + 11, offset + 10, offset + 12, offset + 99], dtype=np.int64)
        parents = np.array([offset + 12, offset + 10, -1, offset + 11, -1], dtype=np.int64)
        roots = resolve_compact_family_roots(pids, parents)
        self.assertEqual(
            roots.tolist(),
            [offset + 10, offset + 10, offset + 10, offset + 10, offset + 99],
        )

        # Глубокая перетасованная цепочка из 150 поколений (проверка логарифмического удвоения указателей)
        chain_depth = 150
        ordered_chain = np.arange(offset + 1000, offset + 1000 + chain_depth, dtype=np.int64)
        ordered_parents = np.empty(chain_depth, dtype=np.int64)
        ordered_parents[0] = -1
        ordered_parents[1:] = ordered_chain[:-1]
        perm = np.concatenate(
            [np.arange(1, chain_depth, 2, dtype=np.int64), np.arange(0, chain_depth, 2, dtype=np.int64)]
        )[::-1]
        deep_roots = resolve_compact_family_roots(ordered_chain[perm], ordered_parents[perm])
        self.assertTrue(np.all(deep_roots == offset + 1000))

        # Аудит сохранения энергии на смещенных ID:
        # Первичный (offset+10, E=0.140) -> фотоэффект dE=0.065 + вторичный (offset+11, E=0.075), вылетевший наружу;
        # Первичный (offset+99, E=0.140) -> полное поглощение dE=0.140.
        initial_states = {
            "particle_ID": np.array([offset + 10, offset + 11, offset + 99], dtype=np.int64),
            "parent_ID": np.array([-1, offset + 10, -1], dtype=np.int64),
            "emission_energy": np.array([0.140, 0.075, 0.140], dtype=np.float64),
        }
        interactions = {
            "particle_ID": np.array([offset + 10, offset + 99], dtype=np.int64),
            "process_id": np.array([0, 0], dtype=np.int64),
            "energy_deposit": np.array([0.065, 0.140], dtype=np.float64),
        }
        escaped = {
            "particle_ID": np.array([offset + 11], dtype=np.int64),
        }
        audit, max_imb = audit_manager_telemetry_energy_balance(
            initial_states=initial_states,
            interactions=interactions,
            escaped_particles=escaped,
            total_activations_recorded=1,
            total_secondary_emitted_count=1,
            min_energy=1e-3,
        )
        self.assertTrue(audit.passed)
        self.assertLess(max_imb, 1e-15)
        self.assertAlmostEqual(audit.total_initial_energy, 0.280, places=12)
        self.assertAlmostEqual(audit.total_deposited_energy, 0.205, places=12)
        self.assertAlmostEqual(audit.total_escaped_energy, 0.075, places=12)

    def test_collimator_exit_plane_septal_fluorescence_and_root_origin(self) -> None:
        """
        Проверка CollimatorExitPlaneHandler: вторичный рентген из септы (parent_ID >= 0)
        классифицируется как SEPTAL_FLUORESCENCE, а смещение relative_x/y считается от root_id.
        """
        handler = CollimatorExitPlaneHandler(
            z_enter_face=0.0,
            z_exit_face=35.0,
            aperture_size_x=100.0,
            aperture_size_y=100.0,
            hole_diameter=1.5,
            septa=0.2,
            primary_energy=0.1405,
            total_emitted=10,
        )
        # Первичный 100 рожден в источнике (x=5.0, y=-3.0, z=-100.0) и поглощен в септе;
        # его потомок 101 рожден в септе (x=12.0, y=4.0, z=20.0) с энергией 0.075 МэВ и вышел в (x=15.0, y=7.0, z=35.0).
        handler.process_chunk({
            "type": ChunkType.INITIAL_STATES,
            "data": {
                "particle_ID": np.array([100, 101], dtype=np.int64),
                "parent_ID": np.array([-1, 100], dtype=np.int64),
                "emission_energy": np.array([0.1405, 0.075], dtype=np.float64),
                "pos_x": np.array([5.0, 12.0], dtype=np.float64),
                "pos_y": np.array([-3.0, 4.0], dtype=np.float64),
                "pos_z": np.array([-100.0, 20.0], dtype=np.float64),
            },
        })
        handler.process_chunk({
            "type": ChunkType.ESCAPED_PARTICLES,
            "data": {
                "particle_ID": np.array([101], dtype=np.int64),
                "pos_x": np.array([15.0], dtype=np.float64),
                "pos_y": np.array([7.0], dtype=np.float64),
                "pos_z": np.array([35.0], dtype=np.float64),
            },
        })
        classified = handler.classified_result
        self.assertEqual(classified.particle_id.tolist(), [101])
        self.assertEqual(classified.parent_id.tolist(), [100])
        self.assertEqual(classified.component.tolist(), [int(PhotonComponent.SEPTAL_FLUORESCENCE)])
        # relative_x = 15.0 - 5.0 = 10.0; relative_y = 7.0 - (-3.0) = 10.0 (от корня 100, а не септы!)
        self.assertAlmostEqual(float(classified.relative_x[0]), 10.0, places=9)
        self.assertAlmostEqual(float(classified.relative_y[0]), 10.0, places=9)
        self.assertAlmostEqual(float(classified.final_energy[0]), 0.075, places=9)

    def test_cli_domain_experiment_validation_fail_fast(self) -> None:
        """Проверка Fail-Fast валидации аргумента --experiments для доменов collimators и physics."""
        parser = argparse.ArgumentParser()
        _validate_domain_experiments(parser, "collimators", {"exp01", "exp06"})
        _validate_domain_experiments(parser, "physics", {"exp07", "exp08"})

        with self.assertRaises(SystemExit):
            _validate_domain_experiments(parser, "collimators", {"exp07"})
        with self.assertRaises(SystemExit):
            _validate_domain_experiments(parser, "collimators", {"exp08"})
        with self.assertRaises(SystemExit):
            _validate_domain_experiments(parser, "all", {"exp08"})
        with self.assertRaises(SystemExit):
            _validate_domain_experiments(parser, "physics", {"all", "exp01"})


if __name__ == "__main__":
    unittest.main()
