"""
Высокоуровневый Data-Oriented трекер причинной генеалогии семей частиц (GenealogyTracker).

Инкапсулирует предвыделенный SoA-буфер GenealogyBuffers, динамическое расширение ёмкости
степенями двойки и вызовы @njit-ядер регистрации рождений, взаимодействий, завершения
трекинга и классификации строк потоковых чанков.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from core.data.genealogy_kernels import (
    CNT_ACTIVE_SLOTS,
    CNT_DEFERRED,
    CNT_FREE_TOP,
    CNT_READY,
    EMPTY_KEY,
    GenealogyBuffers,
    classify_chunk_rows_kernel,
    count_active_deferred_kernel,
    has_particle_kernel,
    mark_dead_and_pending_kernel,
    register_initial_kernel,
    register_interactions_kernel,
    rehash_table_kernel,
    release_ready_families_kernel,
)

MIN_SLOT_CAPACITY: int = 64
DEFAULT_INITIAL_SLOT_CAPACITY: int = 65536
MAX_SLOT_CAPACITY: int = 1 << 30
_EMPTY_INT64: NDArray[np.int64] = np.empty(0, dtype=np.int64)
_EMPTY_INT64.flags.writeable = False
_EMPTY_FLOAT64: NDArray[np.float64] = np.empty(0, dtype=np.float64)
_EMPTY_FLOAT64.flags.writeable = False


def _next_power_of_two(target_size: int) -> int:
    """Возвращает наименьшую степень двойки >= max(MIN_SLOT_CAPACITY, target_size) в пределах int32."""
    clamped = max(MIN_SLOT_CAPACITY, int(target_size))
    result = 1 << (clamped - 1).bit_length()
    if result > MAX_SLOT_CAPACITY:
        raise OverflowError(
            f"Требуемая ёмкость слотов GenealogyTracker ({result}) превышает предел int32 ({MAX_SLOT_CAPACITY})."
        )
    return result


class GenealogyTracker:
    """
    Переиспользуемый реестр причинных семейных деревьев частиц на плоских буферах NumPy/Numba.

    Поддерживает произвольную глубину каскадов вторичного излучения, несмежные идентификаторы
    particle_ID (включая досчёт Stateful Resume), удержание семей с ожидающими потомками,
    а также отбор по числу задетых групп детекторов (min_detectors, до 64 групп) и суммарному
    энерговыделению семьи в чувствительных объёмах (min_energy_deposit; при min_energy_deposit > 0
    упругие рассеяния с нулевым энерговыделением не засчитываются в маску сработавших детекторов).
    """

    def __init__(
        self,
        initial_capacity: int = DEFAULT_INITIAL_SLOT_CAPACITY,
        *,
        min_detectors: int = 1,
        min_energy_deposit: float = 0.0,
    ) -> None:
        if initial_capacity <= 0 or initial_capacity > MAX_SLOT_CAPACITY:
            raise ValueError(
                f"Начальная ёмкость GenealogyTracker должна лежать в диапазоне (0, {MAX_SLOT_CAPACITY}], "
                f"получено {initial_capacity}."
            )
        if min_detectors < 1 or min_detectors > 64:
            raise ValueError(
                f"Параметр min_detectors должен лежать в диапазоне [1, 64], получено {min_detectors}."
            )
        if min_energy_deposit < 0.0:
            raise ValueError(
                f"Параметр min_energy_deposit должен быть неотрицательным (>= 0), получено {min_energy_deposit}."
            )

        self._slot_capacity: int = _next_power_of_two(initial_capacity)
        self._min_detectors: np.int32 = np.int32(min_detectors)
        self._min_energy_deposit: np.float64 = np.float64(min_energy_deposit)
        self._buffers: GenealogyBuffers = self._allocate_buffers(self._slot_capacity)
        self._emit_indices_buf: NDArray[np.int64] = np.empty(4096, dtype=np.int64)
        self._retain_indices_buf: NDArray[np.int64] = np.empty(4096, dtype=np.int64)

    @staticmethod
    def _allocate_buffers(slot_capacity: int) -> GenealogyBuffers:
        """Выделяет согласованный набор SoA-массивов с коэффициентом заполнения хеш-таблицы <= 0.5."""
        hash_capacity = slot_capacity * 2
        hash_keys = np.full(hash_capacity, EMPTY_KEY, dtype=np.int64)
        hash_slots = np.empty(hash_capacity, dtype=np.int32)

        free_slots = np.arange(slot_capacity - 1, -1, -1, dtype=np.int32)
        counters = np.zeros(4, dtype=np.int64)
        counters[CNT_FREE_TOP] = np.int64(slot_capacity)

        return GenealogyBuffers(
            hash_keys=hash_keys,
            hash_slots=hash_slots,
            slot_pid=np.empty(slot_capacity, dtype=np.int64),
            parent_slot=np.empty(slot_capacity, dtype=np.int32),
            next_member=np.empty(slot_capacity, dtype=np.int32),
            state=np.zeros(slot_capacity, dtype=np.uint8),
            flags=np.zeros(slot_capacity, dtype=np.uint8),
            has_scored=np.zeros(slot_capacity, dtype=np.uint8),
            alive_count=np.zeros(slot_capacity, dtype=np.int32),
            hit_mask=np.zeros(slot_capacity, dtype=np.uint64),
            scored_energy=np.zeros(slot_capacity, dtype=np.float64),
            free_slots=free_slots,
            deferred_roots=np.empty(slot_capacity, dtype=np.int32),
            ready_roots=np.empty(slot_capacity, dtype=np.int32),
            scratch_candidates=np.empty(slot_capacity, dtype=np.int32),
            scratch_pending=np.empty(slot_capacity, dtype=np.int32),
            counters=counters,
        )

    @property
    def slot_capacity(self) -> int:
        """Текущая ёмкость пула слотов частиц."""
        return self._slot_capacity

    @property
    def tracked_particles_count(self) -> int:
        """Количество частиц, удерживаемых в реестре в текущий момент."""
        return int(self._buffers.counters[CNT_ACTIVE_SLOTS])

    @property
    def deferred_families_count(self) -> int:
        """Количество полностью вымерших семей, отложенных в ожидании вторичных потомков."""
        return int(count_active_deferred_kernel(self._buffers))

    @property
    def has_deferred_families(self) -> bool:
        """Истина, если имеются ранее отложенные корни, требующие повторной проверки при DEAD_PARTICLES."""
        return int(self._buffers.counters[CNT_DEFERRED]) > 0

    def has_particle(self, particle_id: int) -> bool:
        """Проверяет наличие частицы с указанным particle_ID в активном реестре."""
        return bool(has_particle_kernel(np.int64(particle_id), self._buffers))

    def _ensure_capacity(self, incoming_count: int) -> None:
        """Гарантирует наличие достаточного числа свободных слотов перед пакетной регистрацией."""
        required_slots = self.tracked_particles_count + int(incoming_count)
        if required_slots <= self._slot_capacity:
            return

        old_cap = self._slot_capacity
        new_cap = _next_power_of_two(required_slots)
        old_buf = self._buffers
        new_buf = self._allocate_buffers(new_cap)

        new_buf.slot_pid[:old_cap] = old_buf.slot_pid
        new_buf.parent_slot[:old_cap] = old_buf.parent_slot
        new_buf.next_member[:old_cap] = old_buf.next_member
        new_buf.state[:old_cap] = old_buf.state
        new_buf.flags[:old_cap] = old_buf.flags
        new_buf.has_scored[:old_cap] = old_buf.has_scored
        new_buf.alive_count[:old_cap] = old_buf.alive_count
        new_buf.hit_mask[:old_cap] = old_buf.hit_mask
        new_buf.scored_energy[:old_cap] = old_buf.scored_energy

        old_deferred = int(old_buf.counters[CNT_DEFERRED])
        if old_deferred > 0:
            new_buf.deferred_roots[:old_deferred] = old_buf.deferred_roots[:old_deferred]

        old_ready = int(old_buf.counters[CNT_READY])
        if old_ready > 0:
            new_buf.ready_roots[:old_ready] = old_buf.ready_roots[:old_ready]

        added_slots = new_cap - old_cap
        old_free_top = int(old_buf.counters[CNT_FREE_TOP])
        new_buf.free_slots[:added_slots] = np.arange(new_cap - 1, old_cap - 1, -1, dtype=np.int32)
        if old_free_top > 0:
            new_buf.free_slots[added_slots : added_slots + old_free_top] = old_buf.free_slots[:old_free_top]

        new_buf.counters[CNT_FREE_TOP] = np.int64(added_slots + old_free_top)
        new_buf.counters[CNT_ACTIVE_SLOTS] = old_buf.counters[CNT_ACTIVE_SLOTS]
        new_buf.counters[CNT_DEFERRED] = old_buf.counters[CNT_DEFERRED]
        new_buf.counters[CNT_READY] = old_buf.counters[CNT_READY]

        rehash_table_kernel(old_buf.hash_keys, old_buf.hash_slots, new_buf.hash_keys, new_buf.hash_slots)
        self._slot_capacity = new_cap
        self._buffers = new_buf

    def _ensure_scratch_row_buffers(self, num_rows: int) -> None:
        """Расширяет переиспользуемые буферы индексов строк чанка при необходимости."""
        if num_rows > self._emit_indices_buf.shape[0]:
            new_len = _next_power_of_two(num_rows)
            self._emit_indices_buf = np.empty(new_len, dtype=np.int64)
            self._retain_indices_buf = np.empty(new_len, dtype=np.int64)

    def _check_no_unreleased_ready_families(self) -> None:
        """Предусловие LBYL: запрещает мутацию графа семей при наличии неосвобождённых ready_roots."""
        if int(self._buffers.counters[CNT_READY]) > 0:
            raise RuntimeError(
                "Недопустима регистрация новых частиц или взаимодействий до вызова "
                "release_ready_families() для завершившихся семей."
            )

    def register_initial(
        self,
        particle_ids: NDArray[np.int64],
        parent_ids: Optional[NDArray[np.int64]] = None,
    ) -> None:
        """Регистрирует начальные состояния частиц и связывает потомков с родителями."""
        self._check_no_unreleased_ready_families()
        pids_i64 = np.asarray(particle_ids, dtype=np.int64)
        if pids_i64.ndim != 1:
            raise ValueError(
                f"Массив particle_ids должен быть одномерным, получено ndim={pids_i64.ndim}."
            )
        n_rows = pids_i64.shape[0]
        if parent_ids is None:
            parents_i64 = _EMPTY_INT64
        else:
            parents_i64 = np.asarray(parent_ids, dtype=np.int64)
            if parents_i64.ndim != 1 or parents_i64.shape[0] != n_rows:
                raise ValueError(
                    f"Форма parent_ids ({parents_i64.shape}) не совпадает с particle_ids ({pids_i64.shape})."
                )
        if n_rows == 0:
            return
        self._ensure_capacity(n_rows)
        register_initial_kernel(pids_i64, parents_i64, self._buffers)

    def register_interactions(
        self,
        particle_ids: NDArray[np.int64],
        volume_ids: np.ndarray,
        is_target_lut: NDArray[np.bool_],
        volume_to_group_lut: NDArray[np.int32],
        energy_deposits: Optional[np.ndarray] = None,
    ) -> None:
        """Регистрирует взаимодействия чанка и маркирует попадания семей в целевые детекторы."""
        self._check_no_unreleased_ready_families()
        pids_i64 = np.asarray(particle_ids, dtype=np.int64)
        if pids_i64.ndim != 1:
            raise ValueError(
                f"Массив particle_ids должен быть одномерным, получено ndim={pids_i64.ndim}."
            )
        n_rows = pids_i64.shape[0]
        vids_i64 = np.asarray(volume_ids, dtype=np.int64)
        if vids_i64.ndim != 1 or vids_i64.shape[0] != n_rows:
            raise ValueError(
                f"Форма volume_ids ({vids_i64.shape}) не совпадает с particle_ids ({pids_i64.shape})."
            )
        require_positive_edep = bool(self._min_energy_deposit > 0.0)
        if energy_deposits is None:
            if require_positive_edep and n_rows > 0:
                raise ValueError(
                    "При заданном пороге min_energy_deposit > 0 массив energy_deposits обязателен."
                )
            edep_f64 = _EMPTY_FLOAT64
        else:
            edep_f64 = np.asarray(energy_deposits, dtype=np.float64)
            if edep_f64.ndim != 1 or edep_f64.shape[0] != n_rows:
                raise ValueError(
                    f"Форма energy_deposits ({edep_f64.shape}) не совпадает с particle_ids ({pids_i64.shape})."
                )
        if n_rows == 0:
            return
        self._ensure_capacity(n_rows)
        register_interactions_kernel(
            pids_i64,
            vids_i64,
            edep_f64,
            is_target_lut.view(np.uint8),
            volume_to_group_lut,
            require_positive_edep,
            self._buffers,
        )

    def mark_dead_and_pending(
        self,
        dead_ids: np.ndarray,
        pending_parent_ids: Optional[np.ndarray] = None,
    ) -> int:
        """
        Обновляет состояние семей по массиву погибших частиц и ожидающих родителей.
        Возвращает суммарное количество семей в ready_roots, готовых к выгрузке и освобождению.
        """
        dead_i64 = _EMPTY_INT64 if len(dead_ids) == 0 else np.asarray(dead_ids, dtype=np.int64).ravel()
        pend_i64 = (
            _EMPTY_INT64
            if pending_parent_ids is None or len(pending_parent_ids) == 0
            else np.asarray(pending_parent_ids, dtype=np.int64).ravel()
        )
        ready_count = mark_dead_and_pending_kernel(dead_i64, pend_i64, self._buffers)
        return int(ready_count)

    def classify_chunk_rows(
        self,
        particle_ids: NDArray[np.int64],
        *,
        force_finalize: bool = False,
    ) -> Tuple[NDArray[np.int64], NDArray[np.int64]]:
        """
        Возвращает кортеж представлений (emit_indices, retain_indices) для строк чанка.
        Возвращаемые срезы указывают на внутренние буферы и действительны до следующего вызова.
        """
        pids_i64 = np.asarray(particle_ids, dtype=np.int64)
        if pids_i64.ndim != 1:
            raise ValueError(
                f"Массив particle_ids должен быть одномерным, получено ndim={pids_i64.ndim}."
            )
        n_rows = pids_i64.shape[0]
        if n_rows == 0:
            return _EMPTY_INT64, _EMPTY_INT64
        self._ensure_scratch_row_buffers(n_rows)
        emit_count, retain_count = classify_chunk_rows_kernel(
            pids_i64,
            self._min_detectors,
            self._min_energy_deposit,
            force_finalize,
            self._buffers,
            self._emit_indices_buf,
            self._retain_indices_buf,
        )
        return self._emit_indices_buf[:emit_count], self._retain_indices_buf[:retain_count]

    def release_ready_families(self) -> None:
        """Освобождает слоты и записи хеш-таблицы для всех выгруженных семей из ready_roots."""
        release_ready_families_kernel(self._buffers)

    def reset(self) -> None:
        """Полностью очищает реестр генеалогии без повторного выделения памяти."""
        buf = self._buffers
        buf.hash_keys.fill(EMPTY_KEY)
        buf.flags.fill(0)
        buf.free_slots[:] = np.arange(self._slot_capacity - 1, -1, -1, dtype=np.int32)
        buf.counters[CNT_FREE_TOP] = np.int64(self._slot_capacity)
        buf.counters[CNT_ACTIVE_SLOTS] = np.int64(0)
        buf.counters[CNT_DEFERRED] = np.int64(0)
        buf.counters[CNT_READY] = np.int64(0)


__all__ = [
    "DEFAULT_INITIAL_SLOT_CAPACITY",
    "GenealogyTracker",
]
