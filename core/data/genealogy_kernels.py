"""
Numba JIT-ядра причинной сборки семейных историй частиц (Disjoint-Set / Union-Find).

Модуль реализует безаллокационный реестр генеалогии на базе плоской хеш-таблицы
открытой адресации без tombstones (алгоритм удаления со сдвигом кластера Кнута R),
направленного леса непересекающихся множеств со сжатием путей и интрузивных
циклических списков участников семей для освобождения слотов за O(1) на частицу.
"""

from __future__ import annotations

from typing import NamedTuple, Tuple

from numba import njit
import numpy as np
from numpy.typing import NDArray

EMPTY_KEY: np.int64 = np.int64(-1)

STATE_UNSEEN: np.uint8 = np.uint8(0)
STATE_ALIVE: np.uint8 = np.uint8(1)
STATE_DEAD: np.uint8 = np.uint8(2)

FLAG_PENDING: np.uint8 = np.uint8(1)
FLAG_DEFERRED: np.uint8 = np.uint8(2)
FLAG_READY: np.uint8 = np.uint8(4)
FLAG_CANDIDATE: np.uint8 = np.uint8(8)

MASK_CLEAR_PENDING: np.uint8 = np.uint8(0xFF ^ 1)
MASK_CLEAR_DEFERRED: np.uint8 = np.uint8(0xFF ^ 2)
MASK_CLEAR_CANDIDATE: np.uint8 = np.uint8(0xFF ^ 8)

CNT_FREE_TOP: int = 0
CNT_ACTIVE_SLOTS: int = 1
CNT_DEFERRED: int = 2
CNT_READY: int = 3


class GenealogyBuffers(NamedTuple):
    """
    Плоский SoA-пакет предвыделенных буферов реестра причинных семей частиц для передачи в @njit.
    """

    hash_keys: NDArray[np.int64]
    hash_slots: NDArray[np.int32]
    slot_pid: NDArray[np.int64]
    parent_slot: NDArray[np.int32]
    next_member: NDArray[np.int32]
    state: NDArray[np.uint8]
    flags: NDArray[np.uint8]
    has_scored: NDArray[np.uint8]
    alive_count: NDArray[np.int32]
    hit_mask: NDArray[np.uint64]
    scored_energy: NDArray[np.float64]
    free_slots: NDArray[np.int32]
    deferred_roots: NDArray[np.int32]
    ready_roots: NDArray[np.int32]
    scratch_candidates: NDArray[np.int32]
    scratch_pending: NDArray[np.int32]
    counters: NDArray[np.int64]


@njit(nogil=True, cache=True, inline="always")
def _hash_pid(pid: np.int64, hash_mask: np.int64) -> np.int64:
    """Вычисляет индекс корзины открытой хеш-таблицы через 64-битный миксер SplitMix64."""
    mixed = np.uint64(pid)
    mixed = (mixed ^ (mixed >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    mixed = (mixed ^ (mixed >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    mixed = mixed ^ (mixed >> np.uint64(31))
    return np.int64(mixed) & hash_mask


@njit(nogil=True, cache=True, inline="always")
def _hash_lookup(
    hash_keys: NDArray[np.int64],
    hash_slots: NDArray[np.int32],
    pid: np.int64,
) -> np.int32:
    """Возвращает индекс слота частицы по её particle_ID или -1, если частица не зарегистрирована."""
    if pid < np.int64(0):
        return np.int32(-1)
    hash_mask = np.int64(hash_keys.shape[0] - 1)
    probe_idx = _hash_pid(pid, hash_mask)
    while True:
        existing_key = hash_keys[probe_idx]
        if existing_key == pid:
            return np.int32(hash_slots[probe_idx])
        if existing_key == EMPTY_KEY:
            return np.int32(-1)
        probe_idx = (probe_idx + np.int64(1)) & hash_mask


@njit(nogil=True, cache=True, inline="always")
def _hash_delete_backward_shift(
    hash_keys: NDArray[np.int64],
    hash_slots: NDArray[np.int32],
    pid: np.int64,
) -> None:
    """
    Удаляет ключ pid из открытой хеш-таблицы методом обратного сдвига кластера (алгоритм Кнута R)
    без образования маркеров удаления (tombstones).
    """
    if pid < np.int64(0):
        return
    hash_mask = np.int64(hash_keys.shape[0] - 1)
    hole_idx = _hash_pid(pid, hash_mask)
    while True:
        existing_key = hash_keys[hole_idx]
        if existing_key == pid:
            break
        if existing_key == EMPTY_KEY:
            return
        hole_idx = (hole_idx + np.int64(1)) & hash_mask

    scan_idx = (hole_idx + np.int64(1)) & hash_mask
    while True:
        scan_key = hash_keys[scan_idx]
        if scan_key == EMPTY_KEY:
            hash_keys[hole_idx] = EMPTY_KEY
            return
        home_idx = _hash_pid(scan_key, hash_mask)
        if ((scan_idx - home_idx) & hash_mask) >= ((scan_idx - hole_idx) & hash_mask):
            hash_keys[hole_idx] = scan_key
            hash_slots[hole_idx] = hash_slots[scan_idx]
            hole_idx = scan_idx
        scan_idx = (scan_idx + np.int64(1)) & hash_mask


@njit(nogil=True, cache=True, inline="always")
def _get_or_alloc_slot(pid: np.int64, buffers: GenealogyBuffers) -> np.int32:
    """
    Находит существующий слот частицы pid или выделяет новый живой слот за один проход по таблице.
    Предусловие: вызывающий код гарантировал наличие свободных слотов и load factor <= 0.5.
    """
    hash_keys = buffers.hash_keys
    hash_slots = buffers.hash_slots
    hash_mask = np.int64(hash_keys.shape[0] - 1)
    probe_idx = _hash_pid(pid, hash_mask)

    while True:
        existing_key = hash_keys[probe_idx]
        if existing_key == pid:
            return np.int32(hash_slots[probe_idx])
        if existing_key == EMPTY_KEY:
            break
        probe_idx = (probe_idx + np.int64(1)) & hash_mask

    free_top = buffers.counters[CNT_FREE_TOP] - np.int64(1)
    buffers.counters[CNT_FREE_TOP] = free_top
    buffers.counters[CNT_ACTIVE_SLOTS] += np.int64(1)
    new_slot = np.int32(buffers.free_slots[free_top])

    hash_keys[probe_idx] = pid
    hash_slots[probe_idx] = new_slot

    buffers.slot_pid[new_slot] = pid
    buffers.parent_slot[new_slot] = new_slot
    buffers.next_member[new_slot] = new_slot
    buffers.state[new_slot] = STATE_ALIVE
    buffers.flags[new_slot] = np.uint8(0)
    buffers.has_scored[new_slot] = np.uint8(0)
    buffers.alive_count[new_slot] = np.int32(1)
    buffers.hit_mask[new_slot] = np.uint64(0)
    buffers.scored_energy[new_slot] = 0.0
    return new_slot


@njit(nogil=True, cache=True, inline="always")
def _find_root_slot(parent_slot: NDArray[np.int32], slot_idx: np.int32) -> np.int32:
    """Находит корневой слот семьи со сжатием путей половинным шагом (path halving)."""
    curr_slot = slot_idx
    while parent_slot[curr_slot] != curr_slot:
        parent_slot[curr_slot] = parent_slot[parent_slot[curr_slot]]
        curr_slot = parent_slot[curr_slot]
    return curr_slot


@njit(nogil=True, cache=True, inline="always")
def _union_to_parent(
    parent_node_slot: np.int32,
    child_node_slot: np.int32,
    buffers: GenealogyBuffers,
) -> np.int32:
    """
    Объединяет дерево потомка с деревом родителя (корнем становится корень предка),
    агрегирует счётчики активности/детекторов и склеивает циклические списки участников за O(1).
    """
    root_parent = _find_root_slot(buffers.parent_slot, parent_node_slot)
    root_child = _find_root_slot(buffers.parent_slot, child_node_slot)
    if root_parent == root_child:
        return root_parent

    buffers.parent_slot[root_child] = root_parent
    buffers.alive_count[root_parent] += buffers.alive_count[root_child]
    buffers.has_scored[root_parent] |= buffers.has_scored[root_child]
    buffers.hit_mask[root_parent] |= buffers.hit_mask[root_child]
    buffers.scored_energy[root_parent] += buffers.scored_energy[root_child]

    next_after_parent = buffers.next_member[root_parent]
    buffers.next_member[root_parent] = buffers.next_member[root_child]
    buffers.next_member[root_child] = next_after_parent
    return root_parent


@njit(nogil=True, cache=True, inline="always")
def _popcount64(mask_val: np.uint64) -> np.int32:
    """Подсчитывает число установленных битов в 64-битной маске сработавших детекторов."""
    bits = mask_val - ((mask_val >> np.uint64(1)) & np.uint64(0x5555555555555555))
    bits = (bits & np.uint64(0x3333333333333333)) + (
        (bits >> np.uint64(2)) & np.uint64(0x3333333333333333)
    )
    bits = (bits + (bits >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int32((bits * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(nogil=True, cache=True)
def rehash_table_kernel(
    old_keys: NDArray[np.int64],
    old_slots: NDArray[np.int32],
    new_keys: NDArray[np.int64],
    new_slots: NDArray[np.int32],
) -> None:
    """Переносит все занятые записи из старой хеш-таблицы в расширенную таблицу степени двойки."""
    new_mask = np.int64(new_keys.shape[0] - 1)
    for old_idx in range(old_keys.shape[0]):
        pid = old_keys[old_idx]
        if pid == EMPTY_KEY:
            continue
        probe_idx = _hash_pid(pid, new_mask)
        while new_keys[probe_idx] != EMPTY_KEY:
            probe_idx = (probe_idx + np.int64(1)) & new_mask
        new_keys[probe_idx] = pid
        new_slots[probe_idx] = old_slots[old_idx]


@njit(nogil=True, cache=True)
def register_initial_kernel(
    pids: NDArray[np.int64],
    parent_ids: NDArray[np.int64],
    buffers: GenealogyBuffers,
) -> None:
    """
    Регистрирует чанк начальных состояний частиц и связывает потомков с родителями
    за два линейных прохода независимо от взаимного порядка строк внутри чанка.
    """
    n_rows = pids.shape[0]
    has_parents = parent_ids.shape[0] == n_rows

    for row_idx in range(n_rows):
        pid = pids[row_idx]
        if pid >= np.int64(0):
            _get_or_alloc_slot(pid, buffers)

    if not has_parents:
        return

    hash_keys = buffers.hash_keys
    hash_slots = buffers.hash_slots
    for row_idx in range(n_rows):
        parent_pid = parent_ids[row_idx]
        if parent_pid < np.int64(0):
            continue
        child_pid = pids[row_idx]
        if child_pid < np.int64(0) or child_pid == parent_pid:
            continue
        parent_node_slot = _hash_lookup(hash_keys, hash_slots, parent_pid)
        if parent_node_slot < np.int32(0):
            continue
        child_node_slot = _hash_lookup(hash_keys, hash_slots, child_pid)
        if child_node_slot < np.int32(0):
            continue
        _union_to_parent(parent_node_slot, child_node_slot, buffers)


@njit(nogil=True, cache=True)
def register_interactions_kernel(
    pids: NDArray[np.int64],
    volume_ids: NDArray[np.int64],
    energy_deposits: NDArray[np.float64],
    is_target_lut: NDArray[np.uint8],
    volume_to_group_lut: NDArray[np.int32],
    require_positive_edep: bool,
    buffers: GenealogyBuffers,
) -> None:
    """
    Регистрирует участников чанка взаимодействий и обновляет признаки срабатывания
    чувствительных объёмов (has_scored, hit_mask, scored_energy) на корнях семей.
    При require_positive_edep=True нулевые упругие рассеяния не выставляют бит срабатывания детектора.
    """
    n_rows = pids.shape[0]
    lut_len = np.int64(is_target_lut.shape[0])
    group_lut_len = np.int64(volume_to_group_lut.shape[0])
    has_edep = energy_deposits.shape[0] == n_rows

    parent_slot = buffers.parent_slot
    for row_idx in range(n_rows):
        pid = pids[row_idx]
        if pid < np.int64(0):
            continue
        node_slot = _get_or_alloc_slot(pid, buffers)
        vol_id = volume_ids[row_idx]
        if np.int64(0) <= vol_id < lut_len and is_target_lut[vol_id] != np.uint8(0):
            edep_val = energy_deposits[row_idx] if has_edep else 0.0
            if require_positive_edep and edep_val <= 0.0:
                continue
            root_slot = _find_root_slot(parent_slot, node_slot)
            buffers.has_scored[root_slot] = np.uint8(1)
            if vol_id < group_lut_len:
                group_idx = volume_to_group_lut[vol_id]
                if np.int32(0) <= group_idx < np.int32(64):
                    buffers.hit_mask[root_slot] |= np.uint64(1) << np.uint64(group_idx)
            if edep_val > 0.0:
                buffers.scored_energy[root_slot] += edep_val


@njit(nogil=True, cache=True)
def mark_dead_and_pending_kernel(
    dead_ids: NDArray[np.int64],
    pending_parent_ids: NDArray[np.int64],
    buffers: GenealogyBuffers,
) -> np.int64:
    """
    Обрабатывает завершившие трекинг частицы (dead_ids) с учётом ожидающих вторичных
    потомков (pending_parent_ids) и ранее отложенных семей (deferred_roots).
    Возвращает количество полностью завершившихся семей, помещённых в ready_roots.
    """
    hash_keys = buffers.hash_keys
    hash_slots = buffers.hash_slots
    parent_slot = buffers.parent_slot
    state = buffers.state
    flags = buffers.flags
    alive_count = buffers.alive_count
    deferred_roots = buffers.deferred_roots
    ready_roots = buffers.ready_roots
    scratch_candidates = buffers.scratch_candidates
    scratch_pending = buffers.scratch_pending

    cand_count = np.int64(0)

    # 1. Идемпотентный перевод умерших частиц в STATE_DEAD и сбор опустевших корней
    for dead_idx in range(dead_ids.shape[0]):
        pid = dead_ids[dead_idx]
        node_slot = _hash_lookup(hash_keys, hash_slots, pid)
        if node_slot < np.int32(0):
            continue
        if state[node_slot] == STATE_ALIVE:
            state[node_slot] = STATE_DEAD
            root_slot = _find_root_slot(parent_slot, node_slot)
            remaining_alive = alive_count[root_slot] - np.int32(1)
            alive_count[root_slot] = remaining_alive
            if remaining_alive <= np.int32(0) and (flags[root_slot] & FLAG_CANDIDATE) == np.uint8(0):
                flags[root_slot] |= FLAG_CANDIDATE
                scratch_candidates[cand_count] = root_slot
                cand_count += np.int64(1)

    # 2. Перепроверка семей, отложенных на предыдущем такте DEAD_PARTICLES
    prev_deferred_count = buffers.counters[CNT_DEFERRED]
    for def_idx in range(prev_deferred_count):
        old_root = deferred_roots[def_idx]
        flags[old_root] &= MASK_CLEAR_DEFERRED
        actual_root = _find_root_slot(parent_slot, old_root)
        if alive_count[actual_root] <= np.int32(0) and (flags[actual_root] & FLAG_CANDIDATE) == np.uint8(0):
            flags[actual_root] |= FLAG_CANDIDATE
            scratch_candidates[cand_count] = actual_root
            cand_count += np.int64(1)

    if cand_count == np.int64(0):
        buffers.counters[CNT_DEFERRED] = np.int64(0)
        return np.int64(buffers.counters[CNT_READY])

    # 3. Линейная маркировка корней, имеющих ожидающих вторичных потомков
    pend_count = np.int64(0)
    for pend_idx in range(pending_parent_ids.shape[0]):
        parent_pid = pending_parent_ids[pend_idx]
        parent_node_slot = _hash_lookup(hash_keys, hash_slots, parent_pid)
        if parent_node_slot < np.int32(0):
            continue
        pending_root = _find_root_slot(parent_slot, parent_node_slot)
        if (flags[pending_root] & FLAG_PENDING) == np.uint8(0):
            flags[pending_root] |= FLAG_PENDING
            scratch_pending[pend_count] = pending_root
            pend_count += np.int64(1)

    # 4. Классификация кандидатов на готовые к выгрузке (ready_roots) и отложенные (deferred_roots)
    new_deferred_count = np.int64(0)
    ready_count = np.int64(buffers.counters[CNT_READY])
    for idx in range(cand_count):
        cand_slot = scratch_candidates[idx]
        flags[cand_slot] &= MASK_CLEAR_CANDIDATE
        root_slot = _find_root_slot(parent_slot, cand_slot)
        if alive_count[root_slot] > np.int32(0):
            continue
        if (flags[root_slot] & FLAG_PENDING) != np.uint8(0):
            if (flags[root_slot] & FLAG_DEFERRED) == np.uint8(0):
                flags[root_slot] |= FLAG_DEFERRED
                deferred_roots[new_deferred_count] = root_slot
                new_deferred_count += np.int64(1)
        else:
            if (flags[root_slot] & FLAG_READY) == np.uint8(0):
                flags[root_slot] |= FLAG_READY
                ready_roots[ready_count] = root_slot
                ready_count += np.int64(1)

    # 5. Точечный сброс временных маркеров FLAG_PENDING
    for idx in range(pend_count):
        flags[scratch_pending[idx]] &= MASK_CLEAR_PENDING

    buffers.counters[CNT_DEFERRED] = new_deferred_count
    buffers.counters[CNT_READY] = ready_count
    return ready_count


@njit(nogil=True, cache=True)
def classify_chunk_rows_kernel(
    pids: NDArray[np.int64],
    min_detectors: np.int32,
    min_energy: np.float64,
    force_finalize: bool,
    buffers: GenealogyBuffers,
    emit_indices_out: NDArray[np.int64],
    retain_indices_out: NDArray[np.int64],
) -> Tuple[np.int64, np.int64]:
    """
    Классифицирует строки удерживаемого SoA-чанка за один линейный проход:
    записывает индексы строк завершённых зачётных семей в emit_indices_out,
    а индексы ещё активных или отложенных семей — в retain_indices_out.
    Возвращает кортеж (emit_count, retain_count).
    """
    hash_keys = buffers.hash_keys
    hash_slots = buffers.hash_slots
    parent_slot = buffers.parent_slot
    flags = buffers.flags
    has_scored = buffers.has_scored
    hit_mask = buffers.hit_mask
    scored_energy = buffers.scored_energy

    emit_count = np.int64(0)
    retain_count = np.int64(0)
    check_coincidence = min_detectors > np.int32(1)
    check_energy = min_energy > 0.0

    for row_idx in range(pids.shape[0]):
        pid = pids[row_idx]
        node_slot = _hash_lookup(hash_keys, hash_slots, pid)
        if node_slot < np.int32(0):
            continue
        root_slot = _find_root_slot(parent_slot, node_slot)
        is_ready = force_finalize or ((flags[root_slot] & FLAG_READY) != np.uint8(0))
        if not is_ready:
            retain_indices_out[retain_count] = np.int64(row_idx)
            retain_count += np.int64(1)
            continue

        family_scored = has_scored[root_slot] != np.uint8(0)
        if family_scored and check_coincidence:
            family_scored = _popcount64(hit_mask[root_slot]) >= min_detectors
        if family_scored and check_energy:
            family_scored = scored_energy[root_slot] >= min_energy

        if family_scored:
            emit_indices_out[emit_count] = np.int64(row_idx)
            emit_count += np.int64(1)

    return emit_count, retain_count


@njit(nogil=True, cache=True)
def release_ready_families_kernel(buffers: GenealogyBuffers) -> None:
    """
    Освобождает все завершившиеся семьи из ready_roots: обходит интрузивное кольцо
    next_member каждого корня, удаляет ключи из хеш-таблицы и возвращает слоты в пул.
    """
    ready_count = buffers.counters[CNT_READY]
    if ready_count <= np.int64(0):
        return

    hash_keys = buffers.hash_keys
    hash_slots = buffers.hash_slots
    slot_pid = buffers.slot_pid
    next_member = buffers.next_member
    flags = buffers.flags
    free_slots = buffers.free_slots
    ready_roots = buffers.ready_roots

    free_top = buffers.counters[CNT_FREE_TOP]
    active_slots = buffers.counters[CNT_ACTIVE_SLOTS]

    for root_idx in range(ready_count):
        root_slot = ready_roots[root_idx]
        flags[root_slot] = np.uint8(0)
        member_slot = root_slot
        while True:
            next_slot = next_member[member_slot]
            pid = slot_pid[member_slot]
            _hash_delete_backward_shift(hash_keys, hash_slots, pid)
            flags[member_slot] = np.uint8(0)
            free_slots[free_top] = member_slot
            free_top += np.int64(1)
            active_slots -= np.int64(1)
            if next_slot == root_slot:
                break
            member_slot = next_slot

    buffers.counters[CNT_FREE_TOP] = free_top
    buffers.counters[CNT_ACTIVE_SLOTS] = active_slots
    buffers.counters[CNT_READY] = np.int64(0)


@njit(nogil=True, cache=True)
def count_active_deferred_kernel(buffers: GenealogyBuffers) -> np.int64:
    """
    Возвращает точное число отложенных семей, у которых в текущий момент нет живых участников.
    """
    deferred_count = buffers.counters[CNT_DEFERRED]
    if deferred_count <= np.int64(0):
        return np.int64(0)

    parent_slot = buffers.parent_slot
    alive_count = buffers.alive_count
    flags = buffers.flags
    deferred_roots = buffers.deferred_roots
    scratch_candidates = buffers.scratch_candidates

    unique_count = np.int64(0)
    for idx in range(deferred_count):
        root_slot = _find_root_slot(parent_slot, deferred_roots[idx])
        if alive_count[root_slot] <= np.int32(0) and (flags[root_slot] & FLAG_CANDIDATE) == np.uint8(0):
            flags[root_slot] |= FLAG_CANDIDATE
            scratch_candidates[unique_count] = root_slot
            unique_count += np.int64(1)

    for idx in range(unique_count):
        flags[scratch_candidates[idx]] &= MASK_CLEAR_CANDIDATE

    return unique_count


@njit(nogil=True, cache=True)
def has_particle_kernel(pid: np.int64, buffers: GenealogyBuffers) -> bool:
    """Проверяет, отслеживается ли частица с идентификатором pid в реестре в данный момент."""
    return bool(_hash_lookup(buffers.hash_keys, buffers.hash_slots, pid) >= np.int32(0))


@njit(nogil=True, cache=True)
def collect_pending_parent_ids_kernel(
    act_parent_ids: NDArray[np.int64],
    act_count: np.int64,
    is_active: NDArray[np.bool_],
    is_uncollided: NDArray[np.bool_],
    bank_parent_ids: NDArray[np.int64],
    out_buffer: NDArray[np.int64],
) -> np.int64:
    """
    Однопроходный сбор идентификаторов родителей вторичных частиц, ожидающих выгрузки
    в SecondaryActivationBuffer или находящихся в ParticleBank до первого шага транспорта.
    Возвращает количество записанных элементов в out_buffer (без избыточной сортировки np.unique).
    """
    write_pos = np.int64(0)
    safe_act_count = min(act_count, np.int64(act_parent_ids.shape[0]))
    for act_idx in range(safe_act_count):
        parent_pid = act_parent_ids[act_idx]
        if parent_pid >= np.int64(0):
            out_buffer[write_pos] = parent_pid
            write_pos += np.int64(1)

    bank_size = is_active.shape[0]
    for slot_idx in range(bank_size):
        if is_active[slot_idx] and is_uncollided[slot_idx]:
            parent_pid = bank_parent_ids[slot_idx]
            if parent_pid >= np.int64(0):
                out_buffer[write_pos] = parent_pid
                write_pos += np.int64(1)

    return write_pos
