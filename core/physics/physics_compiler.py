"""
Модуль компиляции физических таблиц (MaterialBank, карты мажорант ВудКока и CSR-состава элементов)
из графа сцены в плоские буферы PhysicsBuffer для исполнения в Numba.
"""

import ctypes
import logging
import math
from typing import AbstractSet, Any, List, Optional, Sequence

import numpy as np
from numpy.typing import NDArray

from core.geometry.flattened_scene import FlattenedScene
from core.materials.atomic_properties import atomic_number, element_symbol
from core.materials.attenuation_database import AttenuationDataBase
from core.materials.material_bank import MaterialBank, MaterialPointerDType
from core.materials.materials import Material
from core.other.typing_definitions import CFuncAddress, Charge, Float, Index
from core.physics.g4compton import electron_mass_c2
from core.physics.physics_buffer import (
    AtomicRelaxationBank,
    ElementCSR,
    MAX_RELAXATION_Z,
    PhysicsBuffer,
    WoodcockMajorantBank,
)
from core.physics.physics_kernels import _compute_log_1d_array, _compute_log_2d_array
from core.physics.processes import Process
from core.scene.nodes import CompositeNode
from core.source.alias_tables import build_alias_tables
from core.source.sources import Source
import settings.database_setting as settings

DEFAULT_LOOKUP_NUM_BINS: int = 512
MAX_LOOKUP_ADVANCE_LIMIT: int = 16
_logger = logging.getLogger(__name__)


class PhysicsCompiler:
    """
    Компилятор физических данных сцены (MaterialBank, мажорантных материалов, указателей cfunc ВудКока
    и таблиц элементов ElementCSR) для высокопроизводительного трекинга в Numba.
    """

    def _validate_sources_energy_range(
        self,
        root_node: CompositeNode,
        processes_list: List[Process],
    ) -> None:
        """
        Проверяет предусловие: энергетические диапазоны всех активных процессов согласованы,
        а все линии спектров источников сцены лежат внутри [E_min, E_max] таблиц сечений.
        """
        if len(processes_list) == 0:
            return

        first_proc = processes_list[0]
        first_range = np.asarray(first_proc.energy_range, dtype=Float)
        if first_range.shape != (2,) or first_range[0] <= 0.0 or first_range[0] >= first_range[1]:
            raise ValueError(
                f"Некорректный энергетический диапазон процесса '{first_proc.name}': {first_range}."
            )

        for process in processes_list[1:]:
            proc_range = np.asarray(process.energy_range, dtype=Float)
            if proc_range.shape != (2,) or not np.array_equal(proc_range, first_range):
                raise ValueError(
                    f"Энергетический диапазон процесса '{process.name}' ({proc_range}) "
                    f"не совпадает с диапазоном процесса '{first_proc.name}' ({first_range})."
                )

        min_energy = float(first_range[0])
        max_energy = float(first_range[1])

        active_sources: List[Source] = []
        stack: List[Any] = [root_node]
        while stack:
            curr = stack.pop()
            if isinstance(curr, Source):
                active_sources.append(curr)
            if isinstance(curr, CompositeNode):
                stack.extend(reversed(curr.childs))
        pair_threshold = 2.0 * float(electron_mass_c2)
        max_source_energy = 0.0
        for source_node in active_sources:
            for channel in source_node.channels:
                spec_min, spec_max = channel.spectrum.energy_bounds
                if float(spec_min) < min_energy or float(spec_max) > max_energy:
                    raise ValueError(
                        f"Спектр источника '{source_node.name}' содержит энергии [{spec_min}, {spec_max}] "
                        f"вне допустимого диапазона таблиц сечений [{min_energy}, {max_energy}]."
                    )
                if float(spec_max) > max_source_energy:
                    max_source_energy = float(spec_max)

        if max_source_energy > pair_threshold:
            _logger.warning(
                "Максимальная энергия источника (%.4f МэВ) превышает порог рождения электрон-позитронных пар "
                "(2 * m_e * c^2 = %.4f МэВ). Транспорт заряженных частиц не реализован, процесс рождения пар игнорируется.",
                max_source_energy,
                pair_threshold,
            )

    @staticmethod
    def _build_grid_lookup_bins(
        grid: NDArray[Float],
        log_grid: NDArray[Float],
        bin_left_energies: NDArray[Float],
        lookup_log_e_min: Float,
        lookup_inv_dlog_e: Float,
        lookup_num_bins: int,
    ) -> tuple[NDArray[Index], int]:
        """
        Строит массив стартовых индексов бинов двухуровневого логарифмического индекса
        для одной монотонной энергетической сетки и возвращает максимальное число шагов линейного досмотра.
        """
        length = len(grid)
        max_valid_idx = max(length - 2, 0)
        raw_starts = np.searchsorted(grid, bin_left_energies, side='right') - 1
        bin_start = np.clip(raw_starts, 0, max_valid_idx).astype(Index)
        bin_start[0] = Index(0)

        for bin_idx in range(1, lookup_num_bins):
            pos = int(bin_start[bin_idx])
            while pos > 0:
                e_prev = float(np.nextafter(grid[pos], -np.inf))
                if e_prev <= 0.0:
                    break
                scaled_prev = (math.log(e_prev) - float(lookup_log_e_min)) * float(lookup_inv_dlog_e)
                bin_prev = 0 if scaled_prev <= 0.0 else min(int(scaled_prev), lookup_num_bins - 1)
                if bin_prev >= bin_idx:
                    pos -= 1
                else:
                    break
            bin_start[bin_idx] = Index(pos)

        local_max_advance = 0
        if length >= 2:
            scaled_nodes = (log_grid[: length - 1] - lookup_log_e_min) * lookup_inv_dlog_e
            node_bins = np.clip(
                np.floor(np.maximum(scaled_nodes, 0.0)).astype(Index),
                0,
                lookup_num_bins - 1,
            )
            for bin_idx in range(lookup_num_bins):
                start_pos = int(bin_start[bin_idx])
                end_pos = int(np.searchsorted(node_bins, bin_idx, side='right')) - 1
                if bin_idx == lookup_num_bins - 1:
                    end_pos = max(end_pos, length - 2)
                advance = max(0, end_pos - start_pos)
                if advance > local_max_advance:
                    local_max_advance = advance

        return bin_start, local_max_advance

    def _build_material_bank(
        self,
        materials_list: List[Material],
        processes_list: List[Process],
        lookup_num_bins: int = DEFAULT_LOOKUP_NUM_BINS,
        max_allowed_advance: int = MAX_LOOKUP_ADVANCE_LIMIT,
    ) -> MaterialBank:
        """
        Строит плоский банк материалов, таблиц линейных коэффициентов ослабления (LAC),
        предвычисленных логарифмов и двухуровневого логарифмического индекса поиска интервала.
        """
        if lookup_num_bins <= 0:
            raise ValueError(
                f"Число корзин логарифмического индекса lookup_num_bins должно быть > 0, получено {lookup_num_bins}."
            )
        if max_allowed_advance < 0:
            raise ValueError(
                f"Максимально допустимый порог шагов досмотра max_allowed_advance должен быть >= 0, "
                f"получено {max_allowed_advance}."
            )

        unique_materials = list({mat.ID: mat for mat in materials_list}.values())

        max_db_id = max((mat.ID for mat in settings.material_database.values()), default=0)
        max_scene_id = max((mat.ID for mat in unique_materials), default=0)
        capacity = max(max_db_id, max_scene_id) + 1

        mat_pointers = np.zeros(capacity, dtype=MaterialPointerDType)

        all_energies = []
        all_lacs = []
        current_idx = 0
        active_material_ids: List[int] = []

        for col_idx, process in enumerate(processes_list):
            process.process_col_idx = Index(col_idx)

        for material in unique_materials:
            mat_id = material.ID

            if len(processes_list) == 0:
                mat_pointers[mat_id]['start_idx'] = current_idx
                mat_pointers[mat_id]['length'] = 0
                mat_pointers[mat_id]['lookup_offset'] = 0
                continue

            first_proc = processes_list[0]
            has_in_first = material in first_proc.attenuation_function
            if has_in_first:
                energy_grid, _ = first_proc.attenuation_function[material]
            else:
                energy_grid = np.array([1e-3, 20.0], dtype=Float)

            length = len(energy_grid)
            mat_pointers[mat_id]['start_idx'] = current_idx
            mat_pointers[mat_id]['length'] = length
            mat_pointers[mat_id]['lookup_offset'] = len(active_material_ids) * lookup_num_bins
            current_idx += length
            if length > 0:
                active_material_ids.append(int(mat_id))

            all_energies.append(energy_grid)

            lac_matrix = np.zeros((length, len(processes_list)), dtype=Float)
            for p_idx, process in enumerate(processes_list):
                if material in process.attenuation_function:
                    if not has_in_first:
                        raise ValueError(
                            f"Материал '{material.name}' отсутствует в процессе '{first_proc.name}', "
                            f"но присутствует в процессе '{process.name}'."
                        )
                    proc_energy_grid, proc_lacs = process.attenuation_function[material]
                    if proc_energy_grid.shape != energy_grid.shape or not np.array_equal(
                        proc_energy_grid, energy_grid
                    ):
                        raise ValueError(
                            f"Энергетическая сетка процесса '{process.name}' для материала '{material.name}' "
                            f"не совпадает с сеткой процесса '{first_proc.name}'."
                        )
                    lac_matrix[:, p_idx] = proc_lacs
                elif has_in_first:
                    raise ValueError(
                        f"Материал '{material.name}' присутствует в процессе '{first_proc.name}', "
                        f"но отсутствует в процессе '{process.name}'."
                    )

            all_lacs.append(lac_matrix)

        if len(all_energies) > 0:
            physics_energy_grid = np.concatenate(all_energies).astype(Float, copy=False)
            physics_lac_table = np.concatenate(all_lacs).astype(Float, copy=False)
            if np.any(physics_energy_grid <= 0.0):
                raise ValueError("Энергетическая сетка MaterialBank должна содержать строго положительные энергии.")
            physics_log_energy_grid = _compute_log_1d_array(physics_energy_grid)
            physics_log_lac_table = _compute_log_2d_array(physics_lac_table)

            min_energy = float(np.min(physics_energy_grid))
            max_energy = float(np.max(physics_energy_grid))
            lookup_log_e_min = Float(math.log(min_energy))
            if max_energy > min_energy:
                log_e_max = Float(math.log(max_energy))
                lookup_inv_dlog_e = Float(float(lookup_num_bins) / float(log_e_max - lookup_log_e_min))
            else:
                lookup_inv_dlog_e = Float(1.0)
        else:
            physics_energy_grid = np.array([], dtype=Float)
            physics_lac_table = np.empty((0, len(processes_list)), dtype=Float)
            physics_log_energy_grid = np.array([], dtype=Float)
            physics_log_lac_table = np.empty((0, len(processes_list)), dtype=Float)
            lookup_log_e_min = Float(math.log(1e-3))
            lookup_inv_dlog_e = Float(float(lookup_num_bins) / (math.log(20.0) - math.log(1e-3)))

        num_active_materials = len(active_material_ids)
        lookup_bin_start = np.zeros(num_active_materials * lookup_num_bins, dtype=Index)
        lookup_max_advance = 0

        if num_active_materials > 0:
            bin_indices = np.arange(lookup_num_bins, dtype=Float)
            bin_left_energies = np.exp(
                float(lookup_log_e_min) + bin_indices / float(lookup_inv_dlog_e)
            ).astype(Float)

            for mat_id in active_material_ids:
                start_idx = int(mat_pointers[mat_id]['start_idx'])
                length = int(mat_pointers[mat_id]['length'])
                lookup_offset = int(mat_pointers[mat_id]['lookup_offset'])
                mat_grid = physics_energy_grid[start_idx : start_idx + length]
                mat_log_grid = physics_log_energy_grid[start_idx : start_idx + length]
                mat_bin_start, local_max_advance = self._build_grid_lookup_bins(
                    mat_grid,
                    mat_log_grid,
                    bin_left_energies,
                    lookup_log_e_min,
                    lookup_inv_dlog_e,
                    lookup_num_bins,
                )
                lookup_bin_start[lookup_offset : lookup_offset + lookup_num_bins] = mat_bin_start
                if local_max_advance > lookup_max_advance:
                    lookup_max_advance = local_max_advance

        if lookup_max_advance > max_allowed_advance:
            raise ValueError(
                f"Превышен допустимый порог шагов линейного досмотра в двухуровневом логарифмическом индексе "
                f"MaterialBank: lookup_max_advance={lookup_max_advance} > max_allowed_advance={max_allowed_advance} "
                f"(lookup_num_bins={lookup_num_bins})."
            )

        material_bank = MaterialBank(
            mat_pointers=mat_pointers,
            physics_energy_grid=physics_energy_grid,
            physics_lac_table=physics_lac_table,
            physics_log_energy_grid=physics_log_energy_grid,
            physics_log_lac_table=physics_log_lac_table,
            lookup_bin_start=lookup_bin_start,
            lookup_log_e_min=lookup_log_e_min,
            lookup_inv_dlog_e=lookup_inv_dlog_e,
            lookup_num_bins=int(lookup_num_bins),
            lookup_max_advance=int(lookup_max_advance),
        )
        material_bank._validate()
        return material_bank

    @staticmethod
    def _evaluate_material_lacs_on_union_grid(
        union_grid: NDArray[Float],
        union_log_grid: NDArray[Float],
        is_left: NDArray[np.bool_],
        m_grid: NDArray[Float],
        m_log_grid: NDArray[Float],
        m_lacs: NDArray[Float],
        m_log_lacs: NDArray[Float],
    ) -> NDArray[Float]:
        """
        Вычисляет LAC материала по всем активным процессам в узлах объединенной сетки union_grid
        с учетом левых/правых пределов на дублях краев поглощения и правил интерполяции MaterialBank.
        """
        n_union = union_grid.shape[0]
        num_procs = m_lacs.shape[1]
        m_len = m_grid.shape[0]
        out = np.zeros((n_union, num_procs), dtype=Float)
        if n_union == 0 or num_procs == 0 or m_len == 0:
            return out
        if m_len == 1:
            return np.repeat(m_lacs, n_union, axis=0).astype(Float, copy=False)

        idx_right = np.clip(np.searchsorted(m_grid, union_grid, side='right') - 1, 0, m_len - 1)
        idx_left_cand = np.clip(np.searchsorted(m_grid, union_grid, side='left'), 0, m_len - 1)
        use_left = is_left & (m_grid[idx_left_cand] == union_grid)
        row0 = np.where(use_left, idx_left_cand, idx_right)
        row1 = np.minimum(row0 + 1, m_len - 1)

        e_low = m_grid[row0]
        e_high = m_grid[row1]
        interp_mask = (
            (union_grid >= m_grid[0])
            & (union_grid < m_grid[-1])
            & (union_grid > e_low)
            & (e_high > e_low)
        )
        safe_de = np.where(interp_mask, e_high - e_low, 1.0)
        lin_frac = np.where(interp_mask, (union_grid - e_low) / safe_de, 0.0)

        log_interval_mask = interp_mask & (e_low > 0.0)
        safe_dlog = np.where(log_interval_mask, m_log_grid[row1] - m_log_grid[row0], 1.0)
        log_frac = np.where(
            log_interval_mask,
            (union_log_grid - np.where(log_interval_mask, m_log_grid[row0], 0.0)) / safe_dlog,
            lin_frac,
        )

        for p_idx in range(num_procs):
            val_low = m_lacs[row0, p_idx]
            val_high = m_lacs[row1, p_idx]
            log_cond = log_interval_mask & (val_low > 0.0) & (val_high > 0.0)
            safe_log_low = np.where(log_cond, m_log_lacs[row0, p_idx], 0.0)
            safe_log_high = np.where(log_cond, m_log_lacs[row1, p_idx], 0.0)
            log_val = np.exp(safe_log_low + log_frac * (safe_log_high - safe_log_low))
            lin_val = val_low + lin_frac * (val_high - val_low)
            out[:, p_idx] = np.where(log_cond, log_val, np.where(interp_mask, lin_val, val_low))

        return out

    def _build_woodcock_majorant_bank(
        self,
        flat_list: Sequence[tuple[Any, Any, Any]],
        material_bank: MaterialBank,
    ) -> WoodcockMajorantBank:
        """
        Строит банк точных мажорантных сечений ВудКока для всех объемов с гетерогенными
        материалами (material_cfunc is not None), дедуплицируя уникальные наборы материалов
        и сохраняя разрывы краев поглощения на объединенной энергетической сетке.
        """
        num_volumes = len(flat_list)
        if material_bank.physics_energy_grid.shape[0] == 0:
            return WoodcockMajorantBank.empty(num_volumes)

        volume_set_map = np.full(num_volumes, -1, dtype=Index)
        set_key_to_id: dict[tuple[int, ...], int] = {}
        unique_sets: List[tuple[int, ...]] = []

        for vol_idx, (vol, _, _) in enumerate(flat_list):
            if vol.material_cfunc is not None:
                mat_key = tuple(sorted({int(mat.ID) for mat in vol.material_list}))
                set_id = set_key_to_id.get(mat_key)
                if set_id is None:
                    set_id = len(unique_sets)
                    set_key_to_id[mat_key] = set_id
                    unique_sets.append(mat_key)
                volume_set_map[vol_idx] = Index(set_id)

        num_sets = len(unique_sets)
        if num_sets == 0:
            return WoodcockMajorantBank.empty(num_volumes)

        mat_pointers = material_bank.mat_pointers
        grid_all = material_bank.physics_energy_grid
        log_grid_all = material_bank.physics_log_energy_grid
        lacs_all = material_bank.physics_lac_table
        log_lacs_all = material_bank.physics_log_lac_table

        lookup_num_bins = material_bank.lookup_num_bins
        lookup_log_e_min = material_bank.lookup_log_e_min
        lookup_inv_dlog_e = material_bank.lookup_inv_dlog_e

        set_pointers = np.zeros(num_sets, dtype=MaterialPointerDType)
        all_energies: List[NDArray[Float]] = []
        all_log_energies: List[NDArray[Float]] = []
        all_maj_lacs: List[NDArray[Float]] = []
        active_set_ids: List[int] = []
        current_idx = 0

        for set_id, mat_ids in enumerate(unique_sets):
            max_count: dict[float, int] = {}
            for m_id in mat_ids:
                s_idx = int(mat_pointers[m_id]['start_idx'])
                m_len = int(mat_pointers[m_id]['length'])
                if m_len == 0:
                    continue
                m_grid = grid_all[s_idx : s_idx + m_len]
                uniq_vals, uniq_counts = np.unique(m_grid, return_counts=True)
                for e_val, cnt in zip(uniq_vals.tolist(), uniq_counts.tolist()):
                    prev_cnt = max_count.get(e_val, 0)
                    if cnt > prev_cnt:
                        max_count[e_val] = cnt

            if not max_count:
                continue

            union_list: List[float] = []
            for e_val in sorted(max_count.keys()):
                union_list.extend([e_val] * max_count[e_val])
            union_grid = np.asarray(union_list, dtype=Float)
            union_log_grid = _compute_log_1d_array(union_grid)
            n_union = union_grid.shape[0]

            maj_lac = np.zeros(n_union, dtype=Float)
            zero_cross = np.zeros(max(n_union - 1, 0), dtype=np.bool_)
            is_left = np.zeros(n_union, dtype=np.bool_)
            if n_union > 1:
                is_left[:-1] = union_grid[:-1] == union_grid[1:]

            for m_id in mat_ids:
                s_idx = int(mat_pointers[m_id]['start_idx'])
                m_len = int(mat_pointers[m_id]['length'])
                if m_len == 0:
                    continue
                m_grid = grid_all[s_idx : s_idx + m_len]
                m_log_grid = log_grid_all[s_idx : s_idx + m_len]
                m_lacs = lacs_all[s_idx : s_idx + m_len, :]
                m_log_lacs = log_lacs_all[s_idx : s_idx + m_len, :]

                eval_lacs = self._evaluate_material_lacs_on_union_grid(
                    union_grid, union_log_grid, is_left, m_grid, m_log_grid, m_lacs, m_log_lacs
                )
                mat_total = np.sum(eval_lacs, axis=1)
                np.maximum(maj_lac, mat_total, out=maj_lac)
                if n_union > 1 and eval_lacs.shape[1] > 0:
                    pos_mask = eval_lacs > 0.0
                    zero_cross |= np.any(pos_mask[:-1, :] != pos_mask[1:, :], axis=1)

            if n_union > 1:
                positive_intervals = union_grid[:-1] < union_grid[1:]
                active_zero_cross = np.flatnonzero(zero_cross & positive_intervals)
                if active_zero_cross.size > 0:
                    changed = True
                    while changed:
                        changed = False
                        for r_idx in active_zero_cross:
                            if (
                                maj_lac[r_idx] > 0.0
                                and maj_lac[r_idx + 1] > 0.0
                                and maj_lac[r_idx] != maj_lac[r_idx + 1]
                            ):
                                peak = max(float(maj_lac[r_idx]), float(maj_lac[r_idx + 1]))
                                maj_lac[r_idx] = Float(peak)
                                maj_lac[r_idx + 1] = Float(peak)
                                changed = True

            maj_lac = np.where(maj_lac > 0.0, maj_lac * Float(1.0 + 1e-12), Float(0.0)).astype(
                Float, copy=False
            )

            set_pointers[set_id]['start_idx'] = current_idx
            set_pointers[set_id]['length'] = n_union
            set_pointers[set_id]['lookup_offset'] = len(active_set_ids) * lookup_num_bins
            current_idx += n_union
            active_set_ids.append(set_id)

            all_energies.append(union_grid)
            all_log_energies.append(union_log_grid)
            all_maj_lacs.append(maj_lac)

        if not active_set_ids:
            return WoodcockMajorantBank.empty(num_volumes)

        energy_grid = np.concatenate(all_energies).astype(Float, copy=False)
        log_energy_grid = np.concatenate(all_log_energies).astype(Float, copy=False)
        majorant_lac = np.concatenate(all_maj_lacs).astype(Float, copy=False)
        log_majorant_lac = _compute_log_1d_array(majorant_lac)

        lookup_bin_start = np.zeros(len(active_set_ids) * lookup_num_bins, dtype=Index)
        bin_indices = np.arange(lookup_num_bins, dtype=Float)
        bin_left_energies = np.exp(
            float(lookup_log_e_min) + bin_indices / float(lookup_inv_dlog_e)
        ).astype(Float)

        for set_id in active_set_ids:
            s_idx = int(set_pointers[set_id]['start_idx'])
            s_len = int(set_pointers[set_id]['length'])
            s_offset = int(set_pointers[set_id]['lookup_offset'])
            set_bin_start, _ = self._build_grid_lookup_bins(
                energy_grid[s_idx : s_idx + s_len],
                log_energy_grid[s_idx : s_idx + s_len],
                bin_left_energies,
                lookup_log_e_min,
                lookup_inv_dlog_e,
                lookup_num_bins,
            )
            lookup_bin_start[s_offset : s_offset + lookup_num_bins] = set_bin_start

        return WoodcockMajorantBank(
            volume_set_map=volume_set_map,
            set_pointers=set_pointers,
            energy_grid=energy_grid,
            log_energy_grid=log_energy_grid,
            majorant_lac=majorant_lac,
            log_majorant_lac=log_majorant_lac,
            lookup_bin_start=lookup_bin_start,
        )

    def _build_element_csr(
        self,
        materials_list: List[Material],
        processes_list: List[Process],
        material_bank: MaterialBank,
        capacity: Optional[int] = None,
    ) -> ElementCSR:
        """
        Строит CSR-представление элементного состава материалов и предрассчитывает
        нормированные парциальные доли элементов w_{p,i}(E_k) = mu_{p,i}(E_k) / mu_p(E_k)
        на строках финальной энергетической сетки материала в MaterialBank.
        """
        base_capacity = len(material_bank.mat_pointers) if capacity is None else capacity
        max_mat_id = max((mat.ID for mat in materials_list), default=-1)
        effective_capacity = max(base_capacity, max_mat_id + 1)
        counts = np.zeros(effective_capacity, dtype=Index)
        for material in materials_list:
            counts[material.ID] = len(material.composition_dict)

        element_offsets = np.zeros(effective_capacity + 1, dtype=Index)
        element_offsets[1:] = np.cumsum(counts)

        total_elements = int(element_offsets[-1])
        element_Z = np.zeros(total_elements, dtype=Charge)

        total_rows = int(material_bank.physics_lac_table.shape[0])
        num_processes = len(processes_list)
        max_elements = int(np.max(counts)) if counts.size > 0 else 0
        element_partial_fractions = np.zeros(
            (total_rows, num_processes, max_elements),
            dtype=Float,
        )

        for material in materials_list:
            mat_id = material.ID
            elem_start = int(element_offsets[mat_id])
            comp_items = list(material.composition_dict.items())
            num_mat_elements = len(comp_items)

            for elem_offset, (element_symbol_str, _) in enumerate(comp_items):
                element_Z[elem_start + elem_offset] = atomic_number[element_symbol_str]

            if num_mat_elements == 0 or num_processes == 0:
                continue

            row_start = int(material_bank.mat_pointers[mat_id]['start_idx'])
            row_length = int(material_bank.mat_pointers[mat_id]['length'])
            if row_length == 0:
                continue

            mat_energy_grid = material_bank.physics_energy_grid[row_start : row_start + row_length]
            total_weight = float(sum(weight for _, weight in comp_items))
            if any(float(weight) < 0.0 for _, weight in comp_items) or total_weight <= 0.0:
                raise ValueError(
                    f"Некорректные массовые доли элементов в материале '{material.name}': "
                    f"веса должны быть неотрицательными с положительной суммой (total_weight={total_weight})."
                )
            mass_fractions = np.array(
                [float(weight) / total_weight for _, weight in comp_items],
                dtype=Float,
            )

            for process_col_idx, process in enumerate(processes_list):
                if material in process.attenuation_function:
                    weights_vec = np.array([float(weight) for _, weight in comp_items], dtype=Float)
                    mac_matrix = process.attenuation_database.get_element_mac_matrix(
                        material,
                        process.name,
                        mat_energy_grid,
                    )
                    partial_lacs = Float(material.density) * weights_vec[np.newaxis, :] * mac_matrix

                    total_lac = material_bank.physics_lac_table[
                        row_start : row_start + row_length, process_col_idx
                    ]
                    positive_mask = total_lac > 0.0
                    zero_mask = ~positive_mask

                    norm_fractions = np.zeros((row_length, num_mat_elements), dtype=Float)
                    if np.any(positive_mask):
                        norm_fractions[positive_mask, :] = (
                            partial_lacs[positive_mask, :] / total_lac[positive_mask, np.newaxis]
                        )

                    if np.any(zero_mask):
                        norm_fractions[zero_mask, :] = mass_fractions[np.newaxis, :]

                    element_partial_fractions[
                        row_start : row_start + row_length,
                        process_col_idx,
                        :num_mat_elements,
                    ] = norm_fractions
                else:
                    element_partial_fractions[
                        row_start : row_start + row_length,
                        process_col_idx,
                        :num_mat_elements,
                    ] = mass_fractions[np.newaxis, :]

        return ElementCSR(
            element_offsets=element_offsets,
            element_Z=element_Z,
            element_partial_fractions=element_partial_fractions,
        )

    def _build_atomic_relaxation_bank(
        self,
        processes_list: List[Process],
        attenuation_database: Optional[AttenuationDataBase] = None,
        unique_atomic_numbers: Optional[AbstractSet[int] | Sequence[int]] = None,
    ) -> AtomicRelaxationBank:
        """
        Компилирует банк атомной релаксации AtomicRelaxationBank (Z = 0..100) с энергетическими
        сетками EPDL2017 для выборки ионизированной подоболочки, предвычисленными глобальными
        индексами дочерних вакансий и таблицами Воза для радиационных и Оже-переходов.
        При передаче unique_atomic_numbers заполняет таблицы только для присутствующих в сцене
        элементов, сохраняя прямую O(1) индексацию по Z.
        """
        if attenuation_database is not None:
            target_db = attenuation_database
        elif len(processes_list) > 0:
            target_db = processes_list[0].attenuation_database
            for process in processes_list[1:]:
                if process.attenuation_database is not target_db:
                    if set(process.attenuation_database.elements_relaxation.keys()) != set(
                        target_db.elements_relaxation.keys()
                    ):
                        raise ValueError(
                            f"База данных атомной релаксации процесса '{process.name}' "
                            f"не согласована с процессом '{processes_list[0].name}'."
                        )
        else:
            target_db = settings.attenuation_database

        relaxation_map = target_db.elements_relaxation
        elements_mac_map = target_db.elements_MAC
        num_z_slots = MAX_RELAXATION_Z + 1
        allowed_z = (
            {int(z_val) for z_val in unique_atomic_numbers}
            if unique_atomic_numbers is not None
            else None
        )

        shell_offsets = np.zeros(num_z_slots + 1, dtype=Index)
        elem_grid_offsets = np.zeros(num_z_slots + 1, dtype=Index)
        elem_prob_offsets = np.zeros(num_z_slots + 1, dtype=Index)

        elem_energy_blocks: List[np.ndarray] = []
        elem_log_energy_blocks: List[np.ndarray] = []
        subshell_fraction_blocks: List[np.ndarray] = []

        binding_blocks: List[np.ndarray] = []
        omega_blocks: List[np.ndarray] = []
        decay_blocks: List[np.ndarray] = []

        line_offsets_list: List[int] = [0]
        line_energy_blocks: List[np.ndarray] = []
        line_prob_blocks: List[np.ndarray] = []
        line_alias_blocks: List[np.ndarray] = []
        line_vacancy_blocks: List[np.ndarray] = []

        auger_offsets_list: List[int] = [0]
        auger_energy_blocks: List[np.ndarray] = []
        auger_prob_blocks: List[np.ndarray] = []
        auger_alias_blocks: List[np.ndarray] = []
        auger_vac1_blocks: List[np.ndarray] = []
        auger_vac2_blocks: List[np.ndarray] = []

        current_shells = 0
        current_grid_len = 0
        current_prob_len = 0
        current_lines = 0
        current_auger = 0

        for atomic_z in range(num_z_slots):
            if allowed_z is not None and atomic_z not in allowed_z:
                shell_offsets[atomic_z + 1] = Index(current_shells)
                elem_grid_offsets[atomic_z + 1] = Index(current_grid_len)
                elem_prob_offsets[atomic_z + 1] = Index(current_prob_len)
                continue
            symbol = element_symbol.get(atomic_z)
            if symbol is not None and symbol in relaxation_map:
                rel_data = relaxation_map[symbol]
                num_el_shells = int(rel_data.binding_energy.size)
                elem_base_shell = current_shells
                current_shells += num_el_shells

                if num_el_shells > 0:
                    el_energy = np.asarray(elements_mac_map[symbol]['Energy'], dtype=Float)
                    if rel_data.subshell_fraction.shape != (el_energy.size, num_el_shells):
                        raise ValueError(
                            f"Несогласованные размеры энергетической сетки и долей подоболочек "
                            f"для элемента '{symbol}': {rel_data.subshell_fraction.shape} vs "
                            f"({el_energy.size}, {num_el_shells})."
                        )
                    elem_energy_blocks.append(el_energy)
                    elem_log_energy_blocks.append(_compute_log_1d_array(el_energy))
                    subshell_fraction_blocks.append(
                        np.ascontiguousarray(rel_data.subshell_fraction, dtype=Float).ravel(order='C')
                    )
                    current_grid_len += int(el_energy.size)
                    current_prob_len += int(rel_data.subshell_fraction.size)

                    binding_blocks.append(rel_data.binding_energy)
                    omega_blocks.append(rel_data.fluorescence_yield)
                    decay_blocks.append(rel_data.decay_constant)

                    designator_to_global_shell = {
                        int(rel_data.subshell_designator[idx]): elem_base_shell + idx
                        for idx in range(num_el_shells)
                    }

                    for s_idx in range(num_el_shells):
                        r_start = int(rel_data.rad_offsets[s_idx])
                        r_end = int(rel_data.rad_offsets[s_idx + 1])
                        r_count = r_end - r_start
                        if r_count > 0:
                            r_prob, r_alias = build_alias_tables(
                                rel_data.rad_probability[r_start:r_end]
                            )
                            line_energy_blocks.append(rel_data.rad_energy[r_start:r_end])
                            line_prob_blocks.append(r_prob)
                            line_alias_blocks.append(r_alias)
                            line_vacancy_blocks.append(
                                np.array(
                                    [
                                        designator_to_global_shell.get(int(des), -1)
                                        for des in rel_data.rad_vacancy_designator[r_start:r_end]
                                    ],
                                    dtype=Index,
                                )
                            )
                            current_lines += r_count
                        line_offsets_list.append(current_lines)

                        a_start = int(rel_data.auger_offsets[s_idx])
                        a_end = int(rel_data.auger_offsets[s_idx + 1])
                        a_count = a_end - a_start
                        if a_count > 0:
                            a_prob, a_alias = build_alias_tables(
                                rel_data.auger_probability[a_start:a_end]
                            )
                            auger_energy_blocks.append(rel_data.auger_energy[a_start:a_end])
                            auger_prob_blocks.append(a_prob)
                            auger_alias_blocks.append(a_alias)
                            auger_vac1_blocks.append(
                                np.array(
                                    [
                                        designator_to_global_shell.get(int(des), -1)
                                        for des in rel_data.auger_vacancy_primary[a_start:a_end]
                                    ],
                                    dtype=Index,
                                )
                            )
                            auger_vac2_blocks.append(
                                np.array(
                                    [
                                        designator_to_global_shell.get(int(des), -1)
                                        for des in rel_data.auger_vacancy_secondary[a_start:a_end]
                                    ],
                                    dtype=Index,
                                )
                            )
                            current_auger += a_count
                        auger_offsets_list.append(current_auger)

            shell_offsets[atomic_z + 1] = Index(current_shells)
            elem_grid_offsets[atomic_z + 1] = Index(current_grid_len)
            elem_prob_offsets[atomic_z + 1] = Index(current_prob_len)

        elem_energy_grid = (
            np.concatenate(elem_energy_blocks).astype(Float, copy=False)
            if elem_energy_blocks
            else np.empty(0, dtype=Float)
        )
        elem_log_energy_grid = (
            np.concatenate(elem_log_energy_blocks).astype(Float, copy=False)
            if elem_log_energy_blocks
            else np.empty(0, dtype=Float)
        )
        subshell_fraction = (
            np.concatenate(subshell_fraction_blocks).astype(Float, copy=False)
            if subshell_fraction_blocks
            else np.empty(0, dtype=Float)
        )
        binding_energy = (
            np.concatenate(binding_blocks).astype(Float, copy=False)
            if binding_blocks
            else np.empty(0, dtype=Float)
        )
        fluorescence_yield = (
            np.concatenate(omega_blocks).astype(Float, copy=False)
            if omega_blocks
            else np.empty(0, dtype=Float)
        )
        decay_constant = (
            np.concatenate(decay_blocks).astype(Float, copy=False)
            if decay_blocks
            else np.empty(0, dtype=Float)
        )

        line_offsets = np.asarray(line_offsets_list, dtype=Index)
        line_energy = (
            np.concatenate(line_energy_blocks).astype(Float, copy=False)
            if line_energy_blocks
            else np.empty(0, dtype=Float)
        )
        line_prob = (
            np.concatenate(line_prob_blocks).astype(Float, copy=False)
            if line_prob_blocks
            else np.empty(0, dtype=Float)
        )
        line_alias = (
            np.concatenate(line_alias_blocks).astype(np.int32, copy=False)
            if line_alias_blocks
            else np.empty(0, dtype=np.int32)
        )
        line_vacancy_shell = (
            np.concatenate(line_vacancy_blocks).astype(Index, copy=False)
            if line_vacancy_blocks
            else np.empty(0, dtype=Index)
        )

        auger_offsets = np.asarray(auger_offsets_list, dtype=Index)
        auger_energy = (
            np.concatenate(auger_energy_blocks).astype(Float, copy=False)
            if auger_energy_blocks
            else np.empty(0, dtype=Float)
        )
        auger_prob = (
            np.concatenate(auger_prob_blocks).astype(Float, copy=False)
            if auger_prob_blocks
            else np.empty(0, dtype=Float)
        )
        auger_alias = (
            np.concatenate(auger_alias_blocks).astype(np.int32, copy=False)
            if auger_alias_blocks
            else np.empty(0, dtype=np.int32)
        )
        auger_vacancy_shell_1 = (
            np.concatenate(auger_vac1_blocks).astype(Index, copy=False)
            if auger_vac1_blocks
            else np.empty(0, dtype=Index)
        )
        auger_vacancy_shell_2 = (
            np.concatenate(auger_vac2_blocks).astype(Index, copy=False)
            if auger_vac2_blocks
            else np.empty(0, dtype=Index)
        )

        return AtomicRelaxationBank(
            shell_offsets=shell_offsets,
            elem_grid_offsets=elem_grid_offsets,
            elem_energy_grid=elem_energy_grid,
            elem_log_energy_grid=elem_log_energy_grid,
            elem_prob_offsets=elem_prob_offsets,
            subshell_fraction=subshell_fraction,
            binding_energy=binding_energy,
            fluorescence_yield=fluorescence_yield,
            decay_constant=decay_constant,
            line_offsets=line_offsets,
            line_energy=line_energy,
            line_prob=line_prob,
            line_alias=line_alias,
            line_vacancy_shell=line_vacancy_shell,
            auger_offsets=auger_offsets,
            auger_energy=auger_energy,
            auger_prob=auger_prob,
            auger_alias=auger_alias,
            auger_vacancy_shell_1=auger_vacancy_shell_1,
            auger_vacancy_shell_2=auger_vacancy_shell_2,
        )

    def compile_scene(
        self,
        root_node: CompositeNode,
        processes_list: List[Process],
        lookup_num_bins: int = DEFAULT_LOOKUP_NUM_BINS,
        max_allowed_advance: int = MAX_LOOKUP_ADVANCE_LIMIT,
        enable_atomic_relaxation: bool = False,
        photon_production_cut: Float = Float(np.inf),
    ) -> PhysicsBuffer:
        """
        Формирует полный буфер PhysicsBuffer по корневому узлу сцены и списку активных процессов.
        """
        photon_cut_val = float(photon_production_cut)
        if math.isnan(photon_cut_val) or photon_cut_val <= 0.0:
            raise ValueError(
                f"Порог генерации вторичных фотонов photon_production_cut={photon_cut_val} "
                f"должен быть строго положительным."
            )
        self._validate_sources_energy_range(root_node, processes_list)
        flat_list = FlattenedScene(root_node).flat_list

        unique_materials = list(
            {mat.ID: mat for vol, _, _ in flat_list for mat in vol.material_list}.values()
        )

        material_bank = self._build_material_bank(
            unique_materials,
            processes_list,
            lookup_num_bins=lookup_num_bins,
            max_allowed_advance=max_allowed_advance,
        )

        capacity_mat_pointers = len(material_bank.mat_pointers)
        element_csr = self._build_element_csr(
            unique_materials,
            processes_list,
            material_bank,
            capacity=capacity_mat_pointers,
        )
        unique_scene_z = {int(z_val) for z_val in element_csr.element_Z.tolist()}
        relaxation_bank = self._build_atomic_relaxation_bank(
            processes_list,
            unique_atomic_numbers=unique_scene_z,
        )
        woodcock_majorant_bank = self._build_woodcock_majorant_bank(
            flat_list,
            material_bank,
        )
        capacity = len(flat_list)

        majorant_material_map = np.full(capacity, -1, dtype=Index)
        woodcock_function_pointers = np.zeros(capacity, dtype=CFuncAddress)

        for i, (vol, _, _) in enumerate(flat_list):
            cfunc_obj: Any = vol.material_cfunc
            if cfunc_obj is not None:
                majorant_material_map[i] = Index(-1)
                ptr_val = ctypes.cast(cfunc_obj, ctypes.c_void_p).value
                woodcock_function_pointers[i] = ptr_val if ptr_val is not None else 0
            else:
                majorant_material_map[i] = Index(vol.material.ID)
                woodcock_function_pointers[i] = 0

        return PhysicsBuffer(
            material_bank=material_bank,
            majorant_material_map=majorant_material_map,
            woodcock_majorant_bank=woodcock_majorant_bank,
            woodcock_function_pointers=woodcock_function_pointers,
            element_csr=element_csr,
            relaxation_bank=relaxation_bank,
            enable_atomic_relaxation=bool(enable_atomic_relaxation),
            photon_production_cut=Float(photon_cut_val),
        )


__all__ = [
    "DEFAULT_LOOKUP_NUM_BINS",
    "MAX_LOOKUP_ADVANCE_LIMIT",
    "PhysicsCompiler",
]


