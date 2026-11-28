"""Эксперимент 8: Глубокие атомные каскады EADL (K -> L -> M -> N), переходы Костера–Кронига,
сквозной графовый паритет GenealogyTracker + HistoryAssemblerHandler и септальная флуоресценция коллиматора.

Выполняет четыре взаимосвязанных блока верификации вторичного излучения и сборки родословных:
1. Блок 8.1 (Типы A, B, C):
   - Внешняя сверка собственного выхода флуоресценции omega_L3 и эффективных выходов nu_L1, nu_L2
     с усилением Костера–Кронига для I (Z=53), W (Z=74), Pb (Z=82) против таблиц Krause (1979) и EADL;
   - Верификация мультифотонной множественности P(N_gamma = 0, 1, 2, >=3) из одной K-вакансии
     против точного полинома производящей функции вероятностей G_K(z) на ациклическом графе EADL;
   - Сканирование порога photon_production_cut in [0.5, 90] кэВ в Pb и NaI с проверкой аналитического
     матожидания <E_dep(E_cut)>, пособытийного баланса энергии (< 1e-14 МэВ) и причинной монотонности
     времен распада внутри каскада (t_act <= t_K <= t_L <= t_M).
2. Блок 8.2 (Типы C, D):
   - Четырехпоколенная гетерогенная сцена (Water -> Pb щелевая маска -> 2 детектора NaI -> Pyrex)
     с > 85% фоновых историй и жестким микро-дроблением чанков (batch_capacity=64, buffer_capacity=256);
   - Абсолютный паритет (0 расхождений) потокового HistoryAssemblerHandler против постфактум-оракула
     на полном дампе DirectStreamHandler (множества particle_ID, 0 сирот parent_ID, 0 потерянных
     бесстолкновительных вторичных листьев, маршрутизация World / Detector_1 / Detector_2, 0 ULP).
3. Блок 8.3 (Тип C):
   - Побитовая инвариантность HDF5 к дроблению чанков (buffer_capacity, buffer_size) и стохастическое
     согласие при смене batch_capacity (64 vs 4096) со сквозным аудитом баланса энергии;
   - Побитовый двухэтапный Stateful Resume [0, T/2] + [T/2, T] через DataManager.inspect_resume_state
     (включая проверку компактного аудита при большом смещении particle_id_start = 10_000_000);
   - Паритет взаимодействий при save_initial_states=False и верификация фильтра совпадений
     min_coincidence_detectors=2 с проверкой строгого отсева упругого рассеяния Рэлея (Delta E = 0).
4. Блок 8.4 (Типы B, C, D):
   - Септальная K/L-флуоресценция свинцового гексагонального коллиматора LEHR в кристалле NaI(Tl):
     пороговый закон ниже K-края свинца (80 кэВ < 88.005 кэВ -> строго 0 квантов Pb K),
     4-компонентная причинная декомпозиция спектра при 140.5 кэВ (включая 3-поколенный пик
     Pb K_alpha -> I K-escape ~46.4 кэВ), восстановление фотопика при сборке по root_id против
     почастичного спектра и кросс-навигационный паритет Direct vs Parametric.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile
from typing import Any

import h5py
import hepunits as units
from numba import njit
import numpy as np
from numpy.typing import NDArray

from core.data.data_handlers import DirectStreamHandler, HistoryAssemblerHandler
from core.data.data_manager import DataManager
from core.geometry.direct_collimators import DirectParallelCollimator
from core.geometry.flattened_scene import FlattenedScene
from core.geometry.geometries import Box
from core.geometry.parametric_collimators import ParametricParallelCollimator
from core.geometry.volumes import Volume
from core.materials.atomic_properties import atomic_number, element_symbol
from core.materials.attenuation_database import (
    AttenuationDataBase,
    _interpolate_element_on_material_grid,
)
from core.materials.materials import Material
from core.other.typing_definitions import (
    Charge,
    Energy,
    Float,
    ID,
    Index,
    ProcessID,
    ProcessType,
    Time,
)
from core.particles.kinematic_state import KinematicState
from core.particles.particles import ParticleBank
from core.physics.interaction_buffers import (
    ChunkType,
    RNGContext,
    SecondaryActivationBuffer,
)
from core.physics.physics_buffer import AtomicRelaxationBank, PhysicsBuffer
from core.physics.physics_compiler import PhysicsCompiler
from core.physics.processes_kernels import (
    _sample_Z_scalar,
    partition_photoelectric_energy_kernel,
)
from core.source.sources import Source
from core.transport.propagator import ParticlePropagator
from core.transport.simulation_managers import SimulationManager
import settings.database_setting as database_setting
import settings.processes_settings as processes_settings
from verification.common.history_classifier import PhotonComponent
from verification.common.presets import GE_COLLIMATOR_PRESETS
from verification.common.scattering_and_stats import compute_chi2_pvalue
from verification.common.scene_builders import (
    CollimatorImplementationKind,
    run_collimator_simulation,
)
from verification.common.transport_and_telemetry import (
    RecordingTelemetryHandler,
    audit_manager_telemetry_energy_balance,
    resolve_compact_family_roots,
)
from verification.physics.plotting import plot_exp08_secondary_cascades_and_genealogy


# Внешний стандарт Типа A для L-подоболочек и переходов Костера–Кронига:
# Krause M.O. (1979), "Atomic Radiative and Radiationless Yields for K and L Shells",
# J. Phys. Chem. Ref. Data 8(2), 307-327, Table 3 (DOI: 10.1063/1.555594).
# Эффективные выходы: nu_L2 = omega_2 + f_23 * omega_3;
# nu_L1 = omega_1 + f_12 * omega_2 + (f_13 + f_12 * f_23) * omega_3.
# Справочный допуск учитывает паспортную погрешность таблиц Krause (Table 1: 5–15% для L-оболочек)
# и документированную систематическую разницу между полуэмпирической подгонкой Krause (1979)
# и релятивистскими расчетами Дирака–Хартри–Слейтера в базе ENDF/B-VIII.0 EADL (Scofield / Perkins).
KRAUSE_1979_L_SHELL_STANDARDS: tuple[tuple[str, int, str, int, float, float, str], ...] = (
    ("I", 53, "omega_L3", 6, 0.079, 0.015, "Krause M.O. (1979) JPCRD 8(2), 307, Table 3 (DOI: 10.1063/1.555594)"),
    ("I", 53, "nu_L2", 5, 0.090, 0.018, "Krause M.O. (1979) JPCRD 8(2), 307, Table 3 (DOI: 10.1063/1.555594)"),
    ("I", 53, "nu_L1", 3, 0.082, 0.018, "Krause M.O. (1979) JPCRD 8(2), 307, Table 3 (DOI: 10.1063/1.555594)"),
    ("W", 74, "omega_L3", 6, 0.255, 0.030, "Krause M.O. (1979) JPCRD 8(2), 307, Table 3 (DOI: 10.1063/1.555594)"),
    ("W", 74, "nu_L2", 5, 0.304, 0.040, "Krause M.O. (1979) JPCRD 8(2), 307, Table 3 (DOI: 10.1063/1.555594)"),
    ("W", 74, "nu_L1", 3, 0.270, 0.035, "Krause M.O. (1979) JPCRD 8(2), 307, Table 3 (DOI: 10.1063/1.555594)"),
    ("Pb", 82, "omega_L3", 6, 0.315, 0.050, "Krause M.O. (1979) JPCRD 8(2), 307, Table 3 (DOI: 10.1063/1.555594)"),
    ("Pb", 82, "nu_L2", 5, 0.398, 0.060, "Krause M.O. (1979) JPCRD 8(2), 307, Table 3 (DOI: 10.1063/1.555594)"),
    ("Pb", 82, "nu_L1", 3, 0.352, 0.045, "Krause M.O. (1979) JPCRD 8(2), 307, Table 3 (DOI: 10.1063/1.555594)"),
)


@dataclass(frozen=True)
class LSubshellKrauseBenchmark:
    """Метрики сверки выходов L-подоболочек и усиления Костера–Кронига с EADL и Krause (1979)."""

    element_symbol: str
    atomic_z: int
    observable_name: str
    num_vacancies: int
    mc_value: float
    eadl_table_value: float
    mc_vs_eadl_z_score: float
    krause_1979_value: float
    eadl_vs_krause_systematic_diff: float
    reference_tolerance: float
    normalized_deviation: float
    citation: str
    passed: bool


@dataclass(frozen=True)
class CascadeMultiplicityMetrics:
    """Метрики сверки распределения числа вторичных фотонов P(N_gamma) из K-вакансии с G_K(z)."""

    element_symbol: str
    atomic_z: int
    num_vacancies: int
    photon_cut: float
    probs_mc: list[float]
    probs_generating_poly: list[float]
    mean_photons_mc: float
    mean_photons_theory: float
    reduced_chi2: float
    ndf: int
    max_bin_z_score: float
    passed: bool


@dataclass(frozen=True)
class ProductionCutScanPoint:
    """Точка сканирования порога photon_production_cut с проверкой <E_dep> и причинности времени."""

    material_name: str
    photon_cut: float
    num_events: int
    mean_local_deposit_mc: float
    mean_local_deposit_theory: float
    mean_deposit_z_score: float
    mean_emitted_photons: float
    k_band_fraction: float
    l_band_fraction: float
    m_band_fraction: float
    max_energy_imbalance: float
    causality_time_violations: int
    passed: bool


@dataclass(frozen=True)
class GenealogyOracleParityMetrics:
    """Метрики сквозной сверки GenealogyTracker + HistoryAssemblerHandler против графового оракула."""

    total_emitted_primaries: int
    background_family_fraction: float
    qualified_families_count: int
    saved_particles_count: int
    max_generation_depth: int
    oracle_counts_by_generation: list[int]
    assembler_counts_by_generation: list[int]
    escaped_uncollided_leaves_saved: int
    particle_id_set_mismatches: int
    orphan_parent_count: int
    missing_escaped_leaves_count: int
    routing_mismatches_count: int
    max_energy_ulp_diff: int
    max_time_ulp_diff: int
    tracker_residual_after_finalize: int
    direct_stream_energy_balance_rel_error: float
    passed: bool


@dataclass(frozen=True)
class PipelineInvarianceMetrics:
    """Метрики инвариантности HDF5-конвейера, Stateful Resume, save_initial_states=False и совпадений."""

    chunk_split_id_mismatches: int
    chunk_split_interaction_mismatches: int
    chunk_split_max_ulp_diff: int
    batch_64_vs_4096_family_z_score: float
    batch_64_energy_balance_passed: bool
    batch_4096_energy_balance_passed: bool
    resume_stage2_start_pid: int
    resume_id_mismatches: int
    resume_interaction_mismatches: int
    resume_max_ulp_diff: int
    high_offset_compact_audit_passed: bool
    no_init_states_interaction_mismatches: int
    no_init_states_retained_init_chunks: int
    coincidence_oracle_mismatches: int
    coincidence_families_saved: int
    rayleigh_zero_edep_false_positives: int
    passed: bool


@dataclass(frozen=True)
class SeptalFluorescenceCrosstalkMetrics:
    """Метрики септальной флуоресценции Pb коллиматора LEHR в кристалле NaI(Tl)."""

    subthreshold_incident_energy: float
    subthreshold_pb_k_photons_count: int
    subthreshold_pb_l_photons_count: int
    tc99m_emitted_histories: int
    exit_plane_septal_fluorescence_direct: int
    exit_plane_septal_fluorescence_parametric: int
    exit_plane_septal_fluorescence_z_score: float
    crystal_families_direct: int
    crystal_families_parametric: int
    primary_component_fraction: float
    septal_scatter_fraction: float
    septal_pb_k_fluorescence_fraction: float
    three_gen_pb_k_iodine_escape_count: int
    family_vs_particle_photopeak_ratio: float
    direct_vs_parametric_photopeak_z_score: float
    direct_vs_parametric_septal_fluor_z_score: float
    direct_vs_parametric_scatter_z_score: float
    passed: bool


@dataclass(frozen=True)
class Exp08SecondaryCascadesAndGenealogyReport:
    """Итоговый отчет верификации вторичных каскадов и сборки родословных (Эксперимент 8)."""

    quick: bool
    reference_standard_types: dict[str, str]
    krause_l_shell_benchmarks: list[LSubshellKrauseBenchmark]
    cascade_multiplicities: list[CascadeMultiplicityMetrics]
    production_cut_scan: list[ProductionCutScanPoint]
    genealogy_oracle_parity: GenealogyOracleParityMetrics
    pipeline_invariance: PipelineInvarianceMetrics
    septal_fluorescence_crosstalk: SeptalFluorescenceCrosstalkMetrics
    max_krause_normalized_deviation: float
    pooled_multiplicity_reduced_chi2: float
    max_multiplicity_reduced_chi2: float
    max_cascade_energy_imbalance: float
    total_causality_violations: int
    total_genealogy_mismatches: int
    figure_path: str
    passed: bool


def _reconstruct_alias_probs(
    prob_slice: NDArray[Float],
    alias_slice: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Точно восстанавливает дискретные вероятности переходов из скомпилированной таблицы Воза."""
    num_entries = int(prob_slice.shape[0])
    if num_entries == 0:
        return np.empty(0, dtype=np.float64)
    probs = np.array(prob_slice, dtype=np.float64)
    for slot_idx in range(num_entries):
        target_idx = int(alias_slice[slot_idx])
        probs[target_idx] += 1.0 - float(prob_slice[slot_idx])
    return probs / float(num_entries)


def _build_single_subshell_physics_buffer(
    base_buffer: PhysicsBuffer,
    atomic_z: int,
    target_local_shell: int,
    photon_cut: float,
) -> PhysicsBuffer:
    """Формирует тестовый срез PhysicsBuffer со 100% фотоионизацией выбранной подоболочки элемента."""
    rel_bank = base_buffer.relaxation_bank
    s_start = int(rel_bank.shell_offsets[atomic_z])
    s_end = int(rel_bank.shell_offsets[atomic_z + 1])
    num_shells = s_end - s_start
    if target_local_shell < 0 or target_local_shell >= num_shells:
        raise ValueError(
            f"Некорректный индекс подоболочки {target_local_shell} для Z={atomic_z} (всего {num_shells})."
        )

    g_start = int(rel_bank.elem_grid_offsets[atomic_z])
    g_end = int(rel_bank.elem_grid_offsets[atomic_z + 1])
    num_grid = g_end - g_start
    p_start = int(rel_bank.elem_prob_offsets[atomic_z])

    custom_subshell_fraction = rel_bank.subshell_fraction.copy()
    elem_slice = slice(p_start, p_start + num_grid * num_shells)
    custom_subshell_fraction[elem_slice] = Float(0.0)
    for row_idx in range(num_grid):
        custom_subshell_fraction[p_start + row_idx * num_shells + target_local_shell] = Float(1.0)

    custom_rel_bank: AtomicRelaxationBank = rel_bank._replace(
        subshell_fraction=custom_subshell_fraction,
    )
    return base_buffer._replace(
        relaxation_bank=custom_rel_bank,
        enable_atomic_relaxation=True,
        photon_production_cut=Float(photon_cut),
    )


def _compute_generating_polynomial_for_shell(
    rel_bank: AtomicRelaxationBank,
    global_shell: int,
    photon_cut: float,
) -> NDArray[np.float64]:
    """Вычисляет точный полином производящей функции G_s(z) числа надпороговых фотонов на графе EADL."""
    memo: dict[int, NDArray[np.float64]] = {}

    def _eval_poly(shell_id: int) -> NDArray[np.float64]:
        if shell_id < 0:
            return np.array([1.0], dtype=np.float64)
        bind_val = float(rel_bank.binding_energy[shell_id])
        if bind_val <= photon_cut or bind_val <= 0.0:
            return np.array([1.0], dtype=np.float64)
        cached = memo.get(shell_id)
        if cached is not None:
            return cached

        l_start = int(rel_bank.line_offsets[shell_id])
        l_end = int(rel_bank.line_offsets[shell_id + 1])
        a_start = int(rel_bank.auger_offsets[shell_id])
        a_end = int(rel_bank.auger_offsets[shell_id + 1])
        if l_end <= l_start and a_end <= a_start:
            unit_poly = np.array([1.0], dtype=np.float64)
            memo[shell_id] = unit_poly
            return unit_poly

        omega_val = float(rel_bank.fluorescence_yield[shell_id])
        has_rad = l_end > l_start
        has_auger = a_end > a_start

        rad_weight = omega_val if has_rad else 0.0
        auger_weight = (1.0 - omega_val) if (has_rad and has_auger) else (1.0 if has_auger else 0.0)
        idle_weight = max(0.0, 1.0 - rad_weight - auger_weight)

        rad_poly = np.array([0.0], dtype=np.float64)
        if has_rad and rad_weight > 0.0:
            rad_probs = _reconstruct_alias_probs(
                rel_bank.line_prob[l_start:l_end],
                rel_bank.line_alias[l_start:l_end],
            )
            for local_idx, prob_r in enumerate(rad_probs):
                if prob_r <= 0.0:
                    continue
                line_pos = l_start + local_idx
                line_ene = float(rel_bank.line_energy[line_pos])
                vac_next = int(rel_bank.line_vacancy_shell[line_pos])
                sub_poly = _eval_poly(vac_next)
                if line_ene > photon_cut:
                    term_poly = np.concatenate([np.zeros(1, dtype=np.float64), sub_poly])
                else:
                    term_poly = sub_poly
                if term_poly.size > rad_poly.size:
                    rad_poly = np.pad(rad_poly, (0, term_poly.size - rad_poly.size))
                rad_poly[: term_poly.size] += prob_r * term_poly

        auger_poly = np.array([0.0], dtype=np.float64)
        if has_auger and auger_weight > 0.0:
            auger_probs = _reconstruct_alias_probs(
                rel_bank.auger_prob[a_start:a_end],
                rel_bank.auger_alias[a_start:a_end],
            )
            for local_idx, prob_a in enumerate(auger_probs):
                if prob_a <= 0.0:
                    continue
                aug_pos = a_start + local_idx
                vac_first = int(rel_bank.auger_vacancy_shell_1[aug_pos])
                vac_second = int(rel_bank.auger_vacancy_shell_2[aug_pos])
                branch_poly = np.convolve(_eval_poly(vac_first), _eval_poly(vac_second))
                if branch_poly.size > auger_poly.size:
                    auger_poly = np.pad(auger_poly, (0, branch_poly.size - auger_poly.size))
                auger_poly[: branch_poly.size] += prob_a * branch_poly

        max_len = max(rad_poly.size, auger_poly.size, 1)
        total_poly = np.zeros(max_len, dtype=np.float64)
        total_poly[0] += idle_weight
        total_poly[: rad_poly.size] += rad_weight * rad_poly
        total_poly[: auger_poly.size] += auger_weight * auger_poly
        memo[shell_id] = total_poly
        return total_poly

    return _eval_poly(global_shell)


def _compute_eadl_l_subshell_effective_yields(
    attenuation_db: AttenuationDataBase,
    atomic_z: int,
) -> dict[int, float]:
    """Вычисляет аналитические выходы omega_L3 (6), nu_L2 (5), nu_L1 (3) на графе переходов EADL."""
    rel_data = attenuation_db.get_element_relaxation(atomic_z)
    desig_to_local = {int(desig): idx for idx, desig in enumerate(rel_data.subshell_designator)}
    l_shell_indices = {desig_to_local[3], desig_to_local[5], desig_to_local[6]}
    memo: dict[int, float] = {}

    def _eval_l_yield(local_shell: int) -> float:
        if local_shell not in l_shell_indices:
            return 0.0
        cached = memo.get(local_shell)
        if cached is not None:
            return cached

        omega_s = float(rel_data.fluorescence_yield[local_shell])
        r_start = int(rel_data.rad_offsets[local_shell])
        r_end = int(rel_data.rad_offsets[local_shell + 1])
        a_start = int(rel_data.auger_offsets[local_shell])
        a_end = int(rel_data.auger_offsets[local_shell + 1])

        rad_contrib = 0.0
        if r_end > r_start:
            r_probs = np.asarray(rel_data.rad_probability[r_start:r_end], dtype=np.float64)
            r_sum = float(np.sum(r_probs))
            if r_sum > 0.0:
                for off in range(r_start, r_end):
                    prob_r = float(rel_data.rad_probability[off]) / r_sum
                    vac_r = desig_to_local.get(int(rel_data.rad_vacancy_designator[off]), -1)
                    sub_val = _eval_l_yield(vac_r) if (0 <= vac_r < local_shell) else 0.0
                    rad_contrib += prob_r * (1.0 + sub_val)

        auger_contrib = 0.0
        if a_end > a_start:
            a_probs = np.asarray(rel_data.auger_probability[a_start:a_end], dtype=np.float64)
            a_sum = float(np.sum(a_probs))
            if a_sum > 0.0:
                for off in range(a_start, a_end):
                    prob_a = float(rel_data.auger_probability[off]) / a_sum
                    vac_1 = desig_to_local.get(int(rel_data.auger_vacancy_primary[off]), -1)
                    vac_2 = desig_to_local.get(int(rel_data.auger_vacancy_secondary[off]), -1)
                    sub_1 = _eval_l_yield(vac_1) if (0 <= vac_1 < local_shell) else 0.0
                    sub_2 = _eval_l_yield(vac_2) if (0 <= vac_2 < local_shell) else 0.0
                    auger_contrib += prob_a * (sub_1 + sub_2)

        result_val = omega_s * rad_contrib + (1.0 - omega_s) * auger_contrib
        memo[local_shell] = result_val
        return result_val

    return {
        6: _eval_l_yield(desig_to_local[6]),
        5: _eval_l_yield(desig_to_local[5]),
        3: _eval_l_yield(desig_to_local[3]),
    }


def _compute_expected_photoelectric_local_deposit(
    material: Material,
    incident_energy: float,
    photon_cut: float,
    attenuation_db: AttenuationDataBase,
) -> float:
    """Вычисляет аналитическое матожидание локального энерговыделения фотоэффекта <E_dep(E_cut)>."""
    comp_items = list(material.composition_dict.items())
    query_grid = np.array([incident_energy], dtype=Float)
    elem_weights: list[tuple[int, float]] = []
    weight_sum = 0.0
    for elem_sym, mass_frac in comp_items:
        el_table = attenuation_db.elements_MAC[elem_sym]
        mac_pe = float(
            _interpolate_element_on_material_grid(
                query_grid,
                el_table["Energy"],
                el_table["Coefficient"]["PhotoelectricEffect"],
            )[0]
        )
        part_w = float(mass_frac) * mac_pe
        weight_sum += part_w
        elem_weights.append((int(atomic_number[elem_sym]), part_w))

    expected_deposit = 0.0
    for elem_z, raw_w in elem_weights:
        elem_prob = raw_w / weight_sum
        if incident_energy <= photon_cut:
            expected_deposit += elem_prob * incident_energy
            continue

        symbol = element_symbol[elem_z]
        rel_data = attenuation_db.get_element_relaxation(symbol)
        e_grid = np.asarray(attenuation_db.elements_MAC[symbol]["Energy"], dtype=np.float64)
        frac_table = np.asarray(rel_data.subshell_fraction, dtype=np.float64)
        bind_energies = np.asarray(rel_data.binding_energy, dtype=np.float64)
        fluo_yields = np.asarray(rel_data.fluorescence_yield, dtype=np.float64)
        num_shells = int(bind_energies.size)

        lo_idx = max(0, min(int(np.searchsorted(e_grid, incident_energy, side="right")) - 1, int(e_grid.size) - 2))
        hi_idx = lo_idx + 1
        log_lo = math.log(float(e_grid[lo_idx]))
        log_hi = math.log(float(e_grid[hi_idx]))
        interp_t = 0.0 if log_hi <= log_lo else max(0.0, min(1.0, (math.log(incident_energy) - log_lo) / (log_hi - log_lo)))
        shell_probs = frac_table[lo_idx] + interp_t * (frac_table[hi_idx] - frac_table[lo_idx])
        shell_probs = np.where(bind_energies <= incident_energy, np.maximum(shell_probs, 0.0), 0.0)

        desig_to_local = {int(desig): idx for idx, desig in enumerate(rel_data.subshell_designator)}
        memo_sec: dict[int, float] = {}

        def _expected_sec_energy(local_idx: int) -> float:
            if local_idx < 0:
                return 0.0
            bind_s = float(bind_energies[local_idx])
            if bind_s <= photon_cut or bind_s <= 0.0:
                return 0.0
            if local_idx in memo_sec:
                return memo_sec[local_idx]

            omega_s = float(fluo_yields[local_idx])
            r_start = int(rel_data.rad_offsets[local_idx])
            r_end = int(rel_data.rad_offsets[local_idx + 1])
            a_start = int(rel_data.auger_offsets[local_idx])
            a_end = int(rel_data.auger_offsets[local_idx + 1])

            rad_e = 0.0
            has_rad = r_end > r_start
            has_aug = a_end > a_start
            if has_rad and omega_s > 0.0:
                r_sum = float(np.sum(rel_data.rad_probability[r_start:r_end]))
                if r_sum > 0.0:
                    for off in range(r_start, r_end):
                        prob_r = float(rel_data.rad_probability[off]) / r_sum
                        ene_r = float(rel_data.rad_energy[off])
                        vac_1 = desig_to_local.get(int(rel_data.rad_vacancy_designator[off]), -1)
                        branch_e = ene_r if ene_r > photon_cut else 0.0
                        if 0 <= vac_1 < local_idx and float(bind_energies[vac_1]) > photon_cut:
                            branch_e += _expected_sec_energy(vac_1)
                        rad_e += prob_r * branch_e

            aug_e = 0.0
            aug_weight = (1.0 - omega_s) if (has_rad and has_aug) else (1.0 if has_aug else 0.0)
            if has_aug and aug_weight > 0.0:
                a_sum = float(np.sum(rel_data.auger_probability[a_start:a_end]))
                if a_sum > 0.0:
                    for off in range(a_start, a_end):
                        prob_a = float(rel_data.auger_probability[off]) / a_sum
                        vac_1 = desig_to_local.get(int(rel_data.auger_vacancy_primary[off]), -1)
                        vac_2 = desig_to_local.get(int(rel_data.auger_vacancy_secondary[off]), -1)
                        branch_a = 0.0
                        if 0 <= vac_2 < local_idx and float(bind_energies[vac_2]) > photon_cut:
                            branch_a += _expected_sec_energy(vac_2)
                        if 0 <= vac_1 < local_idx and float(bind_energies[vac_1]) > photon_cut:
                            branch_a += _expected_sec_energy(vac_1)
                        aug_e += prob_a * branch_a

            val_sec = (omega_s if has_rad else 0.0) * rad_e + aug_weight * aug_e
            memo_sec[local_idx] = val_sec
            return val_sec

        elem_sec_total = 0.0
        for s_idx in range(num_shells):
            prob_s = float(shell_probs[s_idx])
            if prob_s > 0.0:
                elem_sec_total += prob_s * _expected_sec_energy(s_idx)
        expected_deposit += elem_prob * max(0.0, incident_energy - elem_sec_total)

    return expected_deposit


@njit(cache=True)
def _run_vacancy_cascade_kernel(
    num_trials: int,
    target_z: Charge,
    probe_energy: float,
    l_band_min: float,
    l_band_max: float,
    k_alpha1_energy: float,
    k_band_min: float,
    m_band_max: float,
    hist_edges: NDArray[np.float64],
    physics_buffer: PhysicsBuffer,
    state: KinematicState,
    act_buffer: SecondaryActivationBuffer,
    rng_ctx: RNGContext,
) -> tuple[NDArray[np.int64], int, NDArray[np.int64], float, int]:
    """Вызывает partition_photoelectric_energy_kernel и собирает статистику множественности, спектра и времен."""
    mult_counts = np.zeros(8, dtype=np.int64)
    l_band_photons = 0
    num_hist_bins = hist_edges.shape[0] - 1
    energy_hist = np.zeros(num_hist_bins, dtype=np.int64)
    max_imbalance = 0.0
    causality_violations = 0
    slot_idx = Index(0)

    for trial_idx in range(num_trials):
        act_buffer.cursor[0] = Index(0)
        act_time = Time(10.0 + 0.05 * float(trial_idx))
        local_dep = float(
            partition_photoelectric_energy_kernel(
                state,
                slot_idx,
                ID(trial_idx),
                Energy(probe_energy),
                Energy(probe_energy),
                target_z,
                act_time,
                physics_buffer,
                act_buffer,
                rng_ctx,
            )
        )
        emitted_count = int(act_buffer.cursor[0])
        capped_mult = emitted_count if emitted_count < 7 else 7
        mult_counts[capped_mult] += 1

        sec_sum = 0.0
        has_ka1 = False
        time_k = -1.0
        time_l = -1.0
        time_m = -1.0
        count_k = 0
        count_l = 0
        count_m = 0

        for sec_idx in range(emitted_count):
            sec_ene = float(act_buffer.energy[sec_idx])
            sec_time = float(act_buffer.emission_time[sec_idx])
            sec_sum += sec_ene

            if sec_time + 1e-15 < float(act_time):
                causality_violations += 1

            if l_band_min <= sec_ene <= l_band_max:
                l_band_photons += 1

            if num_hist_bins > 0:
                bin_pos = int(np.searchsorted(hist_edges, sec_ene, side="right")) - 1
                if 0 <= bin_pos < num_hist_bins:
                    energy_hist[bin_pos] += 1

            if sec_ene >= k_band_min:
                count_k += 1
                time_k = sec_time
                if abs(sec_ene - k_alpha1_energy) <= 2.0e-4:
                    has_ka1 = True
            elif l_band_min <= sec_ene <= l_band_max:
                count_l += 1
                if time_l < 0.0 or sec_time < time_l:
                    time_l = sec_time
            elif sec_ene <= m_band_max:
                count_m += 1
                if time_m < 0.0 or sec_time < time_m:
                    time_m = sec_time

        # Если испущен K-фотон, все остальные фотоны каскада являются потомками его вакансии -> t >= t_K
        if count_k == 1:
            for sec_idx in range(emitted_count):
                sec_ene = float(act_buffer.energy[sec_idx])
                sec_time = float(act_buffer.emission_time[sec_idx])
                if sec_ene < k_band_min and (sec_time + 1e-15 < time_k):
                    causality_violations += 1
            # На бесветвевой радиационной цепочке K_alpha1 (K -> L3) -> L-фотон (L3 -> M) -> M-фотон
            # переходы Костера–Кронига на L3 невозможны, поэтому строго t_act <= t_K <= t_L <= t_M
            if has_ka1 and count_l == 1 and count_m >= 1:
                if (time_l + 1e-15 < time_k) or (time_m + 1e-15 < time_l):
                    causality_violations += 1

        imbalance = abs(probe_energy - (local_dep + sec_sum))
        if imbalance > max_imbalance:
            max_imbalance = imbalance

    return mult_counts, l_band_photons, energy_hist, max_imbalance, causality_violations


@njit(cache=True)
def _run_production_cut_material_kernel(
    num_events: int,
    incident_energy: float,
    material_id: Index,
    pe_col_idx: Index,
    k_band_min: float,
    l_band_min: float,
    l_band_max: float,
    m_band_max: float,
    physics_buffer: PhysicsBuffer,
    state: KinematicState,
    act_buffer: SecondaryActivationBuffer,
    rng_ctx: RNGContext,
) -> tuple[float, float, int, int, int, int, float, int]:
    """Прогоняет ансамбль фотоэффектов в материале при заданном photon_production_cut."""
    sum_dep = 0.0
    sum_dep_sq = 0.0
    total_photons = 0
    k_count = 0
    l_count = 0
    m_count = 0
    max_imbalance = 0.0
    causality_violations = 0
    slot_idx = Index(0)

    for ev_idx in range(num_events):
        act_buffer.cursor[0] = Index(0)
        act_time = Time(5.0 + 0.1 * float(ev_idx))
        target_z = _sample_Z_scalar(
            material_id,
            pe_col_idx,
            Float(incident_energy),
            physics_buffer,
            rng_ctx,
        )
        local_dep = float(
            partition_photoelectric_energy_kernel(
                state,
                slot_idx,
                ID(ev_idx),
                Energy(incident_energy),
                Energy(incident_energy),
                target_z,
                act_time,
                physics_buffer,
                act_buffer,
                rng_ctx,
            )
        )
        sum_dep += local_dep
        sum_dep_sq += local_dep * local_dep

        cur_count = int(act_buffer.cursor[0])
        total_photons += cur_count
        sec_sum = 0.0
        time_k = -1.0
        has_k = False
        for sec_idx in range(cur_count):
            sec_ene = float(act_buffer.energy[sec_idx])
            sec_time = float(act_buffer.emission_time[sec_idx])
            sec_sum += sec_ene
            if sec_time + 1e-15 < float(act_time):
                causality_violations += 1
            if sec_ene >= k_band_min:
                k_count += 1
                has_k = True
                time_k = sec_time
            elif l_band_min <= sec_ene <= l_band_max:
                l_count += 1
            elif sec_ene <= m_band_max:
                m_count += 1

        if has_k:
            for sec_idx in range(cur_count):
                sec_ene = float(act_buffer.energy[sec_idx])
                sec_time = float(act_buffer.emission_time[sec_idx])
                if sec_ene < k_band_min and (sec_time + 1e-15 < time_k):
                    causality_violations += 1

        imbalance = abs(incident_energy - (local_dep + sec_sum))
        if imbalance > max_imbalance:
            max_imbalance = imbalance

    return (
        sum_dep,
        sum_dep_sq,
        total_photons,
        k_count,
        l_count,
        m_count,
        max_imbalance,
        causality_violations,
    )


def _compile_multi_element_physics_buffer() -> tuple[PhysicsBuffer, dict[str, Index], Index]:
    """Компилирует PhysicsBuffer со свинцом, вольфрамом и йодидом натрия для Блока 8.1."""
    mat_db = database_setting.material_database
    att_db = database_setting.attenuation_database
    processes = [
        proc_cls(att_db, process_col_idx=Index(col_idx))
        for col_idx, proc_cls in enumerate(processes_settings.processes_list)
    ]
    pe_col = next(
        Index(col_idx)
        for col_idx, proc_obj in enumerate(processes)
        if proc_obj.process_id == ProcessID(ProcessType.PHOTOELECTRIC)
    )

    tungsten_mat = (
        mat_db["W"]
        if "W" in mat_db
        else Material(
            name="W",
            density=Float(19.3 * units.g / units.cm3),
            composition={"W": Float(1.0)},
        )
    )
    world = Volume(
        geometry=Box(Float(120.0), Float(120.0), Float(120.0)),
        material=mat_db["Sodium Iodide"],
        name="Exp08PhysicsWorld",
    )
    lead_vol = Volume(
        geometry=Box(Float(20.0), Float(20.0), Float(20.0)),
        material=mat_db["Pb"],
        name="Exp08LeadBox",
    )
    lead_vol.translate(x=Float(-30.0))
    tungsten_vol = Volume(
        geometry=Box(Float(20.0), Float(20.0), Float(20.0)),
        material=tungsten_mat,
        name="Exp08TungstenBox",
    )
    tungsten_vol.translate(x=Float(30.0))
    world.add_child(lead_vol)
    world.add_child(tungsten_vol)

    phys_buf = PhysicsCompiler().compile_scene(
        world,
        processes,
        enable_atomic_relaxation=True,
        photon_production_cut=Float(0.5 * units.keV),
    )
    flat_scene = FlattenedScene(world)
    mat_ids: dict[str, Index] = {}
    for vol_idx, (vol_obj, _, _) in enumerate(flat_scene.flat_list):
        if vol_obj is world:
            mat_ids["Sodium Iodide"] = Index(phys_buf.majorant_material_map[vol_idx])
        elif vol_obj is lead_vol:
            mat_ids["Pb"] = Index(phys_buf.majorant_material_map[vol_idx])
        elif vol_obj is tungsten_vol:
            mat_ids["W"] = Index(phys_buf.majorant_material_map[vol_idx])
    return phys_buf, mat_ids, pe_col


def _run_block_8_1_deep_cascades(
    quick: bool,
) -> tuple[
    list[LSubshellKrauseBenchmark],
    list[CascadeMultiplicityMetrics],
    list[ProductionCutScanPoint],
    dict[str, list[float]],
    dict[str, list[float]],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Выполняет Блок 8.1: L-выходы Костера–Кронига, производящая функция G_K(z) и скан E_cut."""
    att_db = database_setting.attenuation_database
    mat_db = database_setting.material_database
    base_phys_buf, mat_ids, pe_col_idx = _compile_multi_element_physics_buffer()

    bank_single = ParticleBank.allocate(1)
    act_buffer = SecondaryActivationBuffer.allocate(64)
    rng = np.random.default_rng(20260801)
    rng_ctx = RNGContext.from_numpy_rng(rng)

    # 8.1a: Внешняя сверка omega_L3, nu_L2, nu_L1 с Krause (1979) и EADL
    l_trials = 40_000 if quick else 150_000
    l_bands_by_z: dict[int, tuple[float, float]] = {
        53: (float(3.0 * units.keV), float(5.3 * units.keV)),
        74: (float(7.0 * units.keV), float(12.2 * units.keV)),
        82: (float(8.5 * units.keV), float(16.0 * units.keV)),
    }
    eadl_l_cache: dict[int, dict[int, float]] = {
        elem_z: _compute_eadl_l_subshell_effective_yields(att_db, elem_z)
        for elem_z in (53, 74, 82)
    }
    dummy_edges = np.array([0.0, 1.0], dtype=np.float64)
    krause_benchmarks: list[LSubshellKrauseBenchmark] = []

    for sym, elem_z, obs_name, desig_code, krause_val, ref_tol, citation in KRAUSE_1979_L_SHELL_STANDARDS:
        rel_data = att_db.get_element_relaxation(elem_z)
        desig_map = {int(desig): idx for idx, desig in enumerate(rel_data.subshell_designator)}
        local_shell = desig_map[desig_code]
        shell_buf = _build_single_subshell_physics_buffer(
            base_buffer=base_phys_buf,
            atomic_z=elem_z,
            target_local_shell=local_shell,
            photon_cut=float(0.4 * units.keV),
        )
        l_min, l_max = l_bands_by_z[elem_z]
        _, l_photons_count, _, _, _ = _run_vacancy_cascade_kernel(
            num_trials=l_trials,
            target_z=Charge(elem_z),
            probe_energy=float(50.0 * units.keV),
            l_band_min=l_min,
            l_band_max=l_max,
            k_alpha1_energy=float(100.0 * units.keV),
            k_band_min=float(60.0 * units.keV),
            m_band_max=float(2.5 * units.keV),
            hist_edges=dummy_edges,
            physics_buffer=shell_buf,
            state=bank_single.state,
            act_buffer=act_buffer,
            rng_ctx=rng_ctx,
        )
        mc_yield = float(l_photons_count) / float(l_trials)
        eadl_val = eadl_l_cache[elem_z][desig_code]
        # Стандартная ошибка оценки среднего числа L-квантов (с учетом небольшого вклада дисперсии Пуассона/Бернулли)
        se_eadl = math.sqrt(max(eadl_val * (1.0 - min(eadl_val, 0.95)), 1e-6) / float(l_trials))
        z_vs_eadl = abs(mc_yield - eadl_val) / se_eadl
        sys_diff = eadl_val - krause_val
        norm_dev = abs(mc_yield - krause_val) / ref_tol
        passed_item = (z_vs_eadl <= 3.5) and (norm_dev <= 1.0)

        krause_benchmarks.append(
            LSubshellKrauseBenchmark(
                element_symbol=sym,
                atomic_z=elem_z,
                observable_name=obs_name,
                num_vacancies=l_trials,
                mc_value=mc_yield,
                eadl_table_value=eadl_val,
                mc_vs_eadl_z_score=z_vs_eadl,
                krause_1979_value=krause_val,
                eadl_vs_krause_systematic_diff=sys_diff,
                reference_tolerance=ref_tol,
                normalized_deviation=norm_dev,
                citation=citation,
                passed=passed_item,
            )
        )

    # 8.1b: Распределение мультифотонной множественности P(N_gamma = 0, 1, 2, >=3) против G_K(z)
    k_trials = 100_000 if quick else 500_000
    pb_hist_edges = np.linspace(float(1.2 * units.keV), float(90.0 * units.keV), 179, dtype=np.float64)
    pb_hist_centers = 0.5 * (pb_hist_edges[:-1] + pb_hist_edges[1:])
    pb_cascade_counts = np.zeros(pb_hist_centers.size, dtype=np.float64)

    multiplicity_configs: tuple[tuple[str, int, float, float, float, float, float], ...] = (
        ("I", 53, float(0.5 * units.keV), float(28.612 * units.keV), float(25.0 * units.keV), float(3.0 * units.keV), float(1.2 * units.keV)),
        ("W", 74, float(1.0 * units.keV), float(59.318 * units.keV), float(55.0 * units.keV), float(7.0 * units.keV), float(3.0 * units.keV)),
        ("Pb", 82, float(1.0 * units.keV), float(74.969 * units.keV), float(70.0 * units.keV), float(8.5 * units.keV), float(4.0 * units.keV)),
    )
    cascade_multiplicities: list[CascadeMultiplicityMetrics] = []
    mult_mc_map: dict[str, list[float]] = {}
    mult_th_map: dict[str, list[float]] = {}
    extra_imbalance = 0.0
    extra_causality_violations = 0

    for sym, elem_z, p_cut, ka1_ene, k_min, l_min, m_max in multiplicity_configs:
        rel_data = att_db.get_element_relaxation(elem_z)
        desig_map = {int(desig): idx for idx, desig in enumerate(rel_data.subshell_designator)}
        local_k = desig_map[1]
        k_buf = _build_single_subshell_physics_buffer(
            base_buffer=base_phys_buf,
            atomic_z=elem_z,
            target_local_shell=local_k,
            photon_cut=p_cut,
        )
        global_k = int(k_buf.relaxation_bank.shell_offsets[elem_z]) + local_k
        poly_gk = _compute_generating_polynomial_for_shell(
            rel_bank=k_buf.relaxation_bank,
            global_shell=global_k,
            photon_cut=p_cut,
        )
        # Группируем коэффициенты для N_gamma = 0, 1, 2, >=3
        padded_poly = np.pad(poly_gk, (0, max(0, 4 - poly_gk.size)))
        probs_th_4 = [
            float(padded_poly[0]),
            float(padded_poly[1]),
            float(padded_poly[2]),
            float(np.sum(padded_poly[3:])),
        ]

        edges_arg = pb_hist_edges if elem_z == 82 else dummy_edges
        _, l_max_z = l_bands_by_z[elem_z]
        raw_mult, _, raw_hist, max_imb, caus_viol = _run_vacancy_cascade_kernel(
            num_trials=k_trials,
            target_z=Charge(elem_z),
            probe_energy=float(140.5 * units.keV),
            l_band_min=l_min,
            l_band_max=l_max_z,
            k_alpha1_energy=ka1_ene,
            k_band_min=k_min,
            m_band_max=m_max,
            hist_edges=edges_arg,
            physics_buffer=k_buf,
            state=bank_single.state,
            act_buffer=act_buffer,
            rng_ctx=rng_ctx,
        )
        if elem_z == 82:
            pb_cascade_counts = raw_hist.astype(np.float64)
        extra_imbalance = max(extra_imbalance, float(max_imb))
        extra_causality_violations += int(caus_viol)

        counts_4 = np.array(
            [
                raw_mult[0],
                raw_mult[1],
                raw_mult[2],
                int(np.sum(raw_mult[3:])),
            ],
            dtype=np.float64,
        )
        probs_mc_4 = (counts_4 / float(k_trials)).tolist()
        expected_4 = np.asarray(probs_th_4, dtype=np.float64) * float(k_trials)
        valid_bins = expected_4 >= 15.0
        ndf_val = max(int(np.sum(valid_bins)) - 1, 1)
        chi2_val = float(
            np.sum(((counts_4[valid_bins] - expected_4[valid_bins]) ** 2) / expected_4[valid_bins])
        )
        red_chi2 = chi2_val / float(ndf_val)
        chi2_pval = compute_chi2_pvalue(chi2_val, ndf_val)

        bin_se = np.sqrt(
            np.maximum(
                np.asarray(probs_th_4) * (1.0 - np.asarray(probs_th_4)) / float(k_trials),
                1e-15,
            )
        )
        bin_z = np.abs(np.asarray(probs_mc_4) - np.asarray(probs_th_4)) / bin_se
        max_z = float(np.max(bin_z[valid_bins]))

        k_indices = np.arange(raw_mult.size, dtype=np.float64)
        mean_mc = float(np.sum(k_indices * raw_mult.astype(np.float64))) / float(k_trials)
        poly_indices = np.arange(poly_gk.size, dtype=np.float64)
        mean_th = float(np.sum(poly_indices * poly_gk))

        mult_mc_map[sym] = probs_mc_4
        mult_th_map[sym] = probs_th_4
        cascade_multiplicities.append(
            CascadeMultiplicityMetrics(
                element_symbol=sym,
                atomic_z=elem_z,
                num_vacancies=k_trials,
                photon_cut=p_cut,
                probs_mc=probs_mc_4,
                probs_generating_poly=probs_th_4,
                mean_photons_mc=mean_mc,
                mean_photons_theory=mean_th,
                reduced_chi2=red_chi2,
                ndf=ndf_val,
                max_bin_z_score=max_z,
                passed=(chi2_pval >= 0.005) and (max_z <= 3.5) and (caus_viol == 0) and (max_imb < 1e-14),
            )
        )

    # 8.1c: Сканирование photon_production_cut in {0.5, 2.0, 5.0, 15.0, 40.0, 90.0} кэВ
    cut_grid = np.array([0.5, 2.0, 5.0, 15.0, 40.0, 90.0], dtype=np.float64) * float(units.keV)
    cut_events = 25_000 if quick else 100_000
    incident_tc = float(140.5 * units.keV)
    cut_scan_points: list[ProductionCutScanPoint] = []
    pb_mc_curve = np.zeros(cut_grid.size, dtype=np.float64)
    pb_th_curve = np.zeros(cut_grid.size, dtype=np.float64)

    for mat_label, k_min_b, l_min_b, l_max_b, m_max_b in (
        ("Pb", float(70.0 * units.keV), float(9.0 * units.keV), float(16.0 * units.keV), float(4.0 * units.keV)),
        ("Sodium Iodide", float(25.0 * units.keV), float(3.2 * units.keV), float(5.3 * units.keV), float(1.2 * units.keV)),
    ):
        mat_obj = mat_db[mat_label]
        mat_idx = mat_ids[mat_label]
        for cut_pos, cut_val in enumerate(cut_grid):
            cut_buf = base_phys_buf._replace(
                enable_atomic_relaxation=True,
                photon_production_cut=Float(cut_val),
            )
            (
                sum_dep,
                sum_dep_sq,
                tot_ph,
                k_cnt,
                l_cnt,
                m_cnt,
                max_imb,
                caus_viol,
            ) = _run_production_cut_material_kernel(
                num_events=cut_events,
                incident_energy=incident_tc,
                material_id=mat_idx,
                pe_col_idx=pe_col_idx,
                k_band_min=k_min_b,
                l_band_min=l_min_b,
                l_band_max=l_max_b,
                m_band_max=m_max_b,
                physics_buffer=cut_buf,
                state=bank_single.state,
                act_buffer=act_buffer,
                rng_ctx=rng_ctx,
            )
            mean_mc = sum_dep / float(cut_events)
            mean_th = _compute_expected_photoelectric_local_deposit(
                material=mat_obj,
                incident_energy=incident_tc,
                photon_cut=float(cut_val),
                attenuation_db=att_db,
            )
            sample_var = max((sum_dep_sq / float(cut_events)) - mean_mc * mean_mc, 0.0)
            sample_se = math.sqrt(sample_var / float(cut_events))
            z_dep = 0.0 if sample_se <= 1e-15 else abs(mean_mc - mean_th) / sample_se
            if sample_se <= 1e-15 and abs(mean_mc - mean_th) > 1e-12:
                z_dep = 99.0

            # При E_cut = 90 кэВ > E_K(Pb) = 88 кэВ все вторичные линии закрыты -> строго 0 фотонов
            above_all_shells_ok = (tot_ph == 0) if float(cut_val) >= float(89.0 * units.keV) else True
            # При E_cut = 40 кэВ в Pb закрыты L и M линии (l_cnt == 0, m_cnt == 0), а в NaI закрыты и K линии
            subband_cutoff_ok = True
            if mat_label == "Pb" and float(cut_val) >= float(16.5 * units.keV):
                subband_cutoff_ok = (l_cnt == 0) and (m_cnt == 0)
            if mat_label == "Pb" and float(cut_val) >= float(4.5 * units.keV):
                subband_cutoff_ok = subband_cutoff_ok and (m_cnt == 0)

            point_passed = (
                (z_dep <= 3.2)
                and (max_imb < 1e-14)
                and (caus_viol == 0)
                and above_all_shells_ok
                and subband_cutoff_ok
            )
            if mat_label == "Pb":
                pb_mc_curve[cut_pos] = mean_mc
                pb_th_curve[cut_pos] = mean_th

            denom_ph = float(max(tot_ph, 1))
            cut_scan_points.append(
                ProductionCutScanPoint(
                    material_name=mat_label,
                    photon_cut=float(cut_val),
                    num_events=cut_events,
                    mean_local_deposit_mc=mean_mc,
                    mean_local_deposit_theory=mean_th,
                    mean_deposit_z_score=z_dep,
                    mean_emitted_photons=float(tot_ph) / float(cut_events),
                    k_band_fraction=float(k_cnt) / denom_ph if tot_ph > 0 else 0.0,
                    l_band_fraction=float(l_cnt) / denom_ph if tot_ph > 0 else 0.0,
                    m_band_fraction=float(m_cnt) / denom_ph if tot_ph > 0 else 0.0,
                    max_energy_imbalance=max(float(max_imb), extra_imbalance),
                    causality_time_violations=int(caus_viol) + extra_causality_violations,
                    passed=point_passed,
                )
            )

    return (
        krause_benchmarks,
        cascade_multiplicities,
        cut_scan_points,
        mult_mc_map,
        mult_th_map,
        cut_grid,
        pb_mc_curve,
        pb_th_curve,
        pb_hist_centers,
        pb_cascade_counts,
    )


_EXP08_SHARED_PROPAGATOR: ParticlePropagator | None = None


def _get_exp08_propagator() -> ParticlePropagator:
    """Возвращает общий экземпляр ParticlePropagator со скомпилированными таблицами ослабления."""
    global _EXP08_SHARED_PROPAGATOR
    if _EXP08_SHARED_PROPAGATOR is None:
        _EXP08_SHARED_PROPAGATOR = ParticlePropagator(rng=np.random.default_rng(0))
    return _EXP08_SHARED_PROPAGATOR


def _build_four_generation_heterogeneous_scene(
    source_activity: float,
    half_life_val: float = float(np.inf),
    cone_angle: float = 1.22,
) -> tuple[Volume, Volume, Volume, int, int]:
    """Строит 4-поколенную сцену: Water (15 мм) -> щелевая маска Pb (4 мм) -> 2 детектора NaI (6 мм) -> Pyrex (25 мм)."""
    mat_db = database_setting.material_database
    air_mat = mat_db["Air, Dry (near sea level)"]
    water_mat = mat_db["Water, Liquid"]
    lead_mat = mat_db["Pb"]
    nai_mat = mat_db["Sodium Iodide"]
    pyrex_mat = mat_db["Glass, Borosilicate (Pyrex)"]

    world = Volume(
        geometry=Box(Float(320.0), Float(320.0), Float(320.0)),
        material=air_mat,
        name="World",
    )

    water_phantom = Volume(
        geometry=Box(Float(180.0), Float(180.0), Float(15.0)),
        material=water_mat,
        name="WaterPhantom",
    )
    water_phantom.translate(z=Float(20.0))
    world.add_child(water_phantom)

    # Свинцовая щелевая маска толщиной 4 мм с центральным окном и перемычкой (генерирует >88% фона и Pb K/L рентген)
    mask_configs = (
        ("LeadMaskLeft", -50.0, 0.0, 56.0, 160.0),
        ("LeadMaskRight", 50.0, 0.0, 56.0, 160.0),
        ("LeadMaskTop", 0.0, 50.0, 44.0, 56.0),
        ("LeadMaskBottom", 0.0, -50.0, 44.0, 56.0),
        ("LeadMaskBridge", 0.0, 0.0, 8.0, 44.0),
    )
    for mask_name, center_x, center_y, width_x, width_y in mask_configs:
        slit_bar = Volume(
            geometry=Box(Float(width_x), Float(width_y), Float(4.0)),
            material=lead_mat,
            name=mask_name,
        )
        slit_bar.translate(x=Float(center_x), y=Float(center_y), z=Float(38.0))
        world.add_child(slit_bar)

    # Двухслойный тандем независимых кристаллов NaI(Tl) вдоль оси Z (обеспечивает и Комптон-, и I K-совпадения)
    detector_1 = Volume(
        geometry=Box(Float(48.0), Float(48.0), Float(2.5)),
        material=nai_mat,
        name="Detector_1",
    )
    detector_1.translate(z=Float(45.0))
    world.add_child(detector_1)

    detector_2 = Volume(
        geometry=Box(Float(48.0), Float(48.0), Float(6.0)),
        material=nai_mat,
        name="Detector_2",
    )
    detector_2.translate(z=Float(50.5))
    world.add_child(detector_2)

    pyrex_back = Volume(
        geometry=Box(Float(64.0), Float(64.0), Float(25.0)),
        material=pyrex_mat,
        name="PyrexLightguide",
    )
    pyrex_back.translate(z=Float(67.0))
    world.add_child(pyrex_back)

    src_node = Source.from_point(
        activity=Float(source_activity * units.Bq),
        energy=Float(0.1405 * units.MeV),
        max_polar_angle=Float(cone_angle * units.rad),
        half_life=Float(half_life_val),
        name="HeterogeneousSource",
    )
    src_node.translate(z=Float(-25.0))
    world.add_child(src_node)

    flat_scene = FlattenedScene(world)
    det_1_id = -1
    det_2_id = -1
    for vol_idx, (vol_obj, _, _) in enumerate(flat_scene.flat_list):
        if vol_obj is detector_1:
            det_1_id = vol_idx
        elif vol_obj is detector_2:
            det_2_id = vol_idx
    if det_1_id < 0 or det_2_id < 0:
        raise RuntimeError("Не удалось определить индексы Detector_1 / Detector_2 в FlattenedScene.")

    return world, detector_1, detector_2, det_1_id, det_2_id


def _compute_generation_depths(
    particle_ids: NDArray[np.int64],
    parent_ids: NDArray[np.int64],
) -> NDArray[np.int32]:
    """Вычисляет поколение каждой частицы (1 — первичный корень, 2 — ребенок, 3 — внук, >=4 — правнуки)."""
    num_p = int(particle_ids.size)
    if num_p == 0:
        return np.empty(0, dtype=np.int32)
    sort_order = np.argsort(particle_ids)
    sorted_pids = particle_ids[sort_order]
    sorted_pars = parent_ids[sort_order]

    found = np.searchsorted(sorted_pids, sorted_pars)
    clipped = np.clip(found, 0, num_p - 1)
    has_valid_parent = (sorted_pars >= 0) & (sorted_pids[clipped] == sorted_pars)

    depths_sorted = np.ones(num_p, dtype=np.int32)
    current_ancestors = np.where(has_valid_parent, clipped, -1)
    for _ in range(64):
        active_mask = current_ancestors >= 0
        if not np.any(active_mask):
            break
        depths_sorted[active_mask] += 1
        next_ancestors = np.full(num_p, -1, dtype=np.int64)
        valid_slots = current_ancestors[active_mask]
        next_ancestors[active_mask] = np.where(
            has_valid_parent[valid_slots],
            clipped[valid_slots],
            -1,
        )
        current_ancestors = next_ancestors

    depths = np.empty(num_p, dtype=np.int32)
    depths[sort_order] = depths_sorted
    return depths


def _max_float64_ulp_diff(first_arr: NDArray[np.float64], second_arr: NDArray[np.float64]) -> int:
    """Вычисляет максимальное расхождение в единицах младшего разряда IEEE-754 float64 (ULP)."""
    if first_arr.size == 0 and second_arr.size == 0:
        return 0
    if first_arr.shape != second_arr.shape:
        return 10**9
    bits_a = np.ascontiguousarray(first_arr, dtype=np.float64).view(np.int64)
    bits_b = np.ascontiguousarray(second_arr, dtype=np.float64).view(np.int64)
    # Приведение знаково-магнитудного представления IEEE-754 к упорядоченному целому (-0.0 == +0.0)
    ordered_a = np.where(bits_a < 0, np.int64(-9223372036854775808) - bits_a, bits_a)
    ordered_b = np.where(bits_b < 0, np.int64(-9223372036854775808) - bits_b, bits_b)
    return int(np.max(np.abs(ordered_a - ordered_b)))


def _read_hdf5_assembler_snapshot(h5_path: Path) -> dict[str, Any]:
    """Читает канонический снимок таблиц initial_states и interactions/* из HDF5-файла."""
    snapshot: dict[str, Any] = {"initial_states": None, "interactions": {}}
    if not h5_path.exists():
        return snapshot
    with h5py.File(h5_path, "r") as h5_file:
        if "initial_states" in h5_file:
            init_grp = h5_file["initial_states"]
            snapshot["initial_states"] = {
                key: np.asarray(init_grp[key][:]) for key in init_grp.keys()
            }
        if "interactions" in h5_file:
            inter_root = h5_file["interactions"]
            for grp_name in inter_root.keys():
                sub_grp = inter_root[grp_name]
                snapshot["interactions"][grp_name] = {
                    key: np.asarray(sub_grp[key][:]) for key in sub_grp.keys()
                }
    return snapshot


def _compare_interaction_group_canonical(
    oracle_pids: NDArray[np.int64],
    oracle_vol_ids: NDArray[np.uint32],
    oracle_proc_codes: NDArray[np.uint8],
    oracle_edep: NDArray[np.float64],
    oracle_pos: NDArray[np.float64],
    assembler_group: dict[str, NDArray[Any]] | None,
) -> tuple[int, int]:
    """Канонически сверяет строки группы взаимодействий (mismatches, max_energy_ulp)."""
    oracle_len = int(oracle_pids.size)
    if assembler_group is None:
        return (0, 0) if oracle_len == 0 else (oracle_len, 10**6)

    assem_pids = np.asarray(assembler_group["particle_ID"], dtype=np.int64)
    if int(assem_pids.size) != oracle_len:
        return abs(int(assem_pids.size) - oracle_len) + 1, 10**6
    if oracle_len == 0:
        return 0, 0

    assem_vols = np.asarray(assembler_group["volume_id"], dtype=np.uint32)
    assem_procs = np.asarray(assembler_group["process_code"], dtype=np.uint8)
    assem_edep = np.asarray(assembler_group["energy_deposit"], dtype=np.float64)
    assem_pos = np.asarray(assembler_group["global_position"], dtype=np.float64)

    order_or = np.lexsort((oracle_pos[:, 2], oracle_pos[:, 0], oracle_edep, oracle_procs := oracle_proc_codes, oracle_vol_ids, oracle_pids))
    order_as = np.lexsort((assem_pos[:, 2], assem_pos[:, 0], assem_edep, assem_procs, assem_vols, assem_pids))

    pid_diff = int(np.sum(oracle_pids[order_or] != assem_pids[order_as]))
    vol_diff = int(np.sum(oracle_vol_ids[order_or] != assem_vols[order_as]))
    proc_diff = int(np.sum(oracle_procs[order_or] != assem_procs[order_as]))
    pos_ulp = _max_float64_ulp_diff(oracle_pos[order_or], assem_pos[order_as])
    edep_ulp = _max_float64_ulp_diff(oracle_edep[order_or], assem_edep[order_as])
    mismatches = pid_diff + vol_diff + proc_diff + (1 if pos_ulp > 0 else 0) + (1 if edep_ulp > 0 else 0)
    return mismatches, max(edep_ulp, pos_ulp)


def _compare_two_assembler_snapshots(
    ref_snap: dict[str, Any],
    cand_snap: dict[str, Any],
    compare_initial_states: bool = True,
) -> tuple[int, int, int]:
    """Сверяет два снимка HDF5 HistoryAssemblerHandler: (id_mismatches, inter_mismatches, max_ulp)."""
    id_mismatches = 0
    max_ulp = 0

    if compare_initial_states:
        ref_init = ref_snap["initial_states"]
        cand_init = cand_snap["initial_states"]
        if (ref_init is None) != (cand_init is None):
            id_mismatches += 1
        elif ref_init is not None and cand_init is not None:
            ref_pids = np.asarray(ref_init["particle_ID"], dtype=np.int64)
            cand_pids = np.asarray(cand_init["particle_ID"], dtype=np.int64)
            if ref_pids.size != cand_pids.size:
                id_mismatches += abs(int(ref_pids.size) - int(cand_pids.size)) + 1
            elif ref_pids.size > 0:
                ord_r = np.argsort(ref_pids)
                ord_c = np.argsort(cand_pids)
                id_mismatches += int(np.sum(ref_pids[ord_r] != cand_pids[ord_c]))
                id_mismatches += int(
                    np.sum(
                        np.asarray(ref_init["parent_ID"], dtype=np.int64)[ord_r]
                        != np.asarray(cand_init["parent_ID"], dtype=np.int64)[ord_c]
                    )
                )
                ene_ulp = _max_float64_ulp_diff(
                    np.asarray(ref_init["emission_energy"], dtype=np.float64)[ord_r],
                    np.asarray(cand_init["emission_energy"], dtype=np.float64)[ord_c],
                )
                time_ulp = _max_float64_ulp_diff(
                    np.asarray(ref_init["emission_time"], dtype=np.float64)[ord_r],
                    np.asarray(cand_init["emission_time"], dtype=np.float64)[ord_c],
                )
                pos_ulp = _max_float64_ulp_diff(
                    np.asarray(ref_init["emission_position"], dtype=np.float64)[ord_r],
                    np.asarray(cand_init["emission_position"], dtype=np.float64)[ord_c],
                )
                max_ulp = max(max_ulp, ene_ulp, time_ulp, pos_ulp)

    inter_mismatches = 0
    all_groups = set(ref_snap["interactions"].keys()) | set(cand_snap["interactions"].keys())
    for grp_name in sorted(all_groups):
        ref_grp = ref_snap["interactions"].get(grp_name)
        cand_grp = cand_snap["interactions"].get(grp_name)
        if ref_grp is None:
            cand_len = int(cand_grp["particle_ID"].size) if cand_grp is not None else 0
            inter_mismatches += cand_len
            continue
        grp_mis, grp_ulp = _compare_interaction_group_canonical(
            oracle_pids=np.asarray(ref_grp["particle_ID"], dtype=np.int64),
            oracle_vol_ids=np.asarray(ref_grp["volume_id"], dtype=np.uint32),
            oracle_proc_codes=np.asarray(ref_grp["process_code"], dtype=np.uint8),
            oracle_edep=np.asarray(ref_grp["energy_deposit"], dtype=np.float64),
            oracle_pos=np.asarray(ref_grp["global_position"], dtype=np.float64),
            assembler_group=cand_grp,
        )
        inter_mismatches += grp_mis
        max_ulp = max(max_ulp, grp_ulp)

    return id_mismatches, inter_mismatches, max_ulp


def _run_block_8_2_and_8_3_genealogy_and_pipeline(
    quick: bool,
) -> tuple[GenealogyOracleParityMetrics, PipelineInvarianceMetrics]:
    """Выполняет Блоки 8.2 и 8.3: графовый оракул-паритет 4 поколений и инвариантность конвейера HDF5."""
    num_primaries = 20_000 if quick else 75_000
    oracle_seed = 20260802
    cutoff_energy = Float(0.5 * units.keV)

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        assembler_h5 = tmp_dir / "block82_assembler.h5"
        direct_h5 = tmp_dir / "block82_direct.h5"

        # 1. Прогон HistoryAssemblerHandler при жестком микро-дроблении (batch=64, buffer=256, chunk=8192)
        world_a, det1_a, det2_a, det1_id, det2_id = _build_four_generation_heterogeneous_scene(
            source_activity=float(num_primaries),
        )
        assembler_handler = HistoryAssemblerHandler(
            sensitive_volumes=[det1_a, det2_a],
            save_initial_states=True,
            floating_point_precision="float64",
            buffer_size=8192,
        )
        sim_assembler = SimulationManager(
            scene=world_a,
            propagator=_get_exp08_propagator(),
            stop_time=None,
            particles_number=num_primaries,
            batch_capacity=64,
            buffer_capacity=256,
            min_energy=cutoff_energy,
            seed=oracle_seed,
            consumed_chunk_types=assembler_handler.consumed_chunk_types,
            enable_atomic_relaxation=True,
            photon_production_cut=cutoff_energy,
        )
        dm_assembler = DataManager(
            filename=assembler_h5,
            handlers=[assembler_handler],
            queue=sim_assembler.queue,
            swmr=False,
        )
        dm_assembler.start()
        sim_assembler.start()
        sim_assembler.join()
        dm_assembler.join()

        residual_after_finalize = (
            assembler_handler.tracked_particles_count
            + assembler_handler.retained_initial_chunks_count
            + assembler_handler.retained_interaction_chunks_count
        )

        # 2. Эталонный прогон DirectStreamHandler + RecordingTelemetryHandler при том же seed и буферах
        world_d, _, _, _, _ = _build_four_generation_heterogeneous_scene(
            source_activity=float(num_primaries),
        )
        direct_handler = DirectStreamHandler(
            floating_point_precision="float64",
            buffer_size=8192,
        )
        raw_recorder = RecordingTelemetryHandler()
        combined_chunks = direct_handler.consumed_chunk_types | raw_recorder.consumed_chunk_types
        sim_direct = SimulationManager(
            scene=world_d,
            propagator=_get_exp08_propagator(),
            stop_time=None,
            particles_number=num_primaries,
            batch_capacity=64,
            buffer_capacity=256,
            min_energy=cutoff_energy,
            seed=oracle_seed,
            consumed_chunk_types=combined_chunks,
            enable_atomic_relaxation=True,
            photon_production_cut=cutoff_energy,
        )
        dm_direct = DataManager(
            filename=direct_h5,
            handlers=[direct_handler, raw_recorder],
            queue=sim_direct.queue,
            swmr=False,
        )
        dm_direct.start()
        sim_direct.start()
        sim_direct.join()
        dm_direct.join()

        raw_init, raw_inter, _, raw_esc = raw_recorder.unpack_all()
        sec_total_count = int(np.sum(raw_init["parent_ID"].astype(np.int64) >= 0))
        energy_audit_direct, _ = audit_manager_telemetry_energy_balance(
            initial_states=raw_init,
            interactions=raw_inter,
            escaped_particles=raw_esc,
            total_activations_recorded=sec_total_count,
            total_secondary_emitted_count=sec_total_count,
            min_energy=float(cutoff_energy),
            stopped_by_time=False,
        )

        # 3. Независимый постфактум графовый оракул по полному дампу DirectStreamHandler
        direct_snap = _read_hdf5_assembler_snapshot(direct_h5)
        assembler_snap = _read_hdf5_assembler_snapshot(assembler_h5)

        dir_init = direct_snap["initial_states"]
        dir_inter = direct_snap["interactions"].get("All_Volumes")
        if dir_init is None or dir_inter is None:
            raise RuntimeError("Эталонный дамп DirectStreamHandler пуст в Блоке 8.2.")

        all_pids = np.asarray(dir_init["particle_ID"], dtype=np.int64)
        all_parents = np.asarray(dir_init["parent_ID"], dtype=np.int64)
        all_roots = resolve_compact_family_roots(all_pids, all_parents)
        all_depths = _compute_generation_depths(all_pids, all_parents)

        sort_all = np.argsort(all_pids)
        sorted_all_pids = all_pids[sort_all]
        sorted_all_roots = all_roots[sort_all]

        inter_pids_all = np.asarray(dir_inter["particle_ID"], dtype=np.int64)
        inter_vols_all = np.asarray(dir_inter["volume_id"], dtype=np.uint32)
        inter_procs_all = np.asarray(dir_inter["process_code"], dtype=np.uint8)
        inter_edep_all = np.asarray(dir_inter["energy_deposit"], dtype=np.float64)
        inter_pos_all = np.asarray(dir_inter["global_position"], dtype=np.float64)

        hit_det_mask = (inter_vols_all == det1_id) | (inter_vols_all == det2_id)
        det_hit_pids = np.unique(inter_pids_all[hit_det_mask])
        loc_hit = np.searchsorted(sorted_all_pids, det_hit_pids)
        qualified_roots = np.unique(sorted_all_roots[loc_hit])

        total_primary_families = int(np.sum(all_parents == -1))
        qualified_families_count = int(qualified_roots.size)
        background_fraction = 1.0 - (float(qualified_families_count) / float(max(total_primary_families, 1)))

        qual_particle_mask = np.isin(all_roots, qualified_roots)
        oracle_pids = all_pids[qual_particle_mask]
        oracle_parents = all_parents[qual_particle_mask]
        oracle_depths = all_depths[qual_particle_mask]
        oracle_energies = np.asarray(dir_init["emission_energy"], dtype=np.float64)[qual_particle_mask]
        oracle_times = np.asarray(dir_init["emission_time"], dtype=np.float64)[qual_particle_mask]

        assem_init = assembler_snap["initial_states"]
        if assem_init is None:
            raise RuntimeError("Таблица initial_states в HistoryAssemblerHandler отсутствует.")
        assem_pids = np.asarray(assem_init["particle_ID"], dtype=np.int64)
        assem_parents = np.asarray(assem_init["parent_ID"], dtype=np.int64)
        assem_energies = np.asarray(assem_init["emission_energy"], dtype=np.float64)
        assem_times = np.asarray(assem_init["emission_time"], dtype=np.float64)
        assem_depths = _compute_generation_depths(assem_pids, assem_parents)

        oracle_set = set(oracle_pids.tolist())
        assem_set = set(assem_pids.tolist())
        pid_sym_diff = len(oracle_set.symmetric_difference(assem_set))

        # Проверка отсутствия сирот parent_ID в сохраненном лесе
        assem_secondary_parents = assem_parents[assem_parents >= 0]
        orphan_parents = int(np.sum(~np.isin(assem_secondary_parents, assem_pids)))

        # Бесстолкновительно вылетевшие вторичные листья зачетных семей (0 записей в interactions)
        oracle_sec_leaves = oracle_pids[(oracle_parents >= 0) & (~np.isin(oracle_pids, inter_pids_all))]
        missing_escaped_leaves = int(np.sum(~np.isin(oracle_sec_leaves, assem_pids)))
        saved_escaped_leaves = int(oracle_sec_leaves.size) - missing_escaped_leaves

        # Поколения 1, 2, 3, >=4
        oracle_gen_counts = [
            int(np.sum(oracle_depths == 1)),
            int(np.sum(oracle_depths == 2)),
            int(np.sum(oracle_depths == 3)),
            int(np.sum(oracle_depths >= 4)),
        ]
        assem_gen_counts = [
            int(np.sum(assem_depths == 1)),
            int(np.sum(assem_depths == 2)),
            int(np.sum(assem_depths == 3)),
            int(np.sum(assem_depths >= 4)),
        ]
        max_gen_depth = int(np.max(assem_depths)) if assem_depths.size > 0 else 0

        # ULP-сверка энергий и времен в initial_states
        if pid_sym_diff == 0 and oracle_pids.size > 0:
            ord_or_init = np.argsort(oracle_pids)
            ord_as_init = np.argsort(assem_pids)
            init_ene_ulp = _max_float64_ulp_diff(oracle_energies[ord_or_init], assem_energies[ord_as_init])
            init_time_ulp = _max_float64_ulp_diff(oracle_times[ord_or_init], assem_times[ord_as_init])
        else:
            init_ene_ulp = 10**6
            init_time_ulp = 10**6

        # Маршрутизация взаимодействий в Detector_1, Detector_2 и World
        qual_inter_mask = np.isin(inter_pids_all, oracle_pids)
        routing_mismatches = 0
        max_inter_ulp = 0
        for grp_label, grp_mask in (
            ("Detector_1", qual_inter_mask & (inter_vols_all == det1_id)),
            ("Detector_2", qual_inter_mask & (inter_vols_all == det2_id)),
            ("World", qual_inter_mask & (inter_vols_all != det1_id) & (inter_vols_all != det2_id)),
        ):
            grp_mis, grp_ulp = _compare_interaction_group_canonical(
                oracle_pids=inter_pids_all[grp_mask],
                oracle_vol_ids=inter_vols_all[grp_mask],
                oracle_proc_codes=inter_procs_all[grp_mask],
                oracle_edep=inter_edep_all[grp_mask],
                oracle_pos=inter_pos_all[grp_mask],
                assembler_group=assembler_snap["interactions"].get(grp_label),
            )
            routing_mismatches += grp_mis
            max_inter_ulp = max(max_inter_ulp, grp_ulp)

        max_energy_ulp = max(init_ene_ulp, max_inter_ulp)
        oracle_parity_passed = (
            background_fraction >= 0.85
            and max_gen_depth >= 4
            and pid_sym_diff == 0
            and orphan_parents == 0
            and missing_escaped_leaves == 0
            and routing_mismatches == 0
            and max_energy_ulp == 0
            and init_time_ulp == 0
            and residual_after_finalize == 0
            and energy_audit_direct.passed
        )

        oracle_metrics = GenealogyOracleParityMetrics(
            total_emitted_primaries=num_primaries,
            background_family_fraction=background_fraction,
            qualified_families_count=qualified_families_count,
            saved_particles_count=int(assem_pids.size),
            max_generation_depth=max_gen_depth,
            oracle_counts_by_generation=oracle_gen_counts,
            assembler_counts_by_generation=assem_gen_counts,
            escaped_uncollided_leaves_saved=saved_escaped_leaves,
            particle_id_set_mismatches=pid_sym_diff,
            orphan_parent_count=orphan_parents,
            missing_escaped_leaves_count=missing_escaped_leaves,
            routing_mismatches_count=routing_mismatches,
            max_energy_ulp_diff=max_energy_ulp,
            max_time_ulp_diff=init_time_ulp,
            tracker_residual_after_finalize=residual_after_finalize,
            direct_stream_energy_balance_rel_error=energy_audit_direct.relative_energy_balance_error,
            passed=oracle_parity_passed,
        )

        # =====================================================================
        # Блок 8.3: Инвариантность чанков, Stateful Resume, save_initial_states=False и совпадения
        # =====================================================================
        # 8.3a: Инвариантность HDF5 к размеру буферов (buffer_capacity=192, buffer_size=4096 vs 16384, 3 МБ)
        # и проверка batch_capacity=64 vs batch_capacity=4096
        small_chunk_h5 = tmp_dir / "block83_small_chunks.h5"
        large_chunk_h5 = tmp_dir / "block83_large_chunks.h5"
        batch4096_h5 = tmp_dir / "block83_batch4096.h5"
        invariance_primaries = 6_000 if quick else 16_000
        inv_seed = 20260803

        def _run_pipeline_case(
            target_h5: Path,
            batch_cap: int,
            buf_cap: int,
            write_buf_size: int,
            save_init: bool = True,
            min_coinc: int = 1,
            min_edep_val: float = 0.0,
        ) -> tuple[HistoryAssemblerHandler, RecordingTelemetryHandler]:
            sc_world, sc_d1, sc_d2, _, _ = _build_four_generation_heterogeneous_scene(
                source_activity=float(invariance_primaries),
            )
            hist_h = HistoryAssemblerHandler(
                sensitive_volumes=[sc_d1, sc_d2],
                save_initial_states=save_init,
                floating_point_precision="float64",
                buffer_size=write_buf_size,
                min_coincidence_detectors=min_coinc,
                min_energy_deposit=min_edep_val,
            )
            rec_h = RecordingTelemetryHandler()
            mgr = SimulationManager(
                scene=sc_world,
                propagator=_get_exp08_propagator(),
                stop_time=None,
                particles_number=invariance_primaries,
                batch_capacity=batch_cap,
                buffer_capacity=buf_cap,
                min_energy=cutoff_energy,
                seed=inv_seed,
                consumed_chunk_types=hist_h.consumed_chunk_types | rec_h.consumed_chunk_types,
                enable_atomic_relaxation=True,
                photon_production_cut=cutoff_energy,
            )
            dm = DataManager(
                filename=target_h5,
                handlers=[hist_h, rec_h],
                queue=mgr.queue,
                swmr=False,
            )
            dm.start()
            mgr.start()
            mgr.join()
            dm.join()
            return hist_h, rec_h

        _, rec_small = _run_pipeline_case(small_chunk_h5, batch_cap=64, buf_cap=192, write_buf_size=4096)
        _run_pipeline_case(large_chunk_h5, batch_cap=64, buf_cap=16384, write_buf_size=3 * 1024 * 1024)
        _, rec_4096 = _run_pipeline_case(batch4096_h5, batch_cap=4096, buf_cap=16384, write_buf_size=3 * 1024 * 1024)

        snap_small = _read_hdf5_assembler_snapshot(small_chunk_h5)
        snap_large = _read_hdf5_assembler_snapshot(large_chunk_h5)
        snap_4096 = _read_hdf5_assembler_snapshot(batch4096_h5)

        chunk_id_mis, chunk_inter_mis, chunk_ulp = _compare_two_assembler_snapshots(snap_small, snap_large)

        init_s64, inter_s64, _, esc_s64 = rec_small.unpack_all()
        sec_s64 = int(np.sum(init_s64["parent_ID"].astype(np.int64) >= 0))
        audit_s64, _ = audit_manager_telemetry_energy_balance(
            init_s64, inter_s64, esc_s64, sec_s64, sec_s64, min_energy=float(cutoff_energy)
        )
        init_b4096, inter_b4096, _, esc_b4096 = rec_4096.unpack_all()
        sec_b4096 = int(np.sum(init_b4096["parent_ID"].astype(np.int64) >= 0))
        audit_b4096, _ = audit_manager_telemetry_energy_balance(
            init_b4096, inter_b4096, esc_b4096, sec_b4096, sec_b4096, min_energy=float(cutoff_energy)
        )

        # Проверка компактного аудита при большом смещении particle_id_start = 10_000_000 (без аллокации max_pid + 1)
        high_offset = np.int64(10_000_000)
        shifted_init = dict(init_s64)
        shifted_init["particle_ID"] = init_s64["particle_ID"].astype(np.int64) + high_offset
        raw_par64 = init_s64["parent_ID"].astype(np.int64)
        shifted_init["parent_ID"] = np.where(raw_par64 >= 0, raw_par64 + high_offset, -1)
        shifted_inter = dict(inter_s64)
        shifted_inter["particle_ID"] = inter_s64["particle_ID"].astype(np.int64) + high_offset
        shifted_esc = dict(esc_s64)
        shifted_esc["particle_ID"] = esc_s64["particle_ID"].astype(np.int64) + high_offset
        audit_high_offset, _ = audit_manager_telemetry_energy_balance(
            shifted_init, shifted_inter, shifted_esc, sec_s64, sec_s64, min_energy=float(cutoff_energy)
        )

        fam_64 = int(np.sum(np.asarray(snap_small["initial_states"]["parent_ID"], dtype=np.int64) == -1))
        fam_4096 = int(np.sum(np.asarray(snap_4096["initial_states"]["parent_ID"], dtype=np.int64) == -1))
        fam_z_64_vs_4096 = abs(float(fam_64 - fam_4096)) / math.sqrt(float(max(fam_64 + fam_4096, 1)))

        # 8.3b: Двухэтапный пуассоновский Stateful Resume [0, T/2] + [T/2, T] через DataManager.inspect_resume_state
        total_time = Float(200_000.0 * units.ns)
        half_time = Float(100_000.0 * units.ns)
        resume_activity = 6.0e6 if quick else 15.0e6
        resume_half_life = float(140_000.0 * units.ns)
        resume_seed = 20260804

        continuous_h5 = tmp_dir / "block83_continuous.h5"
        resumed_h5 = tmp_dir / "block83_resumed.h5"

        # Непрерывный эталон [0, T]
        cont_world, cont_d1, cont_d2, _, _ = _build_four_generation_heterogeneous_scene(
            source_activity=resume_activity,
            half_life_val=resume_half_life,
        )
        cont_handler = HistoryAssemblerHandler(
            sensitive_volumes=[cont_d1, cont_d2],
            save_initial_states=True,
            floating_point_precision="float64",
            buffer_size=8192,
        )
        sim_cont = SimulationManager(
            scene=cont_world,
            propagator=_get_exp08_propagator(),
            start_time=Float(0.0),
            stop_time=total_time,
            particles_number=1,
            batch_capacity=1,
            buffer_capacity=256,
            min_energy=cutoff_energy,
            seed=resume_seed,
            consumed_chunk_types=cont_handler.consumed_chunk_types,
            enable_atomic_relaxation=True,
            photon_production_cut=cutoff_energy,
        )
        dm_cont = DataManager(
            filename=continuous_h5,
            handlers=[cont_handler],
            queue=sim_cont.queue,
            swmr=False,
        )
        dm_cont.start()
        sim_cont.start()
        sim_cont.join()
        dm_cont.join()

        # Этап 1: [0, T/2] с записью чекпоинта в метаданные задачи
        st1_world, st1_d1, st1_d2, _, _ = _build_four_generation_heterogeneous_scene(
            source_activity=resume_activity,
            half_life_val=resume_half_life,
        )
        st1_handler = HistoryAssemblerHandler(
            sensitive_volumes=[st1_d1, st1_d2],
            save_initial_states=True,
            floating_point_precision="float64",
            buffer_size=8192,
        )
        sim_st1 = SimulationManager(
            scene=st1_world,
            propagator=_get_exp08_propagator(),
            start_time=Float(0.0),
            stop_time=half_time,
            particles_number=1,
            batch_capacity=1,
            buffer_capacity=256,
            min_energy=cutoff_energy,
            seed=resume_seed,
            consumed_chunk_types=st1_handler.consumed_chunk_types,
            enable_atomic_relaxation=True,
            photon_production_cut=cutoff_energy,
        )
        dm_st1 = DataManager(
            filename=resumed_h5,
            handlers=[st1_handler],
            queue=sim_st1.queue,
            swmr=False,
            task_id=0,
        )
        dm_st1.start()
        sim_st1.start()
        sim_st1.join()
        dm_st1.join()

        prim_exported = sim_st1.primary_source.export_state()
        if prim_exported is None:
            raise RuntimeError("PrimarySource.export_state() вернул None после завершения Этапа 1.")
        stage1_checkpoint_summary: dict[str, Any] = {
            "seed": resume_seed,
            "actual_start_time": 0.0,
            "actual_stop_time": float(half_time),
            "particle_id_end": int(sim_st1.bank.count_array[0]),
            "rng_state": json_dumps_rng_state(sim_st1.rng.bit_generator.state),
            "t_ref": float(prim_exported["t_ref"]),
            "t_last": float(prim_exported["t_last"]),
            "pending_arrival_time": float(prim_exported["pending_arrival_time"]),
            "batch_capacity": int(sim_st1.batch_capacity),
            "emitted_primaries": int(sim_st1.primary_source.emitted_particles),
        }
        dm_st1.finalize_metadata(status="completed", runtime_summary=stage1_checkpoint_summary)

        # Инспекция чекпоинта через DataManager.inspect_resume_state и запуск Этапа 2: [T/2, T]
        resume_info = DataManager.inspect_resume_state(resumed_h5, batch_capacity=1)
        if resume_info is None:
            raise RuntimeError("DataManager.inspect_resume_state вернул None после завершения Этапа 1.")
        stage2_start_pid = int(resume_info["next_particle_id"])

        st2_world, st2_d1, st2_d2, _, _ = _build_four_generation_heterogeneous_scene(
            source_activity=resume_activity,
            half_life_val=resume_half_life,
        )
        st2_handler = HistoryAssemblerHandler(
            sensitive_volumes=[st2_d1, st2_d2],
            save_initial_states=True,
            floating_point_precision="float64",
            buffer_size=8192,
        )
        sim_st2 = SimulationManager(
            scene=st2_world,
            propagator=_get_exp08_propagator(),
            start_time=half_time,
            stop_time=total_time,
            particles_number=1,
            batch_capacity=1,
            buffer_capacity=256,
            min_energy=cutoff_energy,
            seed=999999,
            consumed_chunk_types=st2_handler.consumed_chunk_types,
            resume_state=resume_info,
            enable_atomic_relaxation=True,
            photon_production_cut=cutoff_energy,
        )
        dm_st2 = DataManager(
            filename=resumed_h5,
            handlers=[st2_handler],
            queue=sim_st2.queue,
            swmr=False,
            task_id=resume_info["next_task_id"],
        )
        dm_st2.start()
        sim_st2.start()
        sim_st2.join()
        dm_st2.join()

        snap_cont = _read_hdf5_assembler_snapshot(continuous_h5)
        snap_resumed = _read_hdf5_assembler_snapshot(resumed_h5)
        resume_id_mis, resume_inter_mis, resume_ulp = _compare_two_assembler_snapshots(
            snap_cont, snap_resumed
        )

        # 8.3c: Режим save_initial_states=False
        no_init_h5 = tmp_dir / "block83_no_init.h5"
        no_init_handler, _ = _run_pipeline_case(
            no_init_h5,
            batch_cap=64,
            buf_cap=192,
            write_buf_size=4096,
            save_init=False,
        )
        snap_no_init = _read_hdf5_assembler_snapshot(no_init_h5)
        _, no_init_inter_mis, no_init_ulp = _compare_two_assembler_snapshots(
            snap_small,
            snap_no_init,
            compare_initial_states=False,
        )
        if snap_no_init["initial_states"] is not None:
            no_init_inter_mis += 1
        no_init_retained = no_init_handler.retained_initial_chunks_count

        # 8.3d: Фильтр совпадений min_coincidence_detectors=2, min_energy_deposit=0.050 + отсев Рэлея (dE == 0)
        coinc_h5 = tmp_dir / "block83_coincidence.h5"
        coinc_threshold = 0.050
        _run_pipeline_case(
            coinc_h5,
            batch_cap=64,
            buf_cap=256,
            write_buf_size=4096,
            save_init=True,
            min_coinc=2,
            min_edep_val=coinc_threshold,
        )
        snap_coinc = _read_hdf5_assembler_snapshot(coinc_h5)

        # Оракул совпадений по сырой телеметрии rec_small (тот же inv_seed и batch_cap=64)
        s64_pids = init_s64["particle_ID"].astype(np.int64)
        s64_pars = init_s64["parent_ID"].astype(np.int64)
        s64_roots = resolve_compact_family_roots(s64_pids, s64_pars)
        ord_s64 = np.argsort(s64_pids)
        sorted_s64_pids = s64_pids[ord_s64]
        sorted_s64_roots = s64_roots[ord_s64]

        inter_s64_pids = inter_s64["particle_ID"].astype(np.int64)
        inter_s64_vols = inter_s64["volume_id"].astype(np.int64)
        inter_s64_edep = inter_s64["energy_deposit"].astype(np.float64)
        loc_inter_s64 = np.searchsorted(sorted_s64_pids, inter_s64_pids)
        inter_s64_roots = sorted_s64_roots[loc_inter_s64]

        positive_d1 = (inter_s64_vols == det1_id) & (inter_s64_edep > 0.0)
        positive_d2 = (inter_s64_vols == det2_id) & (inter_s64_edep > 0.0)
        roots_d1 = set(inter_s64_roots[positive_d1].tolist())
        roots_d2 = set(inter_s64_roots[positive_d2].tolist())
        both_det_roots = roots_d1 & roots_d2

        target_hit_mask = positive_d1 | positive_d2
        oracle_coinc_roots: set[int] = set()
        if both_det_roots and np.any(target_hit_mask):
            uniq_r, inv_r = np.unique(inter_s64_roots[target_hit_mask], return_inverse=True)
            sum_edep_by_r = np.bincount(inv_r, weights=inter_s64_edep[target_hit_mask])
            for r_val, r_edep in zip(uniq_r.tolist(), sum_edep_by_r.tolist()):
                if r_val in both_det_roots and r_edep >= coinc_threshold - 1e-15:
                    oracle_coinc_roots.add(int(r_val))

        expected_coinc_pids = set(s64_pids[np.isin(s64_roots, list(oracle_coinc_roots))].tolist())
        saved_coinc_init = snap_coinc["initial_states"]
        actual_coinc_pids = (
            set(np.asarray(saved_coinc_init["particle_ID"], dtype=np.int64).tolist())
            if saved_coinc_init is not None
            else set()
        )
        coinc_mismatches = len(expected_coinc_pids.symmetric_difference(actual_coinc_pids))
        coinc_families_saved = len(oracle_coinc_roots)

        # Целевая детерминированная проверка строгого отсева упругого рассеяния Рэлея (energy_deposit == 0.0)
        rayleigh_h5 = tmp_dir / "block83_rayleigh_guard.h5"
        ray_world, ray_d1, ray_d2, ray_d1_id, ray_d2_id = _build_four_generation_heterogeneous_scene(
            source_activity=10.0,
        )
        ray_handler = HistoryAssemblerHandler(
            sensitive_volumes=[ray_d1, ray_d2],
            save_initial_states=True,
            floating_point_precision="float64",
            min_coincidence_detectors=2,
            min_energy_deposit=0.050,
        )
        dm_ray = DataManager(filename=rayleigh_h5, handlers=[ray_handler], swmr=False)
        dm_ray.initialize_metadata()
        # Семья 500: Рэлей (dE = 0.0) в Detector_1 + фотоэффект (dE = 0.1405) в Detector_2 -> НЕ совпадение!
        # Семья 600: Комптон (dE = 0.030) в Detector_1 + фотоэффект (dE = 0.1105) в Detector_2 -> совпадение!
        ray_handler.process_chunk({
            "type": ChunkType.INITIAL_STATES,
            "data": {
                "particle_ID": np.array([500, 600], dtype=ID),
                "parent_ID": np.array([-1, -1], dtype=ID),
                "emission_time": np.array([1.0, 2.0], dtype=np.float64),
                "emission_energy": np.array([0.1405, 0.1405], dtype=np.float64),
                "pos_x": np.zeros(2, dtype=np.float64),
                "pos_y": np.zeros(2, dtype=np.float64),
                "pos_z": np.zeros(2, dtype=np.float64),
                "dir_x": np.zeros(2, dtype=np.float64),
                "dir_y": np.zeros(2, dtype=np.float64),
                "dir_z": np.ones(2, dtype=np.float64),
            },
        })
        ray_handler.process_chunk({
            "type": ChunkType.INTERACTIONS,
            "data": {
                "particle_ID": np.array([500, 500, 600, 600], dtype=ID),
                "volume_id": np.array([ray_d1_id, ray_d2_id, ray_d1_id, ray_d2_id], dtype=np.uint32),
                "pos_x": np.zeros(4, dtype=np.float64),
                "pos_y": np.zeros(4, dtype=np.float64),
                "pos_z": np.zeros(4, dtype=np.float64),
                "dir_x": np.zeros(4, dtype=np.float64),
                "dir_y": np.zeros(4, dtype=np.float64),
                "dir_z": np.ones(4, dtype=np.float64),
                "energy_deposit": np.array([0.0, 0.1405, 0.030, 0.1105], dtype=np.float64),
                "process_id": np.array([2, 0, 1, 0], dtype=np.uint8),
                "scattering_theta": np.zeros(4, dtype=np.float64),
                "scattering_phi": np.zeros(4, dtype=np.float64),
                "material_id": np.zeros(4, dtype=np.uint32),
                "Z": np.full(4, 53, dtype=np.int8),
                "species": np.zeros(4, dtype=np.uint8),
                "distance_traveled": np.ones(4, dtype=np.float64),
            },
        })
        ray_handler.process_chunk({
            "type": ChunkType.DEAD_PARTICLES,
            "data": np.array([500, 600], dtype=ID),
        })
        ray_handler.finalize()
        snap_ray = _read_hdf5_assembler_snapshot(rayleigh_h5)
        ray_saved_pids = (
            set(np.asarray(snap_ray["initial_states"]["particle_ID"], dtype=np.int64).tolist())
            if snap_ray["initial_states"] is not None
            else set()
        )
        rayleigh_false_positives = (1 if 500 in ray_saved_pids else 0) + (0 if 600 in ray_saved_pids else 1)

        pipeline_passed = (
            chunk_id_mis == 0
            and chunk_inter_mis == 0
            and chunk_ulp == 0
            and fam_z_64_vs_4096 <= 3.5
            and audit_s64.passed
            and audit_b4096.passed
            and audit_high_offset.passed
            and stage2_start_pid > 0
            and resume_id_mis == 0
            and resume_inter_mis == 0
            and resume_ulp == 0
            and no_init_inter_mis == 0
            and no_init_ulp == 0
            and no_init_retained == 0
            and coinc_mismatches == 0
            and coinc_families_saved > 0
            and rayleigh_false_positives == 0
        )

        pipeline_metrics = PipelineInvarianceMetrics(
            chunk_split_id_mismatches=chunk_id_mis,
            chunk_split_interaction_mismatches=chunk_inter_mis,
            chunk_split_max_ulp_diff=chunk_ulp,
            batch_64_vs_4096_family_z_score=fam_z_64_vs_4096,
            batch_64_energy_balance_passed=audit_s64.passed,
            batch_4096_energy_balance_passed=audit_b4096.passed,
            resume_stage2_start_pid=stage2_start_pid,
            resume_id_mismatches=resume_id_mis,
            resume_interaction_mismatches=resume_inter_mis,
            resume_max_ulp_diff=resume_ulp,
            high_offset_compact_audit_passed=audit_high_offset.passed,
            no_init_states_interaction_mismatches=no_init_inter_mis,
            no_init_states_retained_init_chunks=no_init_retained,
            coincidence_oracle_mismatches=coinc_mismatches,
            coincidence_families_saved=coinc_families_saved,
            rayleigh_zero_edep_false_positives=rayleigh_false_positives,
            passed=pipeline_passed,
        )

    return oracle_metrics, pipeline_metrics


def json_dumps_rng_state(rng_state: Mapping[str, Any]) -> str:
    """Сериализует словарь состояния BitGenerator NumPy в JSON-строку чекпоинта DataManager."""

    def _convert(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, Mapping):
            return {str(key): _convert(val) for key, val in obj.items()}
        return obj

    return json.dumps(_convert(rng_state))


def _run_lehr_crystal_assembler_simulation(
    implementation_kind: CollimatorImplementationKind,
    incident_energy: float,
    num_histories: int,
    seed: int,
    h5_path: Path,
) -> tuple[dict[str, Any], int, set[int]]:
    """Запускает сцену источник -> коллиматор LEHR -> Al окно -> кристалл NaI(Tl) с HistoryAssemblerHandler."""
    preset = GE_COLLIMATOR_PRESETS["LEHR"]
    mat_db = database_setting.material_database
    air_mat = mat_db["Air, Dry (near sea level)"]
    lead_mat = mat_db[preset.material_name]
    al_mat = mat_db["Al"]
    nai_mat = mat_db["Sodium Iodide"]

    field_x, field_y, coll_z = preset.size
    window_z = 2.0
    crystal_z = 9.5
    source_dist = 100.0

    world = Volume(
        geometry=Box(Float(float(field_x) + 40.0), Float(float(field_y) + 40.0), Float(320.0)),
        material=air_mat,
        name="LehrWorld",
    )

    collimator_node: ParametricParallelCollimator | DirectParallelCollimator
    if implementation_kind == "parametric":
        collimator_node = ParametricParallelCollimator(
            size=preset.size,
            hole_diameter=preset.hole_diameter,
            septa=preset.septa,
            material=lead_mat,
            hole_shape=preset.hole_shape,
            name="LEHR_Parametric",
        )
    else:
        collimator_node = DirectParallelCollimator(
            size=preset.size,
            hole_diameter=preset.hole_diameter,
            septa=preset.septa,
            material=lead_mat,
            hole_material=air_mat,
            hole_shape=preset.hole_shape,
            name="LEHR_Direct",
        )
    collimator_node.translate(z=Float(0.5 * float(coll_z)))
    world.add_child(collimator_node)

    al_window = Volume(
        geometry=Box(field_x, field_y, Float(window_z)),
        material=al_mat,
        name="AlWindow",
    )
    al_window.translate(z=Float(float(coll_z) + 0.5 * window_z))
    world.add_child(al_window)

    crystal_vol = Volume(
        geometry=Box(field_x, field_y, Float(crystal_z)),
        material=nai_mat,
        name="NaICrystal",
    )
    crystal_vol.translate(z=Float(float(coll_z) + window_z + 0.5 * crystal_z))
    world.add_child(crystal_vol)

    source_node = Source.from_point(
        activity=Float(float(num_histories) * units.Bq),
        energy=Float(incident_energy),
        max_polar_angle=Float(0.20 * units.rad),
        cell_jitter=(preset.pitch_x, preset.pitch_y),
        half_life=Float(np.inf),
        name="LehrPointSource",
    )
    source_node.translate(z=Float(-source_dist))
    world.add_child(source_node)

    flat_scene = FlattenedScene(world)
    crystal_vol_id = -1
    collimator_vol_ids: set[int] = set()
    for vol_idx, (vol_obj, _, _) in enumerate(flat_scene.flat_list):
        if vol_obj is crystal_vol:
            crystal_vol_id = vol_idx
        elif vol_obj is collimator_node or vol_obj.parent is collimator_node:
            collimator_vol_ids.add(vol_idx)

    assembler = HistoryAssemblerHandler(
        sensitive_volumes=[crystal_vol],
        save_initial_states=True,
        floating_point_precision="float64",
    )
    batch_cap = min(num_histories, 100_000)
    sim_mgr = SimulationManager(
        scene=world,
        propagator=ParticlePropagator(rng=np.random.default_rng(0)),
        stop_time=None,
        particles_number=num_histories,
        batch_capacity=batch_cap,
        buffer_capacity=max(batch_cap * 2, 65_536),
        min_energy=Float(1.0 * units.keV),
        seed=seed,
        consumed_chunk_types=assembler.consumed_chunk_types,
        enable_atomic_relaxation=True,
        photon_production_cut=Float(1.0 * units.keV),
    )
    dm = DataManager(
        filename=h5_path,
        handlers=[assembler],
        queue=sim_mgr.queue,
        swmr=False,
    )
    dm.start()
    sim_mgr.start()
    sim_mgr.join()
    dm.join()

    return _read_hdf5_assembler_snapshot(h5_path), crystal_vol_id, collimator_vol_ids


def _decompose_lehr_crystal_spectrum(
    snapshot: dict[str, Any],
    collimator_vol_ids: set[int],
    energy_edges: NDArray[np.float64],
) -> dict[str, Any]:
    """Разлагает спектр кристалла NaI(Tl) по родословным на 4 физические компоненты и считает почастичный спектр."""
    num_bins = energy_edges.size - 1
    zeros_hist = np.zeros(num_bins, dtype=np.float64)
    init_tbl = snapshot["initial_states"]
    cryst_tbl = snapshot["interactions"].get("NaICrystal")
    world_tbl = snapshot["interactions"].get("LehrWorld")

    if init_tbl is None or cryst_tbl is None or cryst_tbl["particle_ID"].size == 0:
        return {
            "family_total": zeros_hist.copy(),
            "per_particle": zeros_hist.copy(),
            "comp_primary": zeros_hist.copy(),
            "comp_scatter": zeros_hist.copy(),
            "comp_pb_fluor": zeros_hist.copy(),
            "comp_double_escape": zeros_hist.copy(),
            "num_families": 0,
            "photopeak_family": 0,
            "photopeak_particle": 0,
            "septal_fluor_count": 0,
            "scatter_count": 0,
            "double_escape_count": 0,
            "pb_k_sec_count": 0,
            "pb_l_sec_count": 0,
        }

    init_pids = np.asarray(init_tbl["particle_ID"], dtype=np.int64)
    init_pars = np.asarray(init_tbl["parent_ID"], dtype=np.int64)
    init_ene = np.asarray(init_tbl["emission_energy"], dtype=np.float64)
    init_pos = np.asarray(init_tbl["emission_position"], dtype=np.float64)
    init_roots = resolve_compact_family_roots(init_pids, init_pars)

    ord_init = np.argsort(init_pids)
    sorted_pids = init_pids[ord_init]
    sorted_pars = init_pars[ord_init]
    sorted_ene = init_ene[ord_init]
    sorted_pos_z = init_pos[ord_init, 2]
    sorted_roots = init_roots[ord_init]
    num_init = int(sorted_pids.size)

    # Вторичные фотоны, рожденные внутри коллиматора LEHR (0 <= z <= thickness = 35 мм)
    born_in_collimator = (sorted_pars >= 0) & (sorted_pos_z >= -0.1) & (sorted_pos_z <= 35.5)
    pb_k_sec_count = int(
        np.sum(born_in_collimator & (sorted_ene >= 0.070) & (sorted_ene <= 0.088))
    )
    pb_l_sec_count = int(
        np.sum(born_in_collimator & (sorted_ene >= 0.009) & (sorted_ene <= 0.0165))
    )

    identity_slots = np.arange(num_init, dtype=np.int64)
    par_found = np.searchsorted(sorted_pids, sorted_pars)
    par_clipped = np.clip(par_found, 0, max(num_init - 1, 0))
    valid_par = (sorted_pars >= 0) & (sorted_pids[par_clipped] == sorted_pars)
    parent_slots = np.where(valid_par, par_clipped, identity_slots)

    from_septal_pb = born_in_collimator.copy()
    ancestor_slots = parent_slots.copy()
    for _ in range(64):
        prop_pb = from_septal_pb | from_septal_pb[ancestor_slots]
        next_ancestors = ancestor_slots[ancestor_slots]
        if np.array_equal(prop_pb, from_septal_pb) and np.array_equal(next_ancestors, ancestor_slots):
            break
        from_septal_pb = prop_pb
        ancestor_slots = next_ancestors

    # Рассеяние в коллиматоре из группы фоновых предков interactions/LehrWorld
    coll_scatter_roots: set[int] = set()
    if world_tbl is not None and world_tbl["particle_ID"].size > 0:
        w_pids = np.asarray(world_tbl["particle_ID"], dtype=np.int64)
        w_vols = np.asarray(world_tbl["volume_id"], dtype=np.int64)
        w_procs = np.asarray(world_tbl["process_code"], dtype=np.uint8)
        coll_vol_arr = np.array(sorted(collimator_vol_ids), dtype=np.int64)
        scat_in_coll = np.isin(w_vols, coll_vol_arr) & (w_procs != 0)
        if np.any(scat_in_coll):
            scat_pids = np.unique(w_pids[scat_in_coll])
            loc_w = np.searchsorted(sorted_pids, scat_pids)
            coll_scatter_roots = set(sorted_roots[np.clip(loc_w, 0, num_init - 1)].tolist())

    cryst_pids = np.asarray(cryst_tbl["particle_ID"], dtype=np.int64)
    cryst_edep = np.asarray(cryst_tbl["energy_deposit"], dtype=np.float64)

    # 1. Почастичная сборка (искаженная: разрывает фотоэлектрон и перепоглощенный I K_alpha)
    uniq_part, inv_part = np.unique(cryst_pids, return_inverse=True)
    part_edep = np.bincount(inv_part, weights=cryst_edep)
    part_edep_pos = part_edep[part_edep > 1e-9]
    hist_per_particle, _ = np.histogram(part_edep_pos, bins=energy_edges)

    # 2. Честная посемейная сборка по root_id
    loc_c = np.searchsorted(sorted_pids, cryst_pids)
    cryst_roots = sorted_roots[loc_c]
    cryst_from_pb = from_septal_pb[loc_c]

    uniq_roots, inv_roots = np.unique(cryst_roots, return_inverse=True)
    fam_edep = np.bincount(inv_roots, weights=cryst_edep)
    pb_hits = np.bincount(inv_roots, weights=(cryst_from_pb & (cryst_edep > 0.0)).astype(np.int64))

    pos_fam_mask = fam_edep > 1e-9
    uniq_roots = uniq_roots[pos_fam_mask]
    fam_edep = fam_edep[pos_fam_mask]
    is_pb_fluor_fam = pb_hits[pos_fam_mask] > 0
    is_coll_scat_fam = np.isin(uniq_roots, list(coll_scatter_roots)) & (~is_pb_fluor_fam)
    is_primary_fam = (~is_pb_fluor_fam) & (~is_coll_scat_fam)

    # Выделение 3-поколенного каскада: Pb K_alpha/beta -> фотоэффект в NaI -> вылет I K_alpha/beta (~41–59 кэВ)
    # В таких семьях есть потомок I K_alpha/beta (27–33.5 кэВ), рожденный в кристалле (z > 37 мм),
    # и суммарное энерговыделение в кристалле лежит в окне вылета [40, 60] кэВ.
    iodine_k_in_cryst = (sorted_pars >= 0) & (sorted_pos_z > 36.5) & (sorted_ene >= 0.027) & (sorted_ene <= 0.0335)
    roots_with_iodine_k = set(sorted_roots[iodine_k_in_cryst].tolist())
    has_iodine_k_branch = np.isin(uniq_roots, list(roots_with_iodine_k))
    is_double_cascade_escape = is_pb_fluor_fam & has_iodine_k_branch & (fam_edep >= 0.040) & (fam_edep <= 0.061)
    is_pb_fluor_main = is_pb_fluor_fam & (~is_double_cascade_escape)

    hist_family_total, _ = np.histogram(fam_edep, bins=energy_edges)
    hist_comp_primary, _ = np.histogram(fam_edep[is_primary_fam], bins=energy_edges)
    hist_comp_scatter, _ = np.histogram(fam_edep[is_coll_scat_fam], bins=energy_edges)
    hist_comp_pb_fluor, _ = np.histogram(fam_edep[is_pb_fluor_main], bins=energy_edges)
    hist_comp_double_esc, _ = np.histogram(fam_edep[is_double_cascade_escape], bins=energy_edges)

    photopeak_fam = int(np.sum((fam_edep >= 0.139) & (fam_edep <= 0.142)))
    photopeak_part = int(np.sum((part_edep_pos >= 0.139) & (part_edep_pos <= 0.142)))

    return {
        "family_total": hist_family_total.astype(np.float64),
        "per_particle": hist_per_particle.astype(np.float64),
        "comp_primary": hist_comp_primary.astype(np.float64),
        "comp_scatter": hist_comp_scatter.astype(np.float64),
        "comp_pb_fluor": hist_comp_pb_fluor.astype(np.float64),
        "comp_double_escape": hist_comp_double_esc.astype(np.float64),
        "num_families": int(uniq_roots.size),
        "photopeak_family": photopeak_fam,
        "photopeak_particle": photopeak_part,
        "septal_fluor_count": int(np.sum(is_pb_fluor_fam)),
        "scatter_count": int(np.sum(is_coll_scat_fam)),
        "double_escape_count": int(np.sum(is_double_cascade_escape)),
        "pb_k_sec_count": pb_k_sec_count,
        "pb_l_sec_count": pb_l_sec_count,
    }


def _run_block_8_4_septal_fluorescence_crosstalk(
    quick: bool,
) -> tuple[SeptalFluorescenceCrosstalkMetrics, dict[str, NDArray[np.float64]]]:
    """Выполняет Блок 8.4: септальная флуоресценция коллиматора LEHR в кристалле NaI(Tl)."""
    preset = GE_COLLIMATOR_PRESETS["LEHR"]
    subthreshold_histories = 80_000 if quick else 250_000
    tc99m_histories = 150_000 if quick else 600_000
    exit_plane_histories = 120_000 if quick else 400_000

    energy_edges = np.linspace(0.005, 0.155, 151, dtype=np.float64)
    energy_centers = 0.5 * (energy_edges[:-1] + energy_edges[1:])

    # 1. Изолированный коллиматор LEHR с включенной релаксацией -> проверка SEPTAL_FLUORESCENCE на выходном торце
    exit_direct = run_collimator_simulation(
        preset=preset,
        implementation_kind="direct",
        source_distance=Float(100.0 * units.mm),
        energy=Float(0.1405 * units.MeV),
        particles_number=exit_plane_histories,
        max_polar_angle=Float(0.20 * units.rad),
        cell_averaging=True,
        seed=20260840,
        enable_atomic_relaxation=True,
        photon_production_cut=Float(1.0 * units.keV),
    )
    exit_param = run_collimator_simulation(
        preset=preset,
        implementation_kind="parametric",
        source_distance=Float(100.0 * units.mm),
        energy=Float(0.1405 * units.MeV),
        particles_number=exit_plane_histories,
        max_polar_angle=Float(0.20 * units.rad),
        cell_averaging=True,
        seed=20260841,
        enable_atomic_relaxation=True,
        photon_production_cut=Float(1.0 * units.keV),
    )
    exit_sf_direct = int(np.sum(exit_direct.photons.mask_for(PhotonComponent.SEPTAL_FLUORESCENCE)))
    exit_sf_param = int(np.sum(exit_param.photons.mask_for(PhotonComponent.SEPTAL_FLUORESCENCE)))
    exit_sf_z = abs(float(exit_sf_direct - exit_sf_param)) / math.sqrt(
        float(max(exit_sf_direct + exit_sf_param, 1))
    )

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)

        # 2. Пороговый прогон ниже K-края свинца (80 кэВ < 88.005 кэВ)
        sub_snap, _, sub_coll_ids = _run_lehr_crystal_assembler_simulation(
            implementation_kind="direct",
            incident_energy=float(80.0 * units.keV),
            num_histories=subthreshold_histories,
            seed=20260842,
            h5_path=tmp_dir / "lehr_80kev.h5",
        )
        sub_decomp = _decompose_lehr_crystal_spectrum(sub_snap, sub_coll_ids, energy_edges)

        # 3. Основной прогон Tc-99m (140.5 кэВ): Direct vs Parametric с HistoryAssemblerHandler
        dir_snap, _, dir_coll_ids = _run_lehr_crystal_assembler_simulation(
            implementation_kind="direct",
            incident_energy=float(140.5 * units.keV),
            num_histories=tc99m_histories,
            seed=20260843,
            h5_path=tmp_dir / "lehr_140kev_direct.h5",
        )
        param_snap, _, param_coll_ids = _run_lehr_crystal_assembler_simulation(
            implementation_kind="parametric",
            incident_energy=float(140.5 * units.keV),
            num_histories=tc99m_histories,
            seed=20260844,
            h5_path=tmp_dir / "lehr_140kev_parametric.h5",
        )

    dir_dec = _decompose_lehr_crystal_spectrum(dir_snap, dir_coll_ids, energy_edges)
    param_dec = _decompose_lehr_crystal_spectrum(param_snap, param_coll_ids, energy_edges)

    fam_total_count = max(int(dir_dec["num_families"]), 1)
    prim_count = int(dir_dec["num_families"]) - int(dir_dec["septal_fluor_count"]) - int(dir_dec["scatter_count"])
    prim_frac = float(prim_count) / float(fam_total_count)
    scat_frac = float(dir_dec["scatter_count"]) / float(fam_total_count)
    pb_fluor_frac = float(dir_dec["septal_fluor_count"]) / float(fam_total_count)
    double_esc_count = int(dir_dec["double_escape_count"])

    recovery_ratio = float(dir_dec["photopeak_family"]) / float(max(int(dir_dec["photopeak_particle"]), 1))

    def _poisson_z(count_a: int, count_b: int) -> float:
        return abs(float(count_a - count_b)) / math.sqrt(float(max(count_a + count_b, 1)))

    peak_z = _poisson_z(int(dir_dec["photopeak_family"]), int(param_dec["photopeak_family"]))
    fluor_z = _poisson_z(int(dir_dec["septal_fluor_count"]), int(param_dec["septal_fluor_count"]))
    scat_z = _poisson_z(int(dir_dec["scatter_count"]), int(param_dec["scatter_count"]))

    passed_8_4 = (
        int(sub_decomp["pb_k_sec_count"]) == 0
        and exit_sf_direct > 0
        and exit_sf_z <= 3.2
        and int(dir_dec["septal_fluor_count"]) > 0
        and recovery_ratio > 1.25
        and peak_z <= 3.0
        and fluor_z <= 3.0
        and scat_z <= 3.0
    )

    metrics = SeptalFluorescenceCrosstalkMetrics(
        subthreshold_incident_energy=float(80.0 * units.keV),
        subthreshold_pb_k_photons_count=int(sub_decomp["pb_k_sec_count"]),
        subthreshold_pb_l_photons_count=int(sub_decomp["pb_l_sec_count"]),
        tc99m_emitted_histories=tc99m_histories,
        exit_plane_septal_fluorescence_direct=exit_sf_direct,
        exit_plane_septal_fluorescence_parametric=exit_sf_param,
        exit_plane_septal_fluorescence_z_score=exit_sf_z,
        crystal_families_direct=int(dir_dec["num_families"]),
        crystal_families_parametric=int(param_dec["num_families"]),
        primary_component_fraction=prim_frac,
        septal_scatter_fraction=scat_frac,
        septal_pb_k_fluorescence_fraction=pb_fluor_frac,
        three_gen_pb_k_iodine_escape_count=double_esc_count,
        family_vs_particle_photopeak_ratio=recovery_ratio,
        direct_vs_parametric_photopeak_z_score=peak_z,
        direct_vs_parametric_septal_fluor_z_score=fluor_z,
        direct_vs_parametric_scatter_z_score=scat_z,
        passed=passed_8_4,
    )

    plot_arrays = {
        "energy_centers": energy_centers,
        "family_total_direct": dir_dec["family_total"],
        "family_total_parametric": param_dec["family_total"],
        "per_particle_direct": dir_dec["per_particle"],
        "comp_primary": dir_dec["comp_primary"],
        "comp_scatter": dir_dec["comp_scatter"],
        "comp_pb_fluor": dir_dec["comp_pb_fluor"],
        "comp_double_escape": dir_dec["comp_double_escape"],
    }
    return metrics, plot_arrays


def run_exp08_secondary_cascades_and_genealogy_assembly(
    output_dir: Path,
    quick: bool = False,
) -> Exp08SecondaryCascadesAndGenealogyReport:
    """Запускает Эксперимент 8: глубокие каскады EADL, графовый паритет родословных и септальный рентген Pb."""
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / "exp08_secondary_cascades.png"

    (
        krause_benchmarks,
        cascade_multiplicities,
        cut_scan_points,
        mult_mc_map,
        mult_th_map,
        cut_grid,
        pb_mc_curve,
        pb_th_curve,
        pb_hist_centers,
        pb_cascade_counts,
    ) = _run_block_8_1_deep_cascades(quick=quick)

    oracle_metrics, pipeline_metrics = _run_block_8_2_and_8_3_genealogy_and_pipeline(quick=quick)
    crosstalk_metrics, lehr_plot_data = _run_block_8_4_septal_fluorescence_crosstalk(quick=quick)

    krause_labels = [f"{item.element_symbol} {item.observable_name}" for item in krause_benchmarks]
    krause_mc = [item.mc_value for item in krause_benchmarks]
    krause_eadl = [item.eadl_table_value for item in krause_benchmarks]
    krause_lit = [item.krause_1979_value for item in krause_benchmarks]

    pipeline_labels = ["Oracle", "Chunks", "Resume", "NoInit", "Coinc", "Rayleigh"]
    pipeline_mismatches = [
        oracle_metrics.particle_id_set_mismatches
        + oracle_metrics.orphan_parent_count
        + oracle_metrics.missing_escaped_leaves_count
        + oracle_metrics.routing_mismatches_count,
        pipeline_metrics.chunk_split_id_mismatches + pipeline_metrics.chunk_split_interaction_mismatches,
        pipeline_metrics.resume_id_mismatches + pipeline_metrics.resume_interaction_mismatches,
        pipeline_metrics.no_init_states_interaction_mismatches,
        pipeline_metrics.coincidence_oracle_mismatches,
        pipeline_metrics.rayleigh_zero_edep_false_positives,
    ]

    plot_exp08_secondary_cascades_and_genealogy(
        multiplicity_labels=["0", "1", "2", "≥3"],
        multiplicity_mc_by_element=mult_mc_map,
        multiplicity_theory_by_element=mult_th_map,
        production_cut_grid=cut_grid,
        mean_edep_mc_lead=pb_mc_curve,
        mean_edep_theory_lead=pb_th_curve,
        lead_cascade_energy_centers=pb_hist_centers,
        lead_cascade_counts=pb_cascade_counts,
        krause_labels=krause_labels,
        krause_mc_values=krause_mc,
        krause_eadl_values=krause_eadl,
        krause_lit_values=krause_lit,
        generation_labels=["Пок. 1\n(Первичные)", "Пок. 2\n(Вторичные)", "Пок. 3\n(Третичные)", "Пок. ≥4\n(Глубокие)"],
        oracle_generation_counts=oracle_metrics.oracle_counts_by_generation,
        assembler_generation_counts=oracle_metrics.assembler_counts_by_generation,
        pipeline_check_labels=pipeline_labels,
        pipeline_mismatch_counts=pipeline_mismatches,
        lehr_energy_centers=lehr_plot_data["energy_centers"],
        lehr_family_total_direct=lehr_plot_data["family_total_direct"],
        lehr_family_total_parametric=lehr_plot_data["family_total_parametric"],
        lehr_per_particle_direct=lehr_plot_data["per_particle_direct"],
        lehr_comp_primary=lehr_plot_data["comp_primary"],
        lehr_comp_scatter=lehr_plot_data["comp_scatter"],
        lehr_comp_pb_fluor=lehr_plot_data["comp_pb_fluor"],
        lehr_comp_double_cascade_escape=lehr_plot_data["comp_double_escape"],
        output_path=figure_path,
    )

    max_krause_dev = max(item.normalized_deviation for item in krause_benchmarks)
    max_mult_chi2 = max(item.reduced_chi2 for item in cascade_multiplicities)
    pooled_mult_chi2 = sum(item.reduced_chi2 * float(item.ndf) for item in cascade_multiplicities) / float(
        max(sum(item.ndf for item in cascade_multiplicities), 1)
    )
    max_imbalance = max(pt.max_energy_imbalance for pt in cut_scan_points)
    total_causality_viol = sum(pt.causality_time_violations for pt in cut_scan_points)
    total_gen_mismatches = int(sum(pipeline_mismatches))

    overall_passed = (
        all(item.passed for item in krause_benchmarks)
        and all(item.passed for item in cascade_multiplicities)
        and (pooled_mult_chi2 <= 1.8)
        and all(pt.passed for pt in cut_scan_points)
        and oracle_metrics.passed
        and pipeline_metrics.passed
        and crosstalk_metrics.passed
    )

    reference_standard_types = {
        "l_subshell_coster_kronig_yields": "EXTERNAL_STANDARD (Krause 1979 JPCRD 8, 307 Table 3) + KERNEL_ANALYTIC (ENDF/B-VIII.0 EADL)",
        "multi_photon_generating_function": "KERNEL_ANALYTIC (Exact probability generating polynomial G_K(z) on EADL DAG)",
        "production_cut_and_time_causality": "KERNEL_ANALYTIC + SELF_CONSISTENCY (<E_dep(E_cut)>, dE == E_dep + sum(E_sec), t_act <= t_K <= t_L <= t_M)",
        "genealogy_oracle_parity": "CROSS_IMPLEMENTATION (Streaming GenealogyTracker + HistoryAssemblerHandler vs Post-hoc DirectStreamHandler Graph Oracle)",
        "hdf5_pipeline_and_stateful_resume": "SELF_CONSISTENCY (0-ULP invariance across chunk sizes, Stateful Resume [0, T/2]+[T/2, T], save_initial_states=False, coincidence N=2)",
        "septal_pb_fluorescence_crosstalk": "KERNEL_ANALYTIC + CROSS_IMPLEMENTATION (Sub-K-edge 80 keV zero-yield law, Direct vs Parametric LEHR, root_id vs particle_ID)",
    }

    return Exp08SecondaryCascadesAndGenealogyReport(
        quick=bool(quick),
        reference_standard_types=reference_standard_types,
        krause_l_shell_benchmarks=krause_benchmarks,
        cascade_multiplicities=cascade_multiplicities,
        production_cut_scan=cut_scan_points,
        genealogy_oracle_parity=oracle_metrics,
        pipeline_invariance=pipeline_metrics,
        septal_fluorescence_crosstalk=crosstalk_metrics,
        max_krause_normalized_deviation=max_krause_dev,
        pooled_multiplicity_reduced_chi2=pooled_mult_chi2,
        max_multiplicity_reduced_chi2=max_mult_chi2,
        max_cascade_energy_imbalance=max_imbalance,
        total_causality_violations=total_causality_viol,
        total_genealogy_mismatches=total_gen_mismatches,
        figure_path=str(figure_path.as_posix()),
        passed=overall_passed,
    )


__all__ = [
    "LSubshellKrauseBenchmark",
    "CascadeMultiplicityMetrics",
    "ProductionCutScanPoint",
    "GenealogyOracleParityMetrics",
    "PipelineInvarianceMetrics",
    "SeptalFluorescenceCrosstalkMetrics",
    "Exp08SecondaryCascadesAndGenealogyReport",
    "run_exp08_secondary_cascades_and_genealogy_assembly",
]
