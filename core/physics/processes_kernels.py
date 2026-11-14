"""
Модуль Numba-ядер физических процессов взаимодействия частиц (фотоэффект,
комптоновское и когерентное рассеяние) с O(1) лог-индексацией, распределением
переданной энергии по вторичным каналам и записи актов взаимодействия в буферы.
"""

import math
from typing import Any, Tuple

from hepunits import c_light
from numba import njit
import numpy as np
from numpy.typing import NDArray

from core.other.typing_definitions import (
    Charge,
    Energy,
    Float,
    ID,
    Index,
    Length,
    ParticleSpecies,
    ProcessID,
    ProcessType,
    Species,
    Time,
)
from core.particles.kinematic_state import KinematicState
from core.particles.particles import ParticleBank
from core.particles.particles_kernels import _rotate_particle
from core.physics.g4coherent import _generate_coherent_theta_scalar
from core.physics.g4compton import (
    _calculate_compton_energy_deposit_scalar,
    _generate_compton_theta_scalar,
)
from core.physics.interaction_buffers import (
    InteractionBuffer,
    RNGContext,
    SecondaryActivationBuffer,
)
from core.physics.physics_buffer import AtomicRelaxationBank, MAX_RELAXATION_Z, PhysicsBuffer
from core.physics.physics_kernels import _locate_energy_interval
from core.source.source_kernels import _sample_alias


@njit(cache=True, inline='always')
def _generate_scattering_phi_scalar(rng_ctx: RNGContext) -> Float:
    """Генерирует азимутальный угол рассеяния phi равномерно на интервале [-pi, pi]."""
    return Float(np.pi * (rng_ctx.next_double(rng_ctx.state_addr) * 2.0 - 1.0))


@njit(cache=True, inline='always')
def _push_to_interaction_buffer(
    inter_buffer: InteractionBuffer,
    state: KinematicState,
    p_idx: Index,
    process_id: ProcessID,
    volume_id: Index,
    material_id: Index,
    particle_id: ID,
    energy_deposit: Energy,
    scattering_theta: Float,
    scattering_phi: Float,
    atomic_z: Charge,
) -> None:
    """Записывает акт взаимодействия частицы p_idx напрямую в буфер с курсором InteractionBuffer."""
    if inter_buffer.capacity <= 0:
        return

    idx = inter_buffer.cursor[0]
    inter_buffer.cursor[0] = idx + 1
    if idx >= inter_buffer.capacity:
        return

    inter_buffer.process_id[idx] = process_id
    inter_buffer.volume_id[idx] = volume_id
    inter_buffer.material_id[idx] = material_id
    inter_buffer.particle_ID[idx] = particle_id
    inter_buffer.energy_deposit[idx] = energy_deposit

    inter_buffer.scattering_theta[idx] = scattering_theta
    inter_buffer.scattering_phi[idx] = scattering_phi

    inter_buffer.distance_traveled[idx] = state.distance_traveled[p_idx]
    inter_buffer.species[idx] = state.species[p_idx]
    inter_buffer.Z[idx] = atomic_z

    inter_buffer.position.x[idx] = state.position.x[p_idx]
    inter_buffer.position.y[idx] = state.position.y[p_idx]
    inter_buffer.position.z[idx] = state.position.z[p_idx]

    inter_buffer.direction.x[idx] = state.direction.x[p_idx]
    inter_buffer.direction.y[idx] = state.direction.y[p_idx]
    inter_buffer.direction.z[idx] = state.direction.z[p_idx]


@njit(cache=True, inline='always')
def _sample_Z_scalar(
    mat_id: Index,
    process_col_idx: Index,
    energy: Float,
    physics_buffer: PhysicsBuffer,
    rng_ctx: RNGContext,
) -> Charge:
    """
    Скалярный выбор атомного номера Z элемента-мишени по предрассчитанным нормированным
    парциальным долям сечений процесса в ElementCSR с линейной интерполяцией между узлами сетки.
    Для одноэлементного материала возвращает Z детерминированно без обращения к генератору ГСЧ.
    """
    start = physics_buffer.element_csr.element_offsets[mat_id]
    end = physics_buffer.element_csr.element_offsets[mat_id + 1]
    count = end - start

    if count <= 0:
        return Charge(1)

    if count == 1:
        return Charge(physics_buffer.element_csr.element_Z[start])

    row, fraction = _locate_energy_interval(energy, mat_id, physics_buffer.material_bank)
    rnd = rng_ctx.next_double(rng_ctx.state_addr)
    cumulative_prob = 0.0
    partial_fractions = physics_buffer.element_csr.element_partial_fractions
    num_rows = partial_fractions.shape[0]
    has_next_row = fraction > 0.0 and (row + 1) < num_rows

    for elem_offset in range(count - 1):
        weight_low = partial_fractions[row, process_col_idx, elem_offset]
        if has_next_row:
            weight_high = partial_fractions[row + 1, process_col_idx, elem_offset]
            weight = weight_low + fraction * (weight_high - weight_low)
        else:
            weight = weight_low
        cumulative_prob += weight
        if rnd < cumulative_prob:
            return Charge(physics_buffer.element_csr.element_Z[start + elem_offset])

    return Charge(physics_buffer.element_csr.element_Z[end - 1])


@njit(cache=True, inline='always')
def _compute_activation_time(
    emission_time: Time,
    distance_traveled: Length,
) -> Time:
    """
    Вычисляет мировое время точки активации фотона:
    t_act = t_emit + l / c_light.
    """
    if distance_traveled <= 0.0:
        return emission_time
    return Time(emission_time + distance_traveled / c_light)


@njit(cache=True, inline='always')
def _push_to_activation_buffer(
    act_buffer: SecondaryActivationBuffer,
    state: KinematicState,
    p_idx: Index,
    emission_time: Time,
    dir_x: Float,
    dir_y: Float,
    dir_z: Float,
    energy: Energy,
    parent_id: ID,
    species: Species,
) -> bool:
    """Записывает вторичную частицу в предвыделенный SecondaryActivationBuffer."""
    if act_buffer.capacity <= 0:
        return False

    idx = act_buffer.cursor[0]
    act_buffer.cursor[0] = idx + 1
    if idx >= act_buffer.capacity:
        return False

    act_buffer.position.x[idx] = state.position.x[p_idx]
    act_buffer.position.y[idx] = state.position.y[p_idx]
    act_buffer.position.z[idx] = state.position.z[p_idx]
    act_buffer.direction.x[idx] = dir_x
    act_buffer.direction.y[idx] = dir_y
    act_buffer.direction.z[idx] = dir_z
    act_buffer.emission_time[idx] = emission_time
    act_buffer.energy[idx] = energy
    act_buffer.parent_ID[idx] = parent_id
    act_buffer.species[idx] = species
    return True


@njit(cache=True, inline='always')
def _sample_ionized_subshell_scalar(
    target_z: Charge,
    parent_energy: Energy,
    relaxation_bank: AtomicRelaxationBank,
    rng_ctx: RNGContext,
) -> Index:
    """
    Разыгрывает локальный индекс ионизированной подоболочки shell_idx в момент фотоэффекта
    через лог-линейную интерполяцию парциальных долей сечений EPDL2017 (subshell_fraction)
    с проверкой энергетической доступности E_parent >= E_bind(Z, s).
    Возвращает локальный индекс подоболочки [0 .. num_shells - 1] или -1 (внешняя оболочка < 1 кэВ).
    """
    if parent_energy <= 0.0:
        return Index(-1)

    z_idx = Index(target_z)
    if (
        z_idx <= 0
        or z_idx > MAX_RELAXATION_Z
        or relaxation_bank.shell_offsets.shape[0] <= z_idx + 1
    ):
        return Index(-1)

    s_start = relaxation_bank.shell_offsets[z_idx]
    s_end = relaxation_bank.shell_offsets[z_idx + 1]
    n_s = Index(s_end - s_start)
    if n_s <= 0:
        return Index(-1)

    g_start = relaxation_bank.elem_grid_offsets[z_idx]
    g_end = relaxation_bank.elem_grid_offsets[z_idx + 1]
    n_e = Index(g_end - g_start)
    if n_e <= 0:
        return Index(-1)

    p_start = relaxation_bank.elem_prob_offsets[z_idx]
    if parent_energy <= relaxation_bank.elem_energy_grid[g_start]:
        row_lo = Index(0)
        row_hi = Index(0)
        t_interp = Float(0.0)
    elif parent_energy >= relaxation_bank.elem_energy_grid[g_start + n_e - 1]:
        row_lo = Index(n_e - 1)
        row_hi = Index(n_e - 1)
        t_interp = Float(0.0)
    else:
        lo = Index(0)
        hi = Index(n_e - 1)
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if relaxation_bank.elem_energy_grid[g_start + mid] <= parent_energy:
                lo = mid
            else:
                hi = mid - 1
        row_lo = lo
        if lo < n_e - 1:
            row_hi = Index(lo + 1)
            log_lo = relaxation_bank.elem_log_energy_grid[g_start + row_lo]
            log_hi = relaxation_bank.elem_log_energy_grid[g_start + row_hi]
            denom = log_hi - log_lo
            if denom > 0.0:
                raw_t = (math.log(parent_energy) - log_lo) / denom
                if raw_t < 0.0:
                    t_interp = Float(0.0)
                elif raw_t > 1.0:
                    t_interp = Float(1.0)
                else:
                    t_interp = Float(raw_t)
            else:
                t_interp = Float(0.0)
        else:
            row_hi = lo
            t_interp = Float(0.0)

    row_lo_off = Index(p_start + row_lo * n_s)
    row_hi_off = Index(p_start + row_hi * n_s)

    u_shell = rng_ctx.next_double(rng_ctx.state_addr)
    cum_prob = Float(0.0)
    one_minus_t = Float(1.0 - t_interp)

    for local_s in range(n_s):
        if relaxation_bank.binding_energy[s_start + local_s] <= parent_energy:
            frac_lo = relaxation_bank.subshell_fraction[row_lo_off + local_s]
            frac_hi = relaxation_bank.subshell_fraction[row_hi_off + local_s]
            p_s = Float(one_minus_t * frac_lo + t_interp * frac_hi)
            if p_s > 0.0:
                cum_prob = Float(cum_prob + p_s)
                if u_shell < cum_prob:
                    return Index(local_s)

    return Index(-1)


@njit(cache=True, inline='always')
def partition_compton_energy_kernel(
    delta_energy: Energy,
) -> Energy:
    """
    Возвращает локально поглощаемую переданную энергию комптоновского электрона отдачи.
    Транспорт вторичных электронов не поддерживается: при положительной delta_energy
    вся энергия отдачи учитывается как локальное энерговыделение.
    """
    if delta_energy <= 0.0:
        return Float(0.0)
    return delta_energy


@njit(cache=True, inline='always')
def partition_photoelectric_energy_kernel(
    state: KinematicState,
    p_idx: Index,
    parent_id: ID,
    parent_energy: Energy,
    delta_energy: Energy,
    target_z: Charge,
    activation_time: Time,
    physics_buffer: PhysicsBuffer,
    act_buffer: SecondaryActivationBuffer,
    rng_ctx: RNGContext,
) -> Energy:
    """
    Ядро распределения поглощенной при фотоэффекте энергии delta_energy между локальным
    энерговыделением и полным каскадом атомной релаксации (DFS без аллокаций в куче)
    с причинно-следственным временем испускания и порогом отсечения photon_production_cut.
    Фотоэлектрон и Оже-электроны поглощаются локально; строго соблюдается баланс энергии.
    """
    if delta_energy <= 0.0:
        return Float(0.0)

    enable_atomic_relaxation = physics_buffer.enable_atomic_relaxation
    photon_production_cut = physics_buffer.photon_production_cut

    # Быстрый выход: 0 обращений к ГСЧ при отключенной релаксации, нулевом буфере или ниже порога
    if not enable_atomic_relaxation or delta_energy <= photon_production_cut or act_buffer.capacity <= 0:
        return delta_energy

    relaxation_bank = physics_buffer.relaxation_bank
    local_shell_idx = _sample_ionized_subshell_scalar(
        target_z,
        parent_energy,
        relaxation_bank,
        rng_ctx,
    )
    if local_shell_idx < 0:
        return delta_energy

    s_start = relaxation_bank.shell_offsets[Index(target_z)]
    init_shell = Index(s_start + local_shell_idx)
    init_bind = relaxation_bank.binding_energy[init_shell]
    if init_bind <= photon_production_cut or init_bind <= 0.0:
        return delta_energy

    local_deposit = Energy(delta_energy)
    cascade_shells = act_buffer.cascade_shells
    cascade_times = act_buffer.cascade_times
    cascade_cap = Index(cascade_shells.shape[0])
    if cascade_cap <= 0:
        return delta_energy

    cascade_shells[0] = init_shell
    cascade_times[0] = activation_time
    sp = Index(1)

    while sp > 0:
        sp -= 1
        v_shell = cascade_shells[sp]
        t_vac = cascade_times[sp]

        if v_shell < 0 or local_deposit <= photon_production_cut:
            continue
        v_bind = relaxation_bank.binding_energy[v_shell]
        if v_bind <= photon_production_cut or v_bind <= 0.0:
            continue

        l_start = relaxation_bank.line_offsets[v_shell]
        l_end = relaxation_bank.line_offsets[v_shell + 1]
        a_start = relaxation_bank.auger_offsets[v_shell]
        a_end = relaxation_bank.auger_offsets[v_shell + 1]
        if l_end <= l_start and a_end <= a_start:
            continue

        t_decay = t_vac
        decay_lambda = relaxation_bank.decay_constant[v_shell]
        if decay_lambda > 0.0:
            one_minus_u = 1.0 - rng_ctx.next_double(rng_ctx.state_addr)
            if one_minus_u <= 0.0:
                one_minus_u = 1e-16
            t_decay = Time(t_vac - math.log(one_minus_u) / decay_lambda)

        omega = relaxation_bank.fluorescence_yield[v_shell]
        u_relax = rng_ctx.next_double(rng_ctx.state_addr)

        if u_relax < omega and l_end > l_start:
            line_idx = _sample_alias(
                relaxation_bank.line_prob,
                relaxation_bank.line_alias,
                l_start,
                Index(l_end - l_start),
                rng_ctx,
            )
            line_e = relaxation_bank.line_energy[line_idx]
            emitted_e = Energy(line_e if line_e <= local_deposit else local_deposit)

            if emitted_e > photon_production_cut:
                pushed = _push_to_activation_buffer(
                    act_buffer,
                    state,
                    p_idx,
                    t_decay,
                    Float(0.0),
                    Float(0.0),
                    Float(0.0),
                    emitted_e,
                    parent_id,
                    Species(ParticleSpecies.PHOTON),
                )
                if not pushed:
                    break
                local_deposit = Energy(local_deposit - emitted_e)

            vac1 = relaxation_bank.line_vacancy_shell[line_idx]
            if vac1 >= 0 and local_deposit > photon_production_cut and sp < cascade_cap:
                if relaxation_bank.binding_energy[vac1] > photon_production_cut:
                    cascade_shells[sp] = vac1
                    cascade_times[sp] = t_decay
                    sp += 1

        elif a_end > a_start:
            auger_idx = _sample_alias(
                relaxation_bank.auger_prob,
                relaxation_bank.auger_alias,
                a_start,
                Index(a_end - a_start),
                rng_ctx,
            )
            vac1 = relaxation_bank.auger_vacancy_shell_1[auger_idx]
            vac2 = relaxation_bank.auger_vacancy_shell_2[auger_idx]
            if vac2 >= 0 and sp < cascade_cap:
                if relaxation_bank.binding_energy[vac2] > photon_production_cut:
                    cascade_shells[sp] = vac2
                    cascade_times[sp] = t_decay
                    sp += 1
            if vac1 >= 0 and sp < cascade_cap:
                if relaxation_bank.binding_energy[vac1] > photon_production_cut:
                    cascade_shells[sp] = vac1
                    cascade_times[sp] = t_decay
                    sp += 1

    if local_deposit < 0.0:
        local_deposit = Energy(0.0)
    return local_deposit


@njit(cache=True)
def _photoelectric_kernel_impl(
    bank: ParticleBank,
    target_indices: NDArray[Index],
    material_ids: NDArray[Index],
    inter_buffer: InteractionBuffer,
    act_buffer: SecondaryActivationBuffer,
    physics_buffer: PhysicsBuffer,
    rng_ctx: RNGContext,
    process_id_c: ProcessID,
    process_col_idx: Index,
) -> None:
    """
    Применяет фотоэлектрическое поглощение на месте к выбранным частицам в ParticleBank,
    распределяет поглощенную энергию по вторичным каналам и записывает события в буферы.
    """
    state = bank.state
    particle_ids = bank.initial_state.ID
    emission_times = bank.initial_state.emission_time
    volume_ids = bank.navigation_state.current_volume

    for j in range(len(target_indices)):
        p_idx = target_indices[j]
        energy = state.energy[p_idx]
        mat_id = material_ids[p_idx]
        atomic_z = _sample_Z_scalar(mat_id, process_col_idx, energy, physics_buffer, rng_ctx)
        parent_id = particle_ids[p_idx]

        delta_energy = energy
        state.energy[p_idx] = 0.0
        state.is_uncollided[p_idx] = False

        act_time = _compute_activation_time(
            emission_times[p_idx],
            state.distance_traveled[p_idx],
        )
        energy_deposit = partition_photoelectric_energy_kernel(
            state,
            p_idx,
            parent_id,
            energy,
            delta_energy,
            atomic_z,
            act_time,
            physics_buffer,
            act_buffer,
            rng_ctx,
        )

        _push_to_interaction_buffer(
            inter_buffer,
            state,
            p_idx,
            process_id_c,
            volume_ids[p_idx],
            mat_id,
            parent_id,
            energy_deposit,
            Float(0.0),
            Float(0.0),
            atomic_z,
        )


@njit(cache=True)
def _compton_kernel_impl(
    bank: ParticleBank,
    target_indices: NDArray[Index],
    material_ids: NDArray[Index],
    inter_buffer: InteractionBuffer,
    act_buffer: SecondaryActivationBuffer,
    physics_buffer: PhysicsBuffer,
    rng_ctx: RNGContext,
    process_id_c: ProcessID,
    process_col_idx: Index,
) -> None:
    """
    Применяет некогерентное (комптоновское) рассеяние на месте к выбранным частицам в ParticleBank,
    распределяет переданную электрону отдачи энергию (до поворота родителя), поворачивает фотон
    и записывает события в буферы.
    """
    state = bank.state
    particle_ids = bank.initial_state.ID
    nav_state = bank.navigation_state
    volume_ids = nav_state.current_volume

    for j in range(len(target_indices)):
        p_idx = target_indices[j]
        energy = state.energy[p_idx]
        mat_id = material_ids[p_idx]
        atomic_z = _sample_Z_scalar(mat_id, process_col_idx, energy, physics_buffer, rng_ctx)
        parent_id = particle_ids[p_idx]

        theta = _generate_compton_theta_scalar(energy, atomic_z, rng_ctx)
        phi = _generate_scattering_phi_scalar(rng_ctx)
        delta_energy = _calculate_compton_energy_deposit_scalar(theta, energy)
        state.energy[p_idx] -= delta_energy
        state.is_uncollided[p_idx] = False

        energy_deposit = partition_compton_energy_kernel(delta_energy)

        _rotate_particle(state, p_idx, theta, phi)
        nav_state.boundary_distance[p_idx] = Float(0.0)

        _push_to_interaction_buffer(
            inter_buffer,
            state,
            p_idx,
            process_id_c,
            volume_ids[p_idx],
            mat_id,
            parent_id,
            energy_deposit,
            theta,
            phi,
            atomic_z,
        )


@njit(cache=True)
def _coherent_kernel_impl(
    bank: ParticleBank,
    target_indices: NDArray[Index],
    material_ids: NDArray[Index],
    inter_buffer: InteractionBuffer,
    physics_buffer: PhysicsBuffer,
    rng_ctx: RNGContext,
    process_id_c: ProcessID,
    process_col_idx: Index,
) -> None:
    """
    Применяет когерентное (рэлеевское) рассеяние на месте к выбранным частицам в ParticleBank,
    поворачивает фотон без потери энергии и записывает события в InteractionBuffer.
    """
    state = bank.state
    particle_ids = bank.initial_state.ID
    nav_state = bank.navigation_state
    volume_ids = nav_state.current_volume

    for j in range(len(target_indices)):
        p_idx = target_indices[j]
        energy = state.energy[p_idx]
        mat_id = material_ids[p_idx]
        atomic_z = _sample_Z_scalar(mat_id, process_col_idx, energy, physics_buffer, rng_ctx)
        parent_id = particle_ids[p_idx]

        theta = _generate_coherent_theta_scalar(energy, atomic_z, rng_ctx)
        phi = _generate_scattering_phi_scalar(rng_ctx)

        state.is_uncollided[p_idx] = False
        _rotate_particle(state, p_idx, theta, phi)
        nav_state.boundary_distance[p_idx] = Float(0.0)

        _push_to_interaction_buffer(
            inter_buffer,
            state,
            p_idx,
            process_id_c,
            volume_ids[p_idx],
            mat_id,
            parent_id,
            Float(0.0),
            theta,
            phi,
            atomic_z,
        )


_KERNEL_CACHE: dict[tuple[int, int], Any] = {}


def make_photoelectric_kernel(process_id: ProcessID) -> Any:
    """Создает скомпилированное Numba-ядро фотоэффекта с запеченным идентификатором процесса."""
    cache_key = (int(ProcessType.PHOTOELECTRIC), int(process_id))
    cached_kernel = _KERNEL_CACHE.get(cache_key)
    if cached_kernel is not None:
        return cached_kernel

    process_id_c = ProcessID(process_id)

    def _process_kernel(
        bank: ParticleBank,
        target_indices: NDArray[Index],
        material_ids: NDArray[Index],
        inter_buffer: InteractionBuffer,
        act_buffer: SecondaryActivationBuffer,
        physics_buffer: PhysicsBuffer,
        rng_ctx: RNGContext,
        process_col_idx: Index = Index(0),
    ) -> None:
        _photoelectric_kernel_impl(
            bank,
            target_indices,
            material_ids,
            inter_buffer,
            act_buffer,
            physics_buffer,
            rng_ctx,
            process_id_c,
            process_col_idx,
        )

    _KERNEL_CACHE[cache_key] = _process_kernel
    return _process_kernel


def make_compton_kernel(process_id: ProcessID) -> Any:
    """Создает скомпилированное Numba-ядро комптоновского рассеяния с запеченным идентификатором процесса."""
    cache_key = (int(ProcessType.COMPTON), int(process_id))
    cached_kernel = _KERNEL_CACHE.get(cache_key)
    if cached_kernel is not None:
        return cached_kernel

    process_id_c = ProcessID(process_id)

    def _process_kernel(
        bank: ParticleBank,
        target_indices: NDArray[Index],
        material_ids: NDArray[Index],
        inter_buffer: InteractionBuffer,
        act_buffer: SecondaryActivationBuffer,
        physics_buffer: PhysicsBuffer,
        rng_ctx: RNGContext,
        process_col_idx: Index = Index(0),
    ) -> None:
        _compton_kernel_impl(
            bank,
            target_indices,
            material_ids,
            inter_buffer,
            act_buffer,
            physics_buffer,
            rng_ctx,
            process_id_c,
            process_col_idx,
        )

    _KERNEL_CACHE[cache_key] = _process_kernel
    return _process_kernel


def make_coherent_kernel(process_id: ProcessID) -> Any:
    """Создает скомпилированное Numba-ядро когерентного (рэлеевского) рассеяния с запеченным идентификатором процесса."""
    cache_key = (int(ProcessType.COHERENT), int(process_id))
    cached_kernel = _KERNEL_CACHE.get(cache_key)
    if cached_kernel is not None:
        return cached_kernel

    process_id_c = ProcessID(process_id)

    def _process_kernel(
        bank: ParticleBank,
        target_indices: NDArray[Index],
        material_ids: NDArray[Index],
        inter_buffer: InteractionBuffer,
        act_buffer: SecondaryActivationBuffer,
        physics_buffer: PhysicsBuffer,
        rng_ctx: RNGContext,
        process_col_idx: Index = Index(0),
    ) -> None:
        _coherent_kernel_impl(
            bank,
            target_indices,
            material_ids,
            inter_buffer,
            physics_buffer,
            rng_ctx,
            process_id_c,
            process_col_idx,
        )

    _KERNEL_CACHE[cache_key] = _process_kernel
    return _process_kernel


__all__ = [
    "_compute_activation_time",
    "_generate_scattering_phi_scalar",
    "_push_to_activation_buffer",
    "_push_to_interaction_buffer",
    "_sample_Z_scalar",
    "_sample_ionized_subshell_scalar",
    "partition_compton_energy_kernel",
    "partition_photoelectric_energy_kernel",
    "_photoelectric_kernel_impl",
    "_compton_kernel_impl",
    "_coherent_kernel_impl",
    "make_photoelectric_kernel",
    "make_compton_kernel",
    "make_coherent_kernel",
]
