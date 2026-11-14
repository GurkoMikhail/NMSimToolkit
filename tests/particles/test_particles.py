import numpy as np
from numba import njit

from core.particles.particles import ParticleBank
from core.particles.particles_kernels import _move_particle, _rotate_particle
from core.other.typing_definitions import Species, Float, ID, Length, Energy, Time
from core.other.vectors import Vector3DSoA


@njit(cache=True)
def _run_move_batch(state, target_indices, distances) -> None:
    for idx in range(target_indices.shape[0]):
        _move_particle(state, target_indices[idx], distances[idx])


@njit(cache=True)
def _run_rotate_batch(state, target_indices, thetas, phis) -> None:
    for idx in range(target_indices.shape[0]):
        _rotate_particle(state, target_indices[idx], thetas[idx], phis[idx])


def generate_test_data(n: int):
    """
    Генерация тестовых данных для инициализации банка частиц ParticleBank (SoA).
    """
    rng = np.random.default_rng(42)

    species = np.ones(n, dtype=Species)
    position = rng.random((n, 3), dtype=Length)
    direction = rng.random((n, 3), dtype=Float)
    norms = np.linalg.norm(direction, axis=1)
    direction = direction / norms[:, np.newaxis]

    energy = rng.random(n, dtype=Energy)
    emission_time = rng.random(n, dtype=Time)
    emission_position = rng.random((n, 3), dtype=Length)
    emission_direction = rng.random((n, 3), dtype=Float)
    norms_emit = np.linalg.norm(emission_direction, axis=1)
    emission_direction = emission_direction / norms_emit[:, np.newaxis]
    distance_traveled = rng.random(n, dtype=Length)

    return (
        species, position, direction, energy,
        emission_time, emission_position, emission_direction, distance_traveled
    )


def test_particle_bank_lifecycle_and_operations():
    """
    Тестирование жизненного цикла пула частиц SoA: инжекция, перемещение (move) и вращение (rotate).
    """
    n = 1000
    (species, position, direction, energy,
     emission_time, emission_position, emission_direction, distance_traveled) = generate_test_data(n)

    bank = ParticleBank.allocate(n)
    assert bank.capacity == n
    assert bank.count == 0

    bank.state.is_active[:n] = True
    bank.count_array[0] = n
    bank.initial_state.ID[:n] = np.arange(n, dtype=ID)
    bank.initial_state.parent_ID[:n] = ID(-1)
    bank.state.species[:n] = species
    bank.state.energy[:n] = energy
    bank.initial_state.emission_time[:n] = emission_time
    bank.initial_state.emission_energy[:n] = energy
    bank.state.distance_traveled[:n] = distance_traveled
    bank.state.position.x[:n] = position[:, 0]
    bank.state.position.y[:n] = position[:, 1]
    bank.state.position.z[:n] = position[:, 2]
    bank.state.direction.x[:n] = direction[:, 0]
    bank.state.direction.y[:n] = direction[:, 1]
    bank.state.direction.z[:n] = direction[:, 2]
    bank.initial_state.emission_position.x[:n] = emission_position[:, 0]
    bank.initial_state.emission_position.y[:n] = emission_position[:, 1]
    bank.initial_state.emission_position.z[:n] = emission_position[:, 2]
    bank.initial_state.emission_direction.x[:n] = emission_direction[:, 0]
    bank.initial_state.emission_direction.y[:n] = emission_direction[:, 1]
    bank.initial_state.emission_direction.z[:n] = emission_direction[:, 2]
    target_indices = bank.active_indices

    np.testing.assert_array_equal(target_indices, np.arange(n))
    assert bank.count == n

    # Проверка исходного состояния
    np.testing.assert_allclose(bank.state.position.x[target_indices], position[:, 0])
    np.testing.assert_allclose(bank.state.position.y[target_indices], position[:, 1])
    np.testing.assert_allclose(bank.state.position.z[target_indices], position[:, 2])

    # Проверка прямолинейного переноса (_move_particle)
    rng = np.random.default_rng(123)
    step_distances = rng.random(n, dtype=Length) * 10.0
    expected_x = position[:, 0] + direction[:, 0] * step_distances
    expected_y = position[:, 1] + direction[:, 1] * step_distances
    expected_z = position[:, 2] + direction[:, 2] * step_distances
    expected_dist = distance_traveled + step_distances

    _run_move_batch(bank.state, target_indices, step_distances)

    np.testing.assert_allclose(bank.state.position.x[target_indices], expected_x, rtol=1e-5)
    np.testing.assert_allclose(bank.state.position.y[target_indices], expected_y, rtol=1e-5)
    np.testing.assert_allclose(bank.state.position.z[target_indices], expected_z, rtol=1e-5)
    np.testing.assert_allclose(bank.state.distance_traveled[target_indices], expected_dist, rtol=1e-5)

    # Проверка вращения направляющего вектора (_rotate_particle)
    thetas = rng.random(n, dtype=Float) * np.pi
    phis = rng.random(n, dtype=Float) * 2 * np.pi

    _run_rotate_batch(bank.state, target_indices, thetas, phis)

    # Норма вектора направления должна оставаться единичной
    new_norms = np.sqrt(
        bank.state.direction.x[target_indices] ** 2 +
        bank.state.direction.y[target_indices] ** 2 +
        bank.state.direction.z[target_indices] ** 2
    )
    np.testing.assert_allclose(new_norms, 1.0, atol=1e-6)
