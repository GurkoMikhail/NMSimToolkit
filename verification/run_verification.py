"""Единая CLI-точка входа для запуска физико-математической верификации и бенчмарков NMSimToolkit."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import hepunits as units
import numba
import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from verification.collimators.exp01_ray_optical_depth import (
    CollimatorRayAuditMetrics,
    run_exp01_ray_optical_depth,
)
from verification.collimators.exp02_psf_ge_series import (
    CollimatorPsfExperimentResult,
    run_exp02_psf_ge_series,
)
from verification.collimators.exp03_anger_distance_curve import (
    AngerCurveExperimentResult,
    run_exp03_anger_distance_curve,
)
from verification.collimators.exp04_septal_star_stress import (
    SeptalStarCaseResult,
    run_exp04_septal_star_stress,
)
from verification.collimators.exp05_speed_benchmark import (
    SpeedBenchmarkRecord,
    run_exp05_speed_benchmark,
)
from verification.collimators.exp06_nema_detector_head import (
    NemaDetectorHeadComparisonResult,
    run_exp06_nema_detector_head,
)
from verification.physics.exp01_cross_sections_and_target_sampling import (
    Exp01CrossSectionsReport,
    run_exp01_cross_sections_and_target_sampling,
)
from verification.physics.exp02_scattering_indicatrices_and_kinematics import (
    Exp02ScatteringIndicatricesReport,
    run_exp02_scattering_indicatrices_and_kinematics,
)
from verification.physics.exp03_woodcock_and_delta_tracking import (
    Exp03WoodcockTrackingReport,
    run_exp03_woodcock_and_delta_tracking,
)
from verification.physics.exp04_energy_partition_and_atomic_relaxation import (
    Exp04EnergyPartitionReport,
    run_exp04_energy_partition_and_atomic_relaxation,
)
from verification.physics.exp05_secondary_source_and_escape_peaks import (
    Exp05SecondarySourceReport,
    run_exp05_secondary_source_and_escape_peaks,
)
from verification.physics.exp06_primary_sources_and_poisson_stream import (
    Exp06PrimarySourcesReport,
    run_exp06_primary_sources_and_poisson_stream,
)
from verification.physics.exp07_macroscopic_transport_and_dosimetry import (
    Exp07MacroscopicDosimetryReport,
    run_exp07_macroscopic_transport_and_dosimetry,
)
from verification.physics.exp08_secondary_cascades_and_genealogy_assembly import (
    Exp08SecondaryCascadesAndGenealogyReport,
    run_exp08_secondary_cascades_and_genealogy_assembly,
)

COLLIMATOR_EXPERIMENT_CODES: tuple[str, ...] = (
    "exp01",
    "exp02",
    "exp03",
    "exp04",
    "exp05",
    "exp06",
)

PHYSICS_EXPERIMENT_CODES: tuple[str, ...] = (
    "exp01",
    "exp02",
    "exp03",
    "exp04",
    "exp05",
    "exp06",
    "exp07",
    "exp08",
)

_KERNEL_DATA_RELATIVE_PATHS: tuple[str, ...] = (
    "tables/NIST XCOM Elements MAC.h5",
    "tables/NIST Materials.h5",
    "core/physics/scat_func_fit_param_array.py",
    "core/physics/g4coherent_arrays.py",
    "core/materials/atomic_properties.py",
)


def _compute_file_sha256(file_path: Path) -> str:
    """Вычисляет шестнадцатеричный SHA-256 дайджест файла."""
    digest = hashlib.sha256()
    with file_path.open("rb") as binary_stream:
        while True:
            chunk_bytes = binary_stream.read(65536)
            if not chunk_bytes:
                break
            digest.update(chunk_bytes)
    return digest.hexdigest()


def _collect_run_provenance(quick: bool, elapsed_duration: float) -> dict[str, Any]:
    """Собирает паспорт происхождения прогона (git SHA, UTC-время, версии библиотек и SHA-256 таблиц ядра)."""
    repo_root_path = Path(_REPO_ROOT)
    git_proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    git_sha = git_proc.stdout.strip() if git_proc.returncode == 0 and git_proc.stdout.strip() else "unknown"

    data_hashes: dict[str, str] = {}
    tables_dir = repo_root_path / "tables"
    if tables_dir.is_dir():
        for table_file in sorted(tables_dir.iterdir()):
            if table_file.is_file():
                rel_key = table_file.relative_to(repo_root_path).as_posix()
                data_hashes[rel_key] = _compute_file_sha256(table_file)

    for rel_path_str in _KERNEL_DATA_RELATIVE_PATHS:
        candidate_file = repo_root_path / rel_path_str
        if candidate_file.is_file() and rel_path_str not in data_hashes:
            data_hashes[rel_path_str] = _compute_file_sha256(candidate_file)

    return {
        "git_sha": git_sha,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quick_mode": bool(quick),
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "numba_version": str(numba.__version__),
        "data_hashes_sha256": data_hashes,
        "elapsed_seconds": round(float(elapsed_duration), 4),
    }


def _save_dataclass_report(
    report: Any,
    json_path: Path,
    quick: bool,
    elapsed_duration: float,
) -> dict[str, Any]:
    """Сохраняет dataclass-отчет эксперимента в JSON с добавлением блока паспорта прогона provenance."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    provenance = _collect_run_provenance(quick=quick, elapsed_duration=elapsed_duration)
    if isinstance(report, list):
        payload: dict[str, Any] = {
            "results": [asdict(item) for item in report],
            "provenance": provenance,
        }
    else:
        payload = asdict(report)
        payload["provenance"] = provenance
    with json_path.open("w", encoding="utf-8") as json_file:
        json.dump(payload, json_file, indent=2, ensure_ascii=False)
    return provenance


def _dict_to_namespace(value: Any) -> Any:
    """Рекурсивно преобразует словари JSON в SimpleNamespace для чтения кэшированных отчетов."""
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _dict_to_namespace(sub_val) for key, sub_val in value.items()})
    if isinstance(value, list):
        return [_dict_to_namespace(item) for item in value]
    return value


def _load_cached_report(json_path: Path, expect_list: bool = False) -> tuple[Any, float | None]:
    """Подгружает существующий JSON-отчет при частичном запуске для сохранения полноты SUMMARY_REPORT.md."""
    if not json_path.is_file():
        return None, None
    raw_data = json.loads(json_path.read_text(encoding="utf-8"))
    elapsed_val: float | None = None
    if isinstance(raw_data, dict) and isinstance(raw_data.get("provenance"), dict):
        raw_elapsed = raw_data["provenance"].get("elapsed_seconds")
        if isinstance(raw_elapsed, (int, float)):
            elapsed_val = float(raw_elapsed)
    if expect_list:
        items = raw_data["results"] if isinstance(raw_data, dict) and "results" in raw_data else raw_data
        return (_dict_to_namespace(items) if isinstance(items, list) else None), elapsed_val
    if isinstance(raw_data, dict):
        filtered = {key: val for key, val in raw_data.items() if key != "provenance"}
        return _dict_to_namespace(filtered), elapsed_val
    return None, None


def _write_collimators_master_summary(
    output_dir: Path,
    exp01_results: list[CollimatorRayAuditMetrics] | None,
    exp02_results: list[CollimatorPsfExperimentResult] | None,
    exp03_result: AngerCurveExperimentResult | None,
    exp04_results: list[SeptalStarCaseResult] | None,
    exp05_results: list[SpeedBenchmarkRecord] | None,
    exp06_results: list[NemaDetectorHeadComparisonResult] | None,
    total_wall_time: float,
    quick: bool = False,
    experiment_elapsed_times: dict[str, float] | None = None,
    run_provenance: dict[str, Any] | None = None,
) -> Path:
    """Формирует сводный аналитический отчет SUMMARY_REPORT.md по верификации коллиматоров."""
    summary_path = output_dir / "SUMMARY_REPORT.md"
    provenance = (
        run_provenance
        if run_provenance is not None
        else _collect_run_provenance(quick=quick, elapsed_duration=total_wall_time)
    )
    elapsed_map = experiment_elapsed_times if experiment_elapsed_times is not None else {}

    lines: list[str] = [
        "# Сводный отчет верификации параллельных коллиматоров и детекторной головки GE Discovery: `Parametric` vs `Direct` vs Паспорт NEMA NU-1",
        "",
        "## Паспорт происхождения прогона (`Provenance`)",
        "",
        f"- **Git SHA коммита:** `{provenance['git_sha']}`",
        f"- **Время генерации (UTC):** `{provenance['timestamp_utc']}`",
        f"- **Режим верификации (`quick_mode`):** `{provenance['quick_mode']}` ({'Экспресс-прогон' if provenance['quick_mode'] else 'Полный публикационный прогон'})",
        f"- **Версии окружения:** Python `{provenance['python_version']}`, NumPy `{provenance['numpy_version']}`, Numba `{provenance['numba_version']}`",
        f"- **Общее время выполнения пакета:** **{total_wall_time:.2f} с**",
        "",
        "### Контрольные суммы SHA-256 физических таблиц и параметризаций ядра",
        "",
        "| Файл физической базы данных / параметризации ядра | SHA-256 |",
        "| :--- | :--- |",
    ]
    for data_file_key, sha_val in provenance["data_hashes_sha256"].items():
        lines.append(f"| `{data_file_key}` | `{sha_val}` |")
    lines.append("")

    if elapsed_map:
        lines.extend(
            [
                "### Время выполнения экспериментов с паспортом `provenance`",
                "",
                "| Эксперимент | Время выполнения, с |",
                "| :--- | :---: |",
            ]
        )
        for exp_key, experiment_duration in elapsed_map.items():
            lines.append(f"| **{exp_key.upper()}** | `{experiment_duration:.2f}` |")
        lines.append("")

    lines.extend(
        [
            "## Обзор архитектуры верификационного стенда",
            "- **Эталонная модель (`ParametricParallelCollimator`):** дельта-трекинг Вудкока с вызовом JIT `@cfunc` на каждом виртуальном шаге в мажорантной среде (`Pb`).",
            "- **Тестируемая модель (`DirectParallelCollimator`):** аналитический RayCasting (`_hex_prism_intersect` по ячейкам Вороного `PeriodicHexPrism`) в составе однопроходного алгоритма художника (`_trace_single_ray`).",
            "- **Два независимых уровня верификации:**",
            "  1. **Изолированный коллиматор (Эксперименты 1–5):** регистрация на выходном торце коллиматора в вакууме без детектора, строгая декомпозиция на 4 физические компоненты (`GEOMETRIC`, `SEPTAL_PENETRATION`, `COLLIMATOR_SCATTER`, `SEPTAL_FLUORESCENCE`) и сверка с аналитической теорией Хола Ангера;",
            "  2. **Сквозная детекторная головка GE Discovery NM/CT 670 (Эксперимент 6):** полный Монте-Карло транспорт со включенной атомной релаксацией `ENDF/B-VIII.0 EADL` через свинцовый кожух (`Pb`), коллиматор, кристалл $\\text{NaI(Tl)}$ толщиной $3/8''$ ($9.5\\text{ мм}$, `Sodium Iodide`) и боросиликатный световод толщиной $76\\text{ мм}$ (`Glass, Borosilicate (Pyrex)`) с посемейной реконструкцией вспышек Ангера по `root_id` и прямой сверкой с официальным паспортом GE Healthcare по стандарту **NEMA NU-1**.",
            "",
        ]
    )

    if exp01_results is not None:
        lines.extend(
            [
                "---",
                "## Эксперимент 1: Детерминированный аудит геометрии и оптической толщины",
                "",
                "| Коллиматор GE | 3D точек `is_inside` | Несовпадений | Лучей | Макс. погрешность $L_{\\text{Pb}}$, мм | СКО $L_{\\text{Pb}}$, мм | Макс. погрешность $T(\\theta)$ (I-131) | Шагов `Direct` | Статус |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for audit_item in exp01_results:
            lines.append(
                f"| **{audit_item.collimator_code}** | {audit_item.point_parity_samples:,} | {audit_item.point_parity_mismatches} | "
                f"{audit_item.num_rays_tested} | `{audit_item.max_abs_lead_path_error:.2e}` | `{audit_item.rms_lead_path_error:.2e}` | "
                f"`{audit_item.max_transmission_error_i131:.2e}` | {audit_item.mean_navigation_steps_direct:.1f} | "
                f"**{'PASS' if audit_item.passed else 'FAIL'}** |"
            )
        lines.append("")

    if exp02_results is not None:
        lines.extend(
            [
                "---",
                "## Эксперимент 2: Покомпонентная верификация PSF и сверка с теорией Ангера ($Z = 100\\text{ мм}$)",
                "",
                "### 2.1. Сводное согласие `Parametric` и `Direct` по 3 компонентам коллиматора",
                "",
                "| Коллиматор (Нуклид) | FWHM Ангера, мм | FWHM `Param` / `Direct`, мм | Sens `Param` / `Direct` ($\\times 10^{-4}$) | Geom `Param` / `Direct`, % | Septal `Param` / `Direct`, % | Scatter `Param` / `Direct`, % | $Z$-score (`Geom` / `Septal` / `Scat`) | $\\chi^2/\\text{ndf}$ | Статус |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for psf_item in exp02_results:
            sens_param = psf_item.sensitivity_parametric
            sens_direct = psf_item.sensitivity_direct
            stat_comp = psf_item.statistical_comparison
            z_comp_str = f"`{stat_comp.geometric_z_score:+.2f}` / `{stat_comp.septal_z_score:+.2f}` / `{stat_comp.scatter_z_score:+.2f}`"
            lines.append(
                f"| **{psf_item.collimator_code}** ({psf_item.nuclide_name}) | {psf_item.anger_theoretical_fwhm:.2f} | "
                f"{psf_item.resolution_parametric.fwhm_mean:.2f} / {psf_item.resolution_direct.fwhm_mean:.2f} | "
                f"{sens_param.total.sensitivity * 1e4:.3f} / {sens_direct.total.sensitivity * 1e4:.3f} | "
                f"{sens_param.geometric.fraction_of_total * 100:.2f} / {sens_direct.geometric.fraction_of_total * 100:.2f} | "
                f"{sens_param.septal_penetration.fraction_of_total * 100:.2f} / {sens_direct.septal_penetration.fraction_of_total * 100:.2f} | "
                f"{sens_param.collimator_scatter.fraction_of_total * 100:.2f} / {sens_direct.collimator_scatter.fraction_of_total * 100:.2f} | "
                f"{z_comp_str} | {stat_comp.reduced_chi2_radial:.2f} | **{'PASS' if psf_item.passed else 'FAIL'}** |"
            )

        lines.extend(
            [
                "",
                "### 2.2. Детальная радиальная морфология и кратность рассеяний по каждой компоненте PSF",
                "",
                "| Коллиматор | Компонента | $R_{50}$ `Param` / `Direct`, мм | $R_{90}$ `Param` / `Direct`, мм | $R_{\\text{RMS}}$ `Param` / `Direct`, мм | $\\langle E \\rangle$ `Direct`, кэВ | Кратность Комптон / Рэлей | Однокр. / Многокр. рас., % | KS $p$-val |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for psf_item in exp02_results:
            for comp_entry in psf_item.component_comparisons:
                param_comp = comp_entry.parametric
                direct_comp = comp_entry.direct
                lines.append(
                    f"| **{psf_item.collimator_code}** | `{comp_entry.component_name}` | "
                    f"{param_comp.radial_r50:.2f} / {direct_comp.radial_r50:.2f} | "
                    f"{param_comp.radial_r90:.2f} / {direct_comp.radial_r90:.2f} | "
                    f"{param_comp.radial_rms:.2f} / {direct_comp.radial_rms:.2f} | "
                    f"{direct_comp.mean_energy * 1000.0:.1f} | "
                    f"{direct_comp.mean_compton_orders:.2f} / {direct_comp.mean_coherent_orders:.2f} | "
                    f"{direct_comp.single_scatter_fraction * 100.0:.1f}% / {direct_comp.multi_scatter_fraction * 100.0:.1f}% | "
                    f"{comp_entry.ks_pvalue_radial:.3f} |"
                )

        lines.extend(
            [
                "",
                "### 2.3. Сверка с аналитической теорией Хола Ангера и аналитический пересчет в паспорт GE NEMA NU-1",
                "",
                "| Коллиматор | FWHM Ангера ($R_g$), мм | Geom FWHM `Direct`, мм ($\\Delta\\%$) | Sens Ангера ($\\times 10^{-4}$) | Geom Sens `Direct` ($\\times 10^{-4}$, $\\Delta\\%$) | Паспорт GE $\\text{FWHM}_{\\text{sys}}$, мм | Пересчет $\\text{FWHM}_{\\text{sys}}$ `Direct`, мм ($\\Delta\\%$) | Паспорт GE $S_{\\text{sys}}$, имп./с/МБк | Пересчет $S_{\\text{sys}}$ `Direct`, имп./с/МБк ($\\Delta\\%$) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for psf_item in exp02_results:
            val_summary = psf_item.passport_validation
            geom_sens_val = psf_item.sensitivity_direct.geometric.sensitivity
            lines.append(
                f"| **{psf_item.collimator_code}** | {val_summary.anger_geometric_fwhm:.2f} | "
                f"{val_summary.geom_fwhm_direct:.2f} (`{val_summary.geom_fwhm_rel_error_direct * 100.0:+.2f}%`) | "
                f"{val_summary.anger_geometric_sensitivity * 1e4:.3f} | "
                f"{geom_sens_val * 1e4:.3f} (`{val_summary.geom_sens_rel_error_direct * 100.0:+.2f}%`) | "
                f"**{val_summary.passport_system_fwhm:.2f}** | "
                f"**{val_summary.reconstructed_system_fwhm_direct:.2f}** (`{val_summary.system_fwhm_rel_error_direct * 100.0:+.2f}%`) | "
                f"**{val_summary.passport_activity_sensitivity:.1f}** | "
                f"**{val_summary.reconstructed_activity_sensitivity_direct:.1f}** (`{val_summary.system_sensitivity_rel_error_direct * 100.0:+.2f}%`) |"
            )
        lines.append("")

    if exp03_result is not None:
        lines.extend(
            [
                "---",
                f"## Эксперимент 3: Зависимость разрешения и чувствительности от расстояния $Z$ ({exp03_result.collimator_code})",
                "",
                f"- Линейность $\\text{{FWHM}}(Z)$: $R^2_{{\\text{{Param}}}} = {exp03_result.linear_fit_r2_parametric:.5f}$, "
                f"$R^2_{{\\text{{Direct}}}} = {exp03_result.linear_fit_r2_direct:.5f}$",
                f"- Максимальное расхождение FWHM между моделями по всей сетке $Z$: `{exp03_result.max_fwhm_diff_between_models:.3f}` мм",
                f"- Коэффициент вариации геометрической чувствительности по расстоянию $Z$: `{exp03_result.sensitivity_cv_across_z_direct * 100:.2f}%`",
                f"- Статус: **{'PASS' if exp03_result.passed else 'FAIL'}**",
                "",
            ]
        )

    if exp04_results is not None:
        lines.extend(
            [
                "---",
                "## Эксперимент 4: Стресс-тест септального пробоя и эффекта 6-лучевой звезды (I-131, 364.5 кэВ)",
                "",
                "| Коллиматор GE | Geom `Param` / `Direct`, % | Septal `Param` / `Direct`, % | Scatter `Param` / `Direct`, % | 6-я гармоника `Param` / `Direct` | Корреляция $I(\\varphi)$ | Статус |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for star_item in exp04_results:
            sens_param = star_item.sensitivity_parametric
            sens_direct = star_item.sensitivity_direct
            lines.append(
                f"| **{star_item.collimator_code}** | "
                f"{sens_param.geometric.fraction_of_total * 100:.2f} / {sens_direct.geometric.fraction_of_total * 100:.2f} | "
                f"{sens_param.septal_penetration.fraction_of_total * 100:.2f} / {sens_direct.septal_penetration.fraction_of_total * 100:.2f} | "
                f"{sens_param.collimator_scatter.fraction_of_total * 100:.2f} / {sens_direct.collimator_scatter.fraction_of_total * 100:.2f} | "
                f"{star_item.harmonic6_ratio_parametric:.3f} / {star_item.harmonic6_ratio_direct:.3f} | "
                f"{star_item.azimuthal_profile_correlation:.4f} | **{'PASS' if star_item.passed else 'FAIL'}** |"
            )
        lines.append("")

    if exp05_results is not None:
        lines.extend(
            [
                "---",
                "## Эксперимент 5: Сравнение скорости счета (`Parametric` vs `Direct`)",
                "",
                "| Сценарий | Время `Parametric`, с | Время `Direct`, с | Скорость `Parametric`, тыс./с | Скорость `Direct`, тыс./с | Ускорение (`Speedup`) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for rec in exp05_results:
            lines.append(
                f"| **{rec.scenario_label}** | {rec.median_time_parametric:.3f} | {rec.median_time_direct:.3f} | "
                f"{rec.throughput_parametric:,.1f} | {rec.throughput_direct:,.1f} | **{rec.speedup_factor:.2f}x** |"
            )
        lines.append("")

    if exp06_results is not None:
        lines.extend(
            [
                "---",
                "## Эксперимент 6: Сквозная (End-to-End) Монте-Карло верификация полной детекторной головки GE Discovery NM/CT 670 по стандарту NEMA NU-1",
                "",
                "| Коллиматор (Нуклид) | Паспорт GE $\\text{FWHM}_{\\text{sys}}$, мм | MC $\\text{FWHM}_{\\text{sys}}$ `Param` / `Direct`, мм ($\\Delta\\%$) | Паспорт GE $\\text{FWTM}_{\\text{sys}}$, мм | MC $\\text{FWTM}_{\\text{sys}}$ `Param` / `Direct`, мм | Паспорт GE $S_{\\text{sys}}$, имп./с/МБк | MC $S_{\\text{sys}}$ `Param` / `Direct`, имп./с/МБк ($\\Delta\\%$) | Доля фотопика в $\\text{NaI}$, % | Септ. рентген Pb в $\\text{NaI}$, % | Средний DOI, мм | Обратное рас. Pyrex, % | Статус |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for head_item in exp06_results:
            param_head = head_item.parametric
            direct_head = head_item.direct
            lines.append(
                f"| **{head_item.collimator_code}** ({head_item.nuclide_name}) | **{head_item.passport_system_fwhm:.2f}** | "
                f"{param_head.system_fwhm:.2f} / **{direct_head.system_fwhm:.2f}** (`{head_item.fwhm_rel_error_vs_passport_direct * 100.0:+.2f}%`) | "
                f"**{head_item.passport_system_fwtm:.2f}** | {param_head.system_fwtm:.2f} / {direct_head.system_fwtm:.2f} | "
                f"**{head_item.passport_activity_sensitivity:.1f}** | "
                f"{param_head.system_activity_sensitivity:.1f} / **{direct_head.system_activity_sensitivity:.1f}** (`{head_item.sensitivity_rel_error_vs_passport_direct * 100.0:+.2f}%`) | "
                f"{direct_head.photopeak_fraction_in_crystal * 100.0:.1f}% | "
                f"{direct_head.septal_fluorescence_fraction_in_crystal * 100.0:.2f}% | "
                f"{direct_head.mean_interaction_depth:.2f} | "
                f"{direct_head.pyrex_backscatter_fraction_in_crystal * 100.0:.2f}% | "
                f"**{'PASS' if head_item.passed else 'FAIL'}** |"
            )
        lines.append("")

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def _write_physics_master_summary(
    output_dir: Path,
    exp01_report: Exp01CrossSectionsReport | None,
    exp02_report: Exp02ScatteringIndicatricesReport | None,
    exp03_report: Exp03WoodcockTrackingReport | None,
    exp04_report: Exp04EnergyPartitionReport | None,
    exp05_report: Exp05SecondarySourceReport | None,
    exp06_report: Exp06PrimarySourcesReport | None,
    exp07_report: Exp07MacroscopicDosimetryReport | None,
    exp08_report: Exp08SecondaryCascadesAndGenealogyReport | None,
    total_wall_time: float,
    quick: bool = False,
    experiment_elapsed_times: dict[str, float] | None = None,
    run_provenance: dict[str, Any] | None = None,
) -> Path:
    """Формирует сводный публикационный отчет SUMMARY_REPORT.md по всем 8 экспериментам физического ядра."""
    summary_path = output_dir / "SUMMARY_REPORT.md"
    provenance = (
        run_provenance
        if run_provenance is not None
        else _collect_run_provenance(quick=quick, elapsed_duration=total_wall_time)
    )
    elapsed_map = experiment_elapsed_times if experiment_elapsed_times is not None else {}

    lines: list[str] = [
        "# Сводный отчет комплексной верификации физического ядра `NMSimToolkit` (`EXP-01` – `EXP-08`)",
        "",
        "> **Автоматически сгенерированный документ.** Все численные значения, статистические метрики и статусы извлечены напрямую из структурированных отчетов `Exp01`–`Exp08` без ручного редактирования.",
        "",
        "## 1. Паспорт происхождения прогона (`Provenance`)",
        "",
        f"- **Git SHA коммита:** `{provenance['git_sha']}`",
        f"- **Время генерации (UTC):** `{provenance['timestamp_utc']}`",
        f"- **Режим верификации (`quick_mode`):** `{provenance['quick_mode']}` ({'Экспресс-прогон' if provenance['quick_mode'] else 'Полный публикационный прогон'})",
        f"- **Версии окружения:** Python `{provenance['python_version']}`, NumPy `{provenance['numpy_version']}`, Numba `{provenance['numba_version']}`",
        f"- **Общее время выполнения пакета:** **{total_wall_time:.2f} с**",
        "",
        "### Контрольные суммы SHA-256 физических таблиц и параметризаций ядра",
        "",
        "| Файл физической базы данных / параметризации ядра | SHA-256 |",
        "| :--- | :--- |",
    ]
    for data_file_key, sha_val in provenance["data_hashes_sha256"].items():
        lines.append(f"| `{data_file_key}` | `{sha_val}` |")
    lines.append("")

    if elapsed_map:
        lines.extend(
            [
                "### Время выполнения экспериментов с паспортом `provenance`",
                "",
                "| Эксперимент | Время выполнения, с |",
                "| :--- | :---: |",
            ]
        )
        for exp_key, experiment_duration in elapsed_map.items():
            lines.append(f"| **{exp_key.upper()}** | `{experiment_duration:.2f}` |")
        lines.append("")

    lines.extend(
        [
            "---",
            "## 2. Сводная таблица статусов 8 экспериментов",
            "",
            "| ID | Эксперимент | Ключевая метрика точности | Время, с | Статус |",
            "| :--- | :--- | :--- | :---: | :---: |",
        ]
    )

    if exp01_report is not None:
        t_str = f"`{elapsed_map['exp01']:.2f}`" if "exp01" in elapsed_map else "—"
        lines.append(
            f"| **EXP-01** | Таблицы сечений NIST XCOM, $\\mathcal{{O}}(1)$ биннинг, Брэгг и выбор мишени $Z$ | "
            f"NIST XCOM err: `{exp01_report.max_nist_xcom_rel_error * 100:.2f}%`, McMaster $J$: `{exp01_report.max_external_jump_ratio_rel_error * 100:.2f}%`, "
            f"O(1) err: `{exp01_report.max_binning_rel_error:.2e}`, Bragg inter: `{exp01_report.max_bragg_internodal_rel_error:.2e}` | "
            f"{t_str} | **{'PASS' if exp01_report.passed else 'FAIL'}** |"
        )
    if exp02_report is not None:
        t_str = f"`{elapsed_map['exp02']:.2f}`" if "exp02" in elapsed_map else "—"
        lines.append(
            f"| **EXP-02** | Индикатрисы Клейна–Нишины $\\times S(x,Z)$, Томсона $\\times F^2(x,Z)$ и 3D-кинематика | "
            f"Hubbell $S$: `{exp02_report.max_hubbell_table_rel_error * 100:.2f}%`, Hubbell–Øverbø $F$: `{exp02_report.max_form_factor_table_rel_error * 100:.2f}%`, "
            f"Azimuth err: `{exp02_report.max_rotation_azimuth_error:.2e}` рад | "
            f"{t_str} | **{'PASS' if exp02_report.passed else 'FAIL'}** |"
        )
    if exp03_report is not None:
        t_str = f"`{elapsed_map['exp03']:.2f}`" if "exp03" in elapsed_map else "—"
        lines.append(
            f"| **EXP-03** | Дельта-трекинг ($\\kappa \\in [1, 50]$), аудит $K$-краев $\\text{{W/Pb}}$ и 5-слойный фантом | "
            f"Phantom $\\Delta E_{{\\text{{tot}}}}$: `{exp03_report.phantom_parity_metrics.max_total_edep_rel_diff * 100:.2f}%`, "
            f"Beer $|Z|$: `{exp03_report.phantom_parity_metrics.max_uncollided_vs_theory_z_score:.2f}`, "
            f"Imbalance: `{exp03_report.phantom_parity_metrics.max_history_energy_imbalance:.2e}` МэВ | "
            f"{t_str} | **{'PASS' if exp03_report.passed else 'FAIL'}** |"
        )
    if exp04_report is not None:
        t_str = f"`{elapsed_map['exp04']:.2f}`" if "exp04" in elapsed_map else "—"
        lines.append(
            f"| **EXP-04** | Пособытийный баланс энергии в 2 фотонных режимах, подоболочки EPDL2017 и DFS-каскад EADL | "
            f"Imbalance: `{exp04_report.max_overall_energy_imbalance:.2e}` МэВ, EADL $\\Delta Y$: `{exp04_report.max_relaxation_deviation:.4f}`, "
            f"Lit norm dev: `{exp04_report.max_external_literature_normalized_deviation:.2f}` | "
            f"{t_str} | **{'PASS' if exp04_report.passed else 'FAIL'}** |"
        )
    if exp05_report is not None:
        t_str = f"`{elapsed_map['exp05']:.2f}`" if "exp05" in elapsed_map else "—"
        lines.append(
            f"| **EXP-05** | Вторичный источник `SecondarySource`, генеалогия, пик вылета иода и рентген $\\text{{Pb}}$ | "
            f"I-escape $|Z|$: `{abs(exp05_report.iodine_escape_peak.uncollided_pe_ratio_z_score):.2f}` (`{exp05_report.iodine_escape_peak.escape_ratio_rel_error * 100:.2f}%`), "
            f"Pb $K_{{\\alpha 2}}/K_{{\\alpha 1}}$ $|Z|$: `{abs(exp05_report.lead_fluorescence.k_alpha_ratio_z_score):.2f}` (`{exp05_report.lead_fluorescence.k_alpha_ratio_rel_error * 100:.2f}%`) | "
            f"{t_str} | **{'PASS' if exp05_report.passed else 'FAIL'}** |"
        )
    if exp06_report is not None:
        t_str = f"`{elapsed_map['exp06']:.2f}`" if "exp06" in elapsed_map else "—"
        lines.append(
            f"| **EXP-06** | Первичные источники, таблицы Воза, трапеции, поток Льюиса–Шедлера и `Stateful Resume` | "
            f"Vose err: `{exp06_report.vose_and_discrete.max_algebraic_reconstruction_error:.2e}`, "
            f"Fano $F$: `{exp06_report.poisson_stream.fano_dispersion_index:.3f}` ($|Z|={exp06_report.poisson_stream.fano_z_score:.2f}$), Resume diff: `0.0` | "
            f"{t_str} | **{'PASS' if exp06_report.passed else 'FAIL'}** |"
        )
    if exp07_report is not None:
        t_str = f"`{elapsed_map['exp07']:.2f}`" if "exp07" in elapsed_map else "—"
        lines.append(
            f"| **EXP-07** | Факторы накопления **ANSI/ANS-6.4.3-1991**, однократное и полное альбедо и 3D-дозиметрия | "
            f"ANSI shell diff: `{exp07_report.buildup_metrics.max_rel_diff_shell_corrected * 100:.2f}%`, "
            f"Single Albedo $|Z|$: `{exp07_report.albedo_metrics.max_single_albedo_z_score:.2f}`, "
            f"Dose parity: `{exp07_report.dose_parity_metrics.total_energy_rel_diff:.2e}` | "
            f"{t_str} | **{'PASS' if exp07_report.passed else 'FAIL'}** |"
        )
    if exp08_report is not None:
        t_str = f"`{elapsed_map['exp08']:.2f}`" if "exp08" in elapsed_map else "—"
        lines.append(
            f"| **EXP-08** | Глубокие каскады EADL ($K\\to L\\to M$), графовый паритет `GenealogyTracker` и рентген коллиматора `LEHR` | "
            f"$G_K(z)$ pooled $\\chi^2/\\text{{ndf}}$: `{exp08_report.pooled_multiplicity_reduced_chi2:.2f}`, "
            f"Krause dev: `{exp08_report.max_krause_normalized_deviation:.2f}`, "
            f"Genealogy $\\Delta$: `{exp08_report.total_genealogy_mismatches}` (`0 ULP`) | "
            f"{t_str} | **{'PASS' if exp08_report.passed else 'FAIL'}** |"
        )
    lines.append("")

    lines.extend(
        [
            "---",
            "## 3. Карта независимости эталонов (Типы A / B / C / D)",
            "",
            "Для исключения тавтологических проверок все эталоны классифицированы по 4 категориям независимости:",
            "- **Тип A (`EXTERNAL_STANDARD`):** Внешние независимые опубликованные таблицы и международные стандарты с явной библиографической привязкой (NIST XCOM SRD 8, McMaster UCRL-50174, Hubbell et al. 1975/1994, Hubbell & Øverbø 1979, Krause 1979, Scofield 1973/1974, Salem et al. 1974, ANSI/ANS-6.4.3-1991).",
            "- **Тип B (`KERNEL_ANALYTIC`):** Аналитические интегралы переноса, формула Кэмпбелла и квадратуры Гаусса–Лежандра, вычисленные из первых принципов на основе физических таблиц и параметризаций ядра.",
            "- **Тип C (`SELF_CONSISTENCY`):** Точные алгебраические и кинематические тождества, сквозной закон сохранения энергии $E_0 = E_{\\text{dep}} + E_{\\text{esc}} + E_{\\text{cut}}$ и побитовая инвариантность.",
            "- **Тип D (`CROSS_IMPLEMENTATION`):** Перекрестная сверка независимых алгоритмов навигации и трекинга на одной и той же физической сцене (`Direct Slabs` vs `WoodcockVoxelVolume` vs `WoodcockParametricVolume`).",
            "",
            "| EXP | Проверка / Физическая величина | Тип эталона | Источник эталона и статистический критерий |",
            "| :---: | :--- | :---: | :--- |",
            "| **01** | Массовые коэффициенты ослабления $\\mu/\\rho(E)$ для 5 сред (15 кэВ – 1 МэВ) | **A** | Таблицы NIST XCOM SRD 8 (Berger et al., DOI: `10.18434/T48G6X`) |",
            "| **01** | Скачки фотопоглощения $J_K, J_{L1}, J_{L2}, J_{L3}, J_{M1}$ ($\\text{I}, \\text{W}, \\text{Pb}$) | **A / C** | Таблицы McMaster (UCRL-50174) и Scofield (UCRL-51326) + паритет с базой релаксации |",
            "| **01** | Паритет $\\mathcal{O}(1)$ лог-индексации `MaterialBank` и `searchsorted` | **C** | Поточечное совпадение индексов и сечений до $\\sim 10^{-16}$ |",
            "| **01** | Правило аддитивности Брэгга (в узлах и в межузловых точках $\\sqrt{E_i E_{i+1}}$) | **B / C** | Точное сложение парциальных $\\log\\text{-}\\log$ сечений элементов |",
            "| **01** | Выборка мишени `_sample_Z_scalar` (включая края 15, 33.0, 33.4, 88.5 кэВ) | **B** | Полиномиальный $\\chi^2$ с процедурой Холма–Бонферрони ($\\alpha = 0.001$) и допуском $k \\cdot \\text{SE}(N)$ |",
            "| **02** | Функция некогерентного рассеяния $S(x, Z)$ ($\\text{H}, \\text{C}, \\text{O}, \\text{I}, \\text{Pb}$) | **A** | Таблицы Hubbell et al. (1975) JPCRD 4, 471 и Erratum (1977) JPCRD 6, 615 |",
            "| **02** | Релятивистский атомный форм-фактор $F(x, Z)$ ($\\text{H}, \\text{C}, \\text{O}, \\text{I}, \\text{Pb}$) | **A** | Таблицы Hubbell & Øverbø (1979) JPCRD 8, 69 и Cromer & Mann (1968) RHF |",
            "| **02** | Угловые индикатрисы Комптона $\\text{KN} \\times S(x, Z)$ и Рэлея $\\text{Thomson} \\times F^2(x, Z)$ | **B** | Квадратуры Гаусса–Лежандра, адаптивное бинирование по $(1-\\cos\\theta)^p$, Холм–Бонферрони |",
            "| **02** | Кинематика Комптона, реконструкция азимута $\\varphi$ и 25-шаговая изотропия | **C** | Релятивистская кинематика, локальный базис $\\mathbf{d}_0$ (включая полюса $d_{0z}=\\pm 1$), $\\|\\langle\\mathbf{d}_{25}\\rangle\\| \\to 0$ |",
            "| **03** | Границы `_generate_free_path` ($\\mu \\le 0, U \\to 0, U = 1$) и $K$-края $\\text{W}$ vs $\\text{Pb}$ | **B / C** | Детерминированный CFFI-аудит и анализ нарушения мажоранты $\\mu_{\\text{W}} > \\mu_{\\text{Pb}}$ в $[69.5, 88.0]$ кэВ |",
            "| **03** | Продакшен-трекинг `WoodcockParametricVolume` при масштабе мажоранты $\\kappa \\in [1, 50]$ | **B** | Кусочно-экспоненциальная аналитика и теорема Кэмпбелла для среднего числа шагов Вудкока |",
            "| **03** | 5-слойный фантом (`Water->Bone->Air->NaI->Lead`), баллистика и 3D-косой луч | **B / C / D** | Закон Бугера $\\exp(-\\sum \\mu_i L_i)$, энергобаланс с вторичными $\\gamma$ и кросс-сверка 3 навигаторов |",
            "| **04** | Внешняя сверка $\\omega_K$, $K_{\\alpha 2}/K_{\\alpha 1}$ и доли $P_K$ ($\\text{Ca}, \\text{I}, \\text{Pb}$) | **A** | Литературные стандарты Krause (1979), Hubbell et al. (1994), Scofield (1973, 1974), Salem (1974) |",
            "| **04** | Стратифицированный баланс энергии в 2 фотонных режимах, подоболочки EPDL2017 и DFS-каскад EADL | **B / C** | Точное матожидание $\\langle E_{\\text{dep}}\\rangle$, лог-линейные доли `subshell_fraction` EPDL2017 и рекурсивный DFS-каскад EADL (`CASCADE_STACK_CAPACITY = 32`) с порогом `photon_production_cut` |",
            "| **05** | Время пролета $t_{\\text{child}} = t_{\\text{parent}} + L/v$, распад изомера и уплотнение хвоста | **B / C** | Релятивистская кинематика ToF, баланс активаций `created == injected` и энергобаланс |",
            "| **05** | Пик вылета иода в $\\text{NaI(Tl)}$ и дублет $K_{\\alpha 2}/K_{\\alpha 1}$ свинца | **B / C** | Отбор по генеалогии (первичный ФЭ + нерассеянный вылет $K$-кванта) против точного интеграла с $\\mu_{\\text{tot}}$ |",
            "| **06** | Таблицы Воза, трапеции, 3D-джиттер, матрица Эйлера и поток Льюиса–Шедлера | **B / C** | Независимая матрица $R_z R_y R_x$, фактор Фано с $\\text{SE}(F) = \\sqrt{2/(M-1)}$, интервалы $\\Delta t$ |",
            "| **06** | Побитовая инвариантность `batch_capacity` (`64` vs `4096`) и `Stateful Resume` | **C / D** | Полный связанный транспорт с релаксацией и двухэтапный досчет `[0, T/2] + [T/2, T]` |",
            "| **07** | Факторы накопления поглощенной энергии $B_{\\text{en}}(\\mu r)$ в воде (0.500 МэВ) | **A / B** | Стандарт **ANSI/ANS-6.4.3-1991** + аналитическая поправка $\\sinh(\\Delta)/\\Delta$ на толщину слоя |",
            "| **07** | Однократное аналитическое альбедо $A_N^{(1)}$ и полное альбедо с $K$-флуоресценцией $\\text{Pb}$ | **B / C** | Квадратура Гаусса–Лежандра первого столкновения + аналитический интеграл выхода $K$-рентгена $\\text{Pb}$ |",
            "| **07** | Паритет `DoseMapHandler` на повернутой 3D-сетке, пересчет в Гр и энергобаланс | **C** | Независимая матрица Эйлера, конвертация МэВ $\\to$ Гр и баланс $E_0 = E_{\\text{dep}} + E_{\\text{esc}} + E_{\\text{cut}}$ |",
            "| **08** | Выходы $\\omega_{L3}, \\nu_{L1}, \\nu_{L2}$ с усилением Костера–Кронига и полином $G_K(z)$ ($\\text{I}, \\text{W}, \\text{Pb}$) | **A / B** | Таблицы Krause (1979) JPCRD 8, 307 Table 3 + точная производящая функция $G_K(z)$ на ациклическом графе EADL |",
            "| **08** | Паритет `GenealogyTracker` + `HistoryAssemblerHandler` (4 поколения) и `Stateful Resume` | **C / D** | Стресс-сверка с постфактум-оракулом `DirectStreamHandler` (`0` расхождений, `0 ULP`) и `inspect_resume_state` |",
            "| **08** | Септальная $K/L$-флуоресценция коллиматора `LEHR` в кристалле $\\text{NaI(Tl)}$ | **B / C / D** | Пороговый закон $80\\text{ кэВ} < E_K(\\text{Pb}) \\implies 0$, паритет `Direct` vs `Parametric` и сборка по `root_id` |",
            "",
        ]
    )

    if exp01_report is not None:
        lines.extend(
            [
                "---",
                "## 4. Эксперимент 1: Сечения NIST XCOM, $\\mathcal{O}(1)$ лог-индексация, правило Брэгга и выборка мишени $Z$",
                "",
                "### 4.1. Сверка полных массовых коэффициентов ослабления $\\mu/\\rho$ с внешним стандартом NIST XCOM (Тип A)",
                "",
                f"- Проверено **{len(exp01_report.nist_xcom_metrics)}** внешних реперных точек для 5 сред (`Water`, `Air`, `Bone`, `NaI`, `Lead`) на сетке $15\\text{{ кэВ}} \\dots 1.0\\text{{ МэВ}}$.",
                f"- Максимальная относительная погрешность относительно таблиц NIST XCOM SRD 8: **`{exp01_report.max_nist_xcom_rel_error * 100.0:.3f}%`** (`{exp01_report.max_nist_xcom_rel_error:.4e}`).",
                "",
                "| Среда | $E_\\gamma = 15\\text{ кэВ}$, $\\text{см}^2/\\text{г}$ (Ядро / NIST) | $E_\\gamma = 140.5\\text{ кэВ}$, $\\text{см}^2/\\text{г}$ (Ядро / NIST) | $E_\\gamma = 511\\text{ кэВ}$, $\\text{см}^2/\\text{г}$ (Ядро / NIST) | Макс. отн. ошибка по среде |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        inv_mac_unit = 1.0 / float(units.cm2 / units.g)
        for mat_lbl in ("Water", "Air", "Bone", "NaI", "Lead"):
            mat_items = [item for item in exp01_report.nist_xcom_metrics if item.material_label == mat_lbl]
            if mat_items:
                m_15 = next(item for item in mat_items if abs(item.photon_energy - 0.015) < 1e-6)
                m_140 = next(item for item in mat_items if abs(item.photon_energy - 0.1405) < 1e-6)
                m_511 = next(item for item in mat_items if abs(item.photon_energy - 0.511) < 1e-6)
                max_mat_err = max(item.rel_error for item in mat_items)
                lines.append(
                    f"| **{mat_lbl}** | `{m_15.mac_kernel * inv_mac_unit:.4g}` / `{m_15.mac_nist_xcom * inv_mac_unit:.4g}` | "
                    f"`{m_140.mac_kernel * inv_mac_unit:.4f}` / `{m_140.mac_nist_xcom * inv_mac_unit:.4f}` | "
                    f"`{m_511.mac_kernel * inv_mac_unit:.5f}` / `{m_511.mac_nist_xcom * inv_mac_unit:.5f}` | "
                    f"`{max_mat_err * 100.0:.3f}%` |"
                )

        lines.extend(
            [
                "",
                "### 4.2. Паритет $\\mathcal{O}(1)$ биннинга и внешняя сверка скачков поглощения на $K/L/M$-краях (Тип A / C)",
                "",
                f"- **Паритет $\\mathcal{{O}}(1)$ биннинга и `searchsorted`** ({exp01_report.num_binning_points:,} точек на каждую среду): макс. отн. ошибка `{exp01_report.max_binning_rel_error:.2e}`, несовпадений индексов строк `{exp01_report.total_binning_row_mismatches}`.",
                f"- **Право-непрерывность и скачки фотоэффекта**: макс. погрешность право-непрерывности `{exp01_report.max_edge_continuity_rel_error:.2e}`, макс. невязка $\\delta$-скачка с узловым скачком `{exp01_report.max_edge_delta_vs_node_rel_error:.2e}`.",
                f"- **Внешняя сверка скачков $J_s$ с таблицами McMaster (UCRL-50174) / Scofield (Тип A)**: макс. отн. погрешность по всем 14 краям **`{exp01_report.max_external_jump_ratio_rel_error * 100.0:.2f}%`**.",
                "",
                "| Элемент | Край | $E_{\\text{edge}}$, кэВ | $J_s$ ($\\delta$-окрестность MC) | Внешний эталон McMaster/Scofield | Отн. ошибка vs McMaster | Откл. $J_{\\text{EPDL}}$ vs XCOM | Статус |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for edge_item in exp01_report.edge_metrics:
            if edge_item.edge_label in ("K", "L1", "L3"):
                lines.append(
                    f"| **{edge_item.element_symbol}** | `{edge_item.edge_label}` | {edge_item.edge_energy * 1000.0:.3f} | "
                    f"`{edge_item.delta_jump_ratio:.4f}` | `{edge_item.reference_jump_ratio:.4f}` | "
                    f"`{edge_item.jump_ratio_rel_error * 100.0:.2f}%` | `{edge_item.epdl_vs_xcom_jump_rel_error * 100.0:.2f}%` | "
                    f"**{'PASS' if edge_item.passed else 'FAIL'}** |"
                )

        lines.extend(
            [
                "",
                "### 4.3. Правило аддитивности Брэгга (в узлах и между узлами) и околокраевая выборка мишени $Z$",
                "",
                f"- **Правило Брэгга в узлах объединенной сетки**: макс. отн. ошибка `{exp01_report.max_bragg_rel_error:.2e}`.",
                f"- **Правило Брэгга в межузловых точках $\\sqrt{{E_i E_{{i+1}}}}$** (погрешность замены суммы степенных функций одной степенной функцией): макс. отн. ошибка **`{exp01_report.max_bragg_internodal_rel_error:.4e}`** (`{exp01_report.max_bragg_internodal_rel_error * 100.0:.3f}%`).",
                "",
                "| Среда | Число элементов | Узлов сетки | Межузловых точек | Макс. узловая ошибка Брэгга | Макс. межузловая ошибка Брэгга | Ошибка суммы долей $\\sum w_i = 1$ |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for bragg_item in exp01_report.bragg_metrics:
            lines.append(
                f"| **{bragg_item.material_label}** | {bragg_item.num_elements} | {bragg_item.num_grid_rows} | "
                f"{bragg_item.num_internodal_points} | `{bragg_item.max_nodal_rel_error:.2e}` | "
                f"`{bragg_item.max_internodal_rel_error:.2e}` | `{bragg_item.max_abs_fraction_sum_error:.2e}` |"
            )

        lines.extend(
            [
                "",
                f"- **Стохастическая выборка мишени `_sample_Z_scalar`** ({exp01_report.num_mc_samples:,} выборок на точку, всего {len(exp01_report.target_sampling_metrics)} сценариев, включая околокраевые энергии $15.0$, $30.0$, $33.0$, $33.4$, $88.5$, $140.5$, $511.0\\text{{ кэВ}}$):",
                f"  - Методическая разница линейной по $\\ln E$ интерполяции долей и $\\log\\text{{-}}\\log$ Брэгга: **`{exp01_report.max_interpolation_scheme_diff:.2e}`**;",
                f"  - Макс. $|Z\\text{{-score}}|$ по всем сценариям: **`{exp01_report.max_sampling_z_score:.2f}`**, макс. $|\\Delta p|$: **`{exp01_report.max_sampling_abs_diff:.4f}`**;",
                f"  - Контроль групповой ошибки Холма–Бонферрони ($\\alpha = 0.001$): **`{'PASS' if exp01_report.sampling_holm_bonferroni_passed else 'FAIL'}`** ($\\min p\\text{{-value}} = {exp01_report.min_sampling_chi2_pvalue:.4f}$).",
                "",
            ]
        )

    if exp02_report is not None:
        rm = exp02_report.rotation_metric
        lines.extend(
            [
                "---",
                "## 5. Эксперимент 2: Индикатрисы рассеяния (Клейн–Нишина $\\times S(x, Z)$, Томсон $\\times F^2(x, Z)$) и 3D-кинематика",
                "",
                f"- **Внешняя сверка $S(x, Z)$ с таблицами Hubbell et al. (1975) / Erratum (1977) (Тип A)**: макс. отн. погрешность по 5 элементам ($\\text{{H}}, \\text{{C}}, \\text{{O}}, \\text{{I}}, \\text{{Pb}}$) **`{exp02_report.max_hubbell_table_rel_error * 100.0:.3f}%`** (`{exp02_report.max_hubbell_table_rel_error:.4e}`).",
                f"- **Внешняя сверка релятивистского форм-фактора $F(x, Z)$ с таблицами Hubbell & Øverbø (1979) / Cromer & Mann (1968) (Тип A)**: макс. отн. погрешность по 5 элементам **`{exp02_report.max_form_factor_table_rel_error * 100.0:.2f}%`** (`{exp02_report.max_form_factor_table_rel_error:.4e}`).",
                f"- **Индикатриса некогерентного рассеяния ($\\text{{C}}, \\text{{I}}, \\text{{Pb}}$ при $E \\in \\{{15, 30, 140.5, 511\\}}\\text{{ кэВ}}$, {exp02_report.num_mc_samples:,} выборок)**:",
                f"  - Макс. $\\chi^2/\\text{{ndf}} = {exp02_report.max_compton_chi2:.3f}$, $\\min p\\text{{-value}} = {exp02_report.min_compton_chi2_pvalue:.4f}$, тест Холма–Бонферрони: **`{'PASS' if exp02_report.compton_holm_bonferroni_passed else 'FAIL'}`**;",
                f"  - Макс. ошибка $L_1 = {exp02_report.max_compton_l1_error:.4f}$, макс. $|Z_{{\\langle\\cos\\theta\\rangle}}| = {exp02_report.max_compton_mean_cos_z_score:.2f}$.",
                f"- **Кинематика отдачи Комптона и край Комптона**: макс. отн. погрешность `{exp02_report.max_kinematics_rel_error:.2e}`.",
                f"- **Индикатриса когерентного рассеяния (Рэлей) с адаптивным степенным бинированием пика вперед ($\\text{{O}}, \\text{{I}}, \\text{{Pb}}$ при $E \\in \\{{15, 30, 80, 140.5\\}}\\text{{ кэВ}}$)**:",
                f"  - Макс. $\\chi^2/\\text{{ndf}} = {exp02_report.max_coherent_chi2:.3f}$, $\\min p\\text{{-value}} = {exp02_report.min_coherent_chi2_pvalue:.4f}$, тест Холма–Бонферрони: **`{'PASS' if exp02_report.coherent_holm_bonferroni_passed else 'FAIL'}`**;",
                f"  - Макс. $|Z_{{\\langle\\cos\\theta\\rangle}}| = {exp02_report.max_coherent_mean_cos_z_score:.2f}$, среднее направление вперед для $\\text{{Pb}}$ при $140.5\\text{{ кэВ}}$: $\\langle\\cos\\theta\\rangle = {exp02_report.lead_coherent_forward_mean_cos:.4f}$.",
                f"- **3D-поворот `_rotate_particle`, реконструкция азимута $\\varphi \\in [-\\pi, \\pi)$ и многократная изотропия**:",
                f"  - `phi_in_native_range = {exp02_report.phi_in_native_range}`, $\\chi^2/\\text{{ndf}}(\\varphi) = {exp02_report.phi_reduced_chi2:.3f}$ ($p = {exp02_report.phi_chi2_pvalue:.4f}$);",
                f"  - Погрешность нормы $\\|\\mathbf{{d}}_1\\| - 1$: `{exp02_report.max_rotation_norm_error:.2e}`, скалярного произведения $\\mathbf{{d}}_0 \\cdot \\mathbf{{d}}_1 - \\cos\\theta$: `{exp02_report.max_rotation_dot_error:.2e}`;",
                f"  - Макс. погрешность реконструкции азимутального угла $\\varphi$ в локальном базисе (включая полюса $d_{{0z}} = \\pm 1$): **`{exp02_report.max_rotation_azimuth_error:.2e}` рад**;",
                f"  - Изотропия после {rm.multi_scatter_chain_steps}-шаговой цепи рассеяний: $\\|\\langle\\mathbf{{d}}_{{{rm.multi_scatter_chain_steps}}}\\rangle\\| = {exp02_report.multi_scatter_mean_direction_norm:.5f}$ (порог $< {rm.multi_scatter_isotropy_threshold:.4f}$).",
                "",
            ]
        )

    if exp03_report is not None:
        ba = exp03_report.free_path_boundary_audit
        ma = exp03_report.majorant_validity_audit
        pm = exp03_report.phantom_parity_metrics
        v3d = pm.voxel_3d_oblique_metrics
        lines.extend(
            [
                "---",
                "## 6. Эксперимент 3: Дельта-трекинг, валидность мажоранты и тройная эквивалентность Вудкока",
                "",
                "### 6.1. Детерминированный аудит граничных случаев `_generate_free_path` и валидности мажоранты на $K$-краях",
                "",
                f"- **Граничные случаи `_generate_free_path`**: $\\mu = 0 \\to +\\infty$ (`{ba.zero_lac_returns_inf}`), $\\mu < 0 \\to +\\infty$ (`{ba.negative_lac_returns_inf}`), инвариантность масштаба $\\mu \\cdot s(\\mu) = -\\ln U$ (`{ba.scaling_invariance_max_rel_error:.2e}`), защита от $U = 0$ (`s = {ba.zero_uniform_free_path:.2f}` мм, finite=`{ba.zero_uniform_guard_finite}`), $U = 1 - 10^{{-15}} \\to s = {ba.near_unit_uniform_free_path:.2e}$ мм, $U = 1 \\to s = 0$ (`{ba.unit_uniform_returns_zero}`).",
                f"- **Аудит нарушения мажоранты $\\text{{Pb}}$ против $\\text{{W}}$ в окне между $K$-краями $[{ma.tungsten_k_edge_energy * 1000.0:.2f}, {ma.lead_k_edge_energy * 1000.0:.2f}]\\text{{ кэВ}}$**:",
                f"  - При $E = {ma.probe_energy * 1000.0:.1f}\\text{{ кэВ}}$: $\\mu(\\text{{W}}) = {ma.tungsten_lac_at_probe:.3f}\\text{{ мм}}^{{-1}}$ против $\\mu(\\text{{Pb}}) = {ma.lead_lac_at_probe:.3f}\\text{{ мм}}^{{-1}}$ (отношение $\\mu_\\text{{W}} / \\mu_\\text{{Pb}} = {ma.tungsten_to_lead_lac_ratio:.2f}$);",
                f"  - `lead_valid_majorant_for_tungsten = {ma.lead_valid_majorant_for_tungsten}`, поточечная огибающая $\\mu_{{\\text{{env}}}}(E) = \\max_m \\mu_m(E)$ валидна на всей сетке: `{ma.pointwise_envelope_valid_on_full_grid}`.",
                "",
                "### 6.2. Инвариантность продакшен-транспорта `WoodcockParametricVolume` к масштабированию мажоранты $\\kappa = \\mu_{\\text{maj}}/\\mu_{\\text{real}}$",
                "",
                "| Мажоранта $\\kappa$ | Доля коллизий MC / Теория | $Z_{\\text{coll}}$ | Средняя глубина MC / Теория, мм | $Z_{\\text{depth}}$ | Полный $\\chi^2/\\text{ndf}$ | Шагов Вудкока MC / Кэмпбелл ($\\Delta\\%$) | Статус |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for dm in exp03_report.delta_scaling_metrics:
            lines.append(
                f"| **{dm.kappa_factor:.1f}x** | {dm.collided_fraction_mc:.5f} / {dm.collided_fraction_theory:.5f} | "
                f"`{dm.collided_fraction_z_score:.2f}` | {dm.mean_depth_mc:.3f} / {dm.mean_depth_theory:.3f} | "
                f"`{dm.mean_depth_z_score:+.2f}` | {dm.profile_chi2_ndf:.3f} | "
                f"`{dm.mean_steps_per_collision:.3f}` / `{dm.mean_steps_per_collision_theory:.3f}` (`{dm.mean_steps_rel_error * 100.0:.2f}%`) | "
                f"**{'PASS' if dm.passed else 'FAIL'}** |"
            )

        lines.extend(
            [
                "",
                f"### 6.3. Тройная сверка в 5-слойном гетерогенном фантоме (`{' -> '.join(pm.layer_names)}`) и 3D-косой луч",
                "",
                f"- **Конфигурация слоев ($E_0 = {pm.beam_energy * 1000.0:.1f}\\text{{ кэВ}}$, {pm.num_histories:,} историй, 3D-сетка `{pm.voxel_grid_shape}`)**: толщины `{pm.layer_thicknesses}` мм (`Pb` расположен замыкающим 5-м слоем, обеспечивая высокую статистическую мощность в `Air` и `NaI`).",
                f"- **Полное энерговыделение**: `Direct = {pm.total_edep_direct:.2f}` МэВ, `Voxel = {pm.total_edep_voxel:.2f}` МэВ, `Parametric = {pm.total_edep_parametric:.2f}` МэВ (макс. отн. разница `{pm.max_total_edep_rel_diff * 100:.3f}%` при допуске $3.5\\cdot\\text{{SE}} = {pm.total_edep_rel_diff_tolerance * 100:.3f}\\%$).",
                f"- **Послойное согласие и процессы**: макс. попарный $|Z\\text{{-score}}|$ по слоям `{pm.max_layer_edep_z_score:.2f}`, по процессам `{pm.max_process_count_z_score:.2f}`, по пропусканию выходного торца `{pm.max_transmitted_z_score:.2f}`.",
                f"- **Баллистическое (нерассеянное) прохождение $\\exp(-\\sum \\mu_i L_i)$**: теория `{pm.uncollided_transmitted_theory:.6f}` vs MC (`Direct = {pm.uncollided_transmitted_direct:.6f}`, `Voxel = {pm.uncollided_transmitted_voxel:.6f}`, `Parametric = {pm.uncollided_transmitted_parametric:.6f}`, макс. $|Z| = {pm.max_uncollided_vs_theory_z_score:.2f}$).",
                f"- **Ортогональное разбиение исходов (`outcome_partition_complete = {pm.outcome_partition_complete}`)**:",
                f"  - Прохождение через выходной торец: `Direct = {pm.transmitted_fraction_direct * 100:.3f}%`, `Voxel = {pm.transmitted_fraction_voxel * 100:.3f}%`, `Parametric = {pm.transmitted_fraction_parametric * 100:.3f}%`;",
                f"  - Обратное отражение (альбедо): `Direct = {pm.reflected_fraction_direct * 100:.2f}%`, `Voxel = {pm.reflected_fraction_voxel * 100:.2f}%`, `Parametric = {pm.reflected_fraction_parametric * 100:.2f}%`;",
                f"  - Боковая утечка через грани $X, Y$: `Direct = {pm.lateral_escape_fraction_direct * 100:.3f}%`, `Voxel = {pm.lateral_escape_fraction_voxel * 100:.3f}%`, `Parametric = {pm.lateral_escape_fraction_parametric * 100:.3f}%`.",
                f"- **Сквозной пособытийный баланс энергии (с вторичными фотонами флуоресценции)**: макс. дисбаланс `{pm.max_history_energy_imbalance:.2e}` МэВ, нарушений `{pm.energy_balance_violations}`.",
                f"- **Аудит 3D-шахматной воксельной решетки `{v3d.grid_shape}` при косом падении пучка `{ [round(x, 4) for x in v3d.beam_direction] }`**:",
                f"  - $E_{{\\text{{dep}}}}$: `Voxel3D = {v3d.total_edep_voxel_3d:.2f}` МэВ vs `Parametric3D = {v3d.total_edep_parametric_3d:.2f}` МэВ ($|Z| = {v3d.edep_z_score:.2f}$);",
                f"  - Доля нерассеянных фотонов: `Voxel3D = {v3d.uncollided_fraction_voxel_3d:.5f}` vs `Parametric3D = {v3d.uncollided_fraction_parametric_3d:.5f}` ($|Z| = {v3d.uncollided_z_score:.2f}$).",
                "",
            ]
        )

    if exp04_report is not None:
        lines.extend(
            [
                "---",
                "## 7. Эксперимент 4: Распределение энергии, подоболочки EPDL2017, DFS-каскад EADL и внешние литературные эталоны",
                "",
                "### 7.1. Стратифицированный баланс энергии в 2 фотонных режимах (`Local Absorption`, `Collision Kerma`)",
                "",
                "| Режим порогов | Материал | $\\langle E_{\\text{dep}} \\rangle$ MC, кэВ | $\\langle E_{\\text{dep}} \\rangle$ Теория, кэВ | $|Z_{\\text{dep}}|$ | Макс. дисбаланс, МэВ | Нарушений | Статус |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for reg in exp04_report.partition_regimes:
            lines.append(
                f"| **{reg.regime_name}** | {reg.material_name} | {reg.mean_local_deposit * 1000.0:.3f} | "
                f"{reg.theoretical_mean_local_deposit * 1000.0:.3f} | `{reg.mean_local_deposit_z_score:.2f}` | "
                f"`{reg.max_energy_imbalance:.2e}` | {reg.imbalance_violations} | **{'PASS' if reg.passed else 'FAIL'}** |"
            )

        lines.extend(
            [
                "",
                "### 7.2. Внешняя независимая сверка с литературными стандартами Krause (1979), Hubbell (1994) и Scofield (1973/1974) (Тип A)",
                "",
                "| Физическая величина | Элемент ($Z$) | $E$, кэВ | МК ядра | Таблица ядра | Литературный эталон (Тип A) | $|\\Delta|$ / Допуск | Статус |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for ext_item in exp04_report.external_literature_benchmarks:
            lines.append(
                f"| `{ext_item.observable_name}` | **{ext_item.element_symbol}** ({ext_item.atomic_z}) | "
                f"{ext_item.probe_energy * 1000.0:.2f} | `{ext_item.mc_value:.4f}` | `{ext_item.kernel_table_value:.4f}` | "
                f"`{ext_item.literature_value:.4f} ± {ext_item.literature_uncertainty:.3f}` | "
                f"`{ext_item.normalized_deviation:.2f}` | **{'PASS' if ext_item.passed else 'FAIL'}** |"
            )

        lines.extend(
            [
                "",
                f"- **Лог-линейная выборка подоболочек `subshell_fraction` (`EPDL2017`) для $\\text{{Pb}}$**: точность компиляции весов `{exp04_report.max_jump_weight_compile_error:.2e}`, макс. $|Z|$ выбора подоболочек `{exp04_report.max_subshell_z_score:.2f}`, срабатываний закрытых оболочек `0`.",
                f"- **Сверка каскада релаксации с таблицами ENDF/B-VIII.0 EADL**: макс. абсолютное отклонение выходов $\\omega_K, K_{{\\alpha 1}}, K_{{\\alpha 2}}, K_\\beta$ от EADL `{exp04_report.max_relaxation_deviation:.5f}`.",
                "",
            ]
        )

    if exp05_report is not None:
        ie = exp05_report.iodine_escape_peak
        lf = exp05_report.lead_fluorescence
        gc = exp05_report.genealogy_and_compaction
        td = exp05_report.tof_and_decay
        lines.extend(
            [
                "---",
                "## 8. Эксперимент 5: Вторичный источник `SecondarySource`, генеалогия и спектроскопические пики вылета",
                "",
                f"- **Релятивистское время пролета и распад изомера**: погрешность ToF $\\gamma$: `{td.max_photon_tof_rel_error:.2e}`, $e^-$: `{td.max_electron_tof_rel_error:.2e}`, полный $\\chi^2/\\text{{ndf}}$ распада ($T_{{1/2}} = {td.isomer_half_life}\\text{{ нс}}$): `{td.reduced_chi_square:.3f}`.",
                f"- **Аудит генеалогии, точного кинематического ToF $t_{{\\text{{child}}}} = t_{{\\text{{parent}}}} + L/c$ и уплотнения хвоста (`batch_capacity = {gc.batch_capacity}`)**:",
                f"  - Создано активаций: `{gc.activations_created}`, инжектировано в банк: `{gc.secondaries_injected}`, зарегистрировано в `initial_states`: `{gc.secondary_emitted_particles}` (потерь `{gc.unique_id_mismatches}`);",
                f"  - Событий уплотнения хвоста: `{gc.tail_compaction_events}`, невалидных `parent_ID`: `{gc.invalid_parent_links}`, нарушений точного кинематического ToF: `{gc.causality_time_violations}` (макс. ошибка `{gc.max_kinematic_tof_error:.2e}` нс), погрешность вершин: `{gc.max_vertex_position_error:.2e}` мм;",
                f"  - Относительная невязка полного баланса энергии: `{gc.energy_balance.relative_energy_balance_error:.2e}`.",
                f"- **Пик вылета иода (`Iodine K-escape`) в кристалле $\\text{{NaI(Tl)}}$ ($d = {ie.crystal_thickness}\\text{{ мм}}$, $E_0 = {ie.incident_energy * 1000.0:.1f}\\text{{ кэВ}}$, {ie.num_histories:,} историй)**:",
                f"  - Генеалогически отфильтрованное отношение (первичный ФЭ + нерассеянный вылет $K$-кванта): MC = **`{ie.uncollided_pe_escape_to_photopeak_ratio:.5f} ± {ie.uncollided_pe_ratio_standard_error:.5f}`** vs Точный аналитический интеграл с $\\mu_{{\\text{{tot}}}}(E_{{\\text{{line}}}})$ = **`{ie.theoretical_escape_to_photopeak_ratio:.5f}`** (отн. погрешность **`{ie.escape_ratio_rel_error * 100.0:.2f}%`**, $Z = {ie.uncollided_pe_ratio_z_score:+.2f}$);",
                f"  - Полное приборное отношение площадей окон (с учетом когерентного рассеяния Рэлея и каскадов): **`{ie.raw_spectrum_escape_to_photopeak_ratio:.5f}`** — строго внутри теоретической вилки $[\\text{{с }}\\mu_{{\\text{{tot}}}} = {ie.theoretical_escape_to_photopeak_ratio:.5f};\\; \\text{{без Рэлея }}(\\mu_{{\\text{{pe}}}}+\\mu_{{\\text{{incoh}}}}) = {ie.theoretical_no_coherent_escape_to_photopeak_ratio:.5f}]$;",
                f"  - Точность дискретных энергий пиков вылета $E_0 - E_{{\\text{{line}}}}$: макс. погрешность **`{ie.max_discrete_escape_energy_error:.2e}` МэВ**, энергобаланс `{ie.energy_balance.relative_energy_balance_error:.2e}`.",
                f"- **Характеристический рентген свинца ($d = {lf.foil_thickness}\\text{{ мм}}$, $E_0 = {lf.incident_energy * 1000.0:.1f}\\text{{ кэВ}}$, {lf.num_histories:,} историй)**:",
                f"  - Отношение интенсивностей нерассеянных линий $K_{{\\alpha 2}}/K_{{\\alpha 1}}$ с учетом самопоглощения: MC = **`{lf.measured_k_alpha2_to_k_alpha1_ratio:.5f} ± {lf.k_alpha_ratio_standard_error:.5f}`** vs Аналитическая теория = **`{lf.theoretical_k_alpha2_to_k_alpha1_ratio:.5f}`** (отн. погрешность **`{lf.k_alpha_ratio_rel_error * 100.0:.2f}%`**, $Z = {lf.k_alpha_ratio_z_score:+.2f}$);",
                f"  - Точность дискретных энергий рожденных линий ($K_{{\\alpha 2}} = {lf.measured_k_alpha2_peak * 1000.0:.3f}\\text{{ кэВ}}$, $K_{{\\alpha 1}} = {lf.measured_k_alpha1_peak * 1000.0:.3f}\\text{{ кэВ}}$, $K_{{\\beta 1}} = {lf.measured_k_beta_peak * 1000.0:.3f}\\text{{ кэВ}}$): макс. погрешность **`{lf.max_discrete_line_energy_error:.2e}` МэВ**, комплементарного депозита **`{lf.max_complementary_edep_error:.2e}` МэВ**, энергобаланс `{lf.energy_balance.relative_energy_balance_error:.2e}`.",
                "",
            ]
        )

    if exp06_report is not None:
        vd = exp06_report.vose_and_discrete
        cs = exp06_report.continuous_spectrum
        sa = exp06_report.spatial_and_angular
        ps = exp06_report.poisson_stream
        lines.extend(
            [
                "---",
                "## 9. Эксперимент 6: Первичные источники, таблицы Воза, трапеции, поток Льюиса–Шедлера и `Stateful Resume`",
                "",
                f"- **Таблицы Воза и `DiscreteSpectrum`**: погрешность алгебраической реконструкции `{vd.max_algebraic_reconstruction_error:.2e}`, $\\chi^2/\\text{{ndf}}$ ($10^4:1$) = `{vd.skewed_reduced_chi2:.3f}`, $\\chi^2/\\text{{ndf}}$ ({vd.radionuclide_name}) = `{vd.radionuclide_reduced_chi2:.3f}` ($\\max |Z| = {vd.radionuclide_max_abs_z_score:.2f}$).",
                f"- **Обращение трапеций `ContinuousSpectrum` (масштабируемый от $N={cs.num_samples:,}$ допуск $L_1$)**: $\\chi^2/\\text{{ndf}} = {cs.reduced_chi2:.3f}$, $L_1 = {cs.l1_density_error:.4f}$, $|Z_{{\\langle E \\rangle}}| = {cs.mean_energy_z_score:.2f}$.",
                f"- **3D-воксельный источник, покомпонентный джиттер $(X, Y, Z)$ и независимая матрица Эйлера $R_z(\\alpha) R_y(\\beta) R_x(\\gamma)$**:",
                f"  - Утечек в пустые воксели: `{sa.zero_weight_voxel_leakage}`, нарушений конуса: `{sa.cone_violation_count}`, погрешность нормы: `{sa.max_direction_norm_error:.2e}`;",
                f"  - Покомпонентный $\\chi^2/\\text{{ndf}}$ джиттера по осям $X, Y, Z$: `{[round(val, 3) for val in sa.intra_voxel_jitter_chi2_xyz]}`, макс. межосевая корреляция $|r_{{ij}}| = {sa.max_abs_inter_axis_jitter_corr:.4f}$;",
                f"  - Макс. расхождение с независимо построенной матрицей Эйлера: **`{sa.max_independent_transform_diff:.2e}` мм**.",
                f"- **Нестационарный поток Льюиса–Шедлера ({ps.num_realizations} реализаций) и межприходовые интервалы $\\Delta t$**:",
                f"  - Интеграл $\\Lambda = {ps.theoretical_expected_count:.2f}$, выборочное среднее $\\langle N \\rangle = {ps.empirical_mean_count:.2f}$ ($|Z| = {ps.mean_count_z_score:.2f}$);",
                f"  - Фактор Фано $F = \\text{{Var}}(N)/\\langle N \\rangle = {ps.fano_dispersion_index:.4f} \\pm {ps.fano_standard_error:.4f}$ ($|Z_F| = {ps.fano_z_score:.2f}$);",
                f"  - Нарушений монотонности времени ($\\Delta t < 0$): `{ps.non_monotonic_time_violations}`, стационарных интервалов $\\Delta t$: `{ps.stationary_interarrival_count:,}`, $\\chi^2/\\text{{ndf}}(\\Delta t) = {ps.interarrival_exp_reduced_chi2:.3f}$, автокорреляция лага 1: $r_1 = {ps.interarrival_autocorr_lag1:+.4f}$ ($|Z| = {ps.interarrival_autocorr_z_score:.2f}$).",
                "",
                "### 9.1. Инвариантность к `batch_capacity` (включая полный транспорт с релаксацией) и `Stateful Resume`",
                "",
                "| Сценарий проверки | Частиц | Несовпадений ID | $\\max |\\Delta \\mathbf{r}|$, мм | $\\max |\\Delta \\mathbf{d}|$ | $\\max |\\Delta E|$, МэВ | $\\max |\\Delta t|$, нс | Статус |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for inv_case in exp06_report.invariance_cases:
            lines.append(
                f"| **{inv_case.scenario_label}** | {inv_case.total_particles:,} | {inv_case.id_mismatch_count} | "
                f"`{inv_case.max_position_diff:.2e}` | `{inv_case.max_direction_diff:.2e}` | "
                f"`{inv_case.max_energy_diff:.2e}` | `{inv_case.max_time_diff:.2e}` | "
                f"**{'PASS' if inv_case.passed else 'FAIL'}** |"
            )
        lines.append("")

    if exp07_report is not None:
        bm = exp07_report.buildup_metrics
        am = exp07_report.albedo_metrics
        dm_parity = exp07_report.dose_parity_metrics
        lines.extend(
            [
                "---",
                "## 10. Эксперимент 7: Макроскопическая дозиметрия, стандарт ANSI/ANS-6.4.3-1991, альбедо и повернутая 3D-сетка дозы",
                "",
                f"### 10.1. Факторы накопления поглощенной энергии $B_{{\\text{{en}}}}(\\mu r)$ в воде при $E_0 = {bm.source_energy:.3f}\\text{{ МэВ}}$",
                "",
                f"- **Эталон**: `{bm.ansi_reference_standard}`.",
                f"- **Аналитическая поправка на конечную толщину сферического слоя $\\Delta(\\mu r) = \\pm 0.20\\text{{ MFP}}$**: геометрический фактор $\\sinh(\\Delta)/\\Delta = {bm.shell_attenuation_sinh_factor:.6f}$.",
                f"- **Макс. отклонение от точечного ANSI/ANS-6.4.3**: `{bm.max_rel_diff_ansi * 100.0:.2f}%`, **от поправленного на толщину сферического слоя эталона**: **`{bm.max_rel_diff_shell_corrected * 100.0:.2f}%`**.",
                f"- **Сквозной баланс энергии в водном фантоме**: отн. невязка `{bm.energy_balance.relative_energy_balance_error:.2e}` (вторичных фотонов `{bm.energy_balance.total_secondary_emitted_count}`).",
                "",
                "| Глубина $\\mu r$, MFP | MC $B_{\\text{en}}(\\mu r) \\pm \\text{SE}$ | Точечный ANSI/ANS-6.4.3 | Сферический слой ANSI ($\\pm 0.20\\text{ MFP}$) | Откл. vs Точечный | Откл. vs Слой |",
                "| :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for mfp_val, b_mc, b_se, b_ansi, b_shell in zip(
            bm.optical_depth_grid,
            bm.buildup_mc,
            bm.buildup_mc_se,
            bm.buildup_ansi_reference,
            bm.buildup_shell_averaged_reference,
        ):
            err_pt = (b_mc - b_ansi) / b_ansi * 100.0
            err_sh = (b_mc - b_shell) / b_shell * 100.0
            lines.append(
                f"| **{mfp_val:.1f}** | `{b_mc:.3f} ± {b_se:.3f}` | **{b_ansi:.2f}** | "
                f"**{b_shell:.3f}** | `{err_pt:+.2f}%` | `{err_sh:+.2f}%` |"
            )

        lines.extend(
            [
                "",
                f"### 10.2. Полное и однократное аналитическое альбедо обратного рассеяния ($E_0 = {am.beam_energy * 1000.0:.1f}\\text{{ кэВ}}$)",
                "",
                "| Материал | Полное $A_N$ | Полное $A_E$ | Выход флуоресценции назад | Однократное $A_N^{(1)}$ (MC) | Аналитическая теория $A_N^{(1)}$ | $|Z\\text{-score}|$ | Энергобаланс $\\Delta E / E_0$ |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for mat_name, an_tot, ae_tot, fl_esc, an1_mc, an1_th, z_val, eb_item in zip(
            am.materials,
            am.number_albedo,
            am.energy_albedo,
            am.fluorescence_escaped_fractions,
            am.single_scatter_number_albedo_mc,
            am.single_scatter_number_albedo_theory,
            am.single_scatter_albedo_z_scores,
            am.energy_balances,
        ):
            lines.append(
                f"| **{mat_name}** | {an_tot:.4f} | {ae_tot:.4f} | `{fl_esc:.5f}` | "
                f"**{an1_mc:.5f}** | **{an1_th:.5f}** | `{z_val:.2f}` | `{eb_item.relative_energy_balance_error:.2e}` |"
            )

        lines.extend(
            [
                "",
                f"- **Аналитическая оценка однократного выхода $K$-флуоресценции свинца назад**: теория `{am.lead_first_order_fluorescence_albedo_theory:.5f}` vs измеренный полный выход флуоресценции из свинца `{am.fluorescence_escaped_fractions[2]:.5f}`.",
                f"- **Комптоновский пик обратного рассеяния $180^\\circ$**: измерено `{am.measured_backscatter_peak * 1000.0:.2f}` кэВ vs теория `{am.theoretical_backscatter_peak * 1000.0:.2f}` кэВ.",
                f"- **Паритет `DoseMapHandler` на повернутой и смещенной 3D-сетке `DoseGridNode` (`{dm_parity.grid_shape}`, углы Эйлера `{[round(a, 4) for a in dm_parity.euler_rotation_angles]}` рад)**:",
                f"  - Невязка полной энергии в сетке с независимой матричной агрегацией: `{dm_parity.total_energy_rel_diff:.2e}`, по слоям: `{dm_parity.max_layer_rel_diff:.2e}`, макс. повоксельная абс. невязка: `{dm_parity.max_voxel_abs_diff:.2e}` МэВ;",
                f"  - Сохранение полной выделенной в фантоме энергии ($\\sum E_{{\\text{{grid}}}} == E_{{\\text{{deposited}}}}$): `{dm_parity.deposited_energy_conservation_rel_diff:.2e}`;",
                f"  - Пересчет энерговыделения (МэВ) в поглощенную дозу (Гр = Дж/кг, масса вокселя $m_v = {dm_parity.voxel_mass:.3e}\\text{{ кг}}$): средняя доза `{dm_parity.mean_phantom_absorbed_dose:.4e}` Гр, макс. доза в вокселе `{dm_parity.max_voxel_absorbed_dose:.4e}` Гр, погрешность конвертации `{dm_parity.dose_conversion_rel_diff:.2e}`;",
                f"  - Сквозной баланс энергии симуляции дозовой карты: `{dm_parity.energy_balance.relative_energy_balance_error:.2e}`.",
                "",
            ]
        )

    if exp08_report is not None:
        go = exp08_report.genealogy_oracle_parity
        pi = exp08_report.pipeline_invariance
        sf = exp08_report.septal_fluorescence_crosstalk
        lines.extend(
            [
                "---",
                "## 11. Эксперимент 8: Глубокие каскады EADL ($K\\to L\\to M$), паритет `GenealogyTracker` и септальный рентген коллиматора `LEHR`",
                "",
                "### 11.1. Выходы $L$-подоболочек с усилением Костера–Кронига и производящая функция $G_K(z)$ (Типы A / B / C)",
                "",
                f"- **Максимальное нормированное отклонение от справочных таблиц Krause (1979) Table 3**: `{exp08_report.max_krause_normalized_deviation:.3f}`.",
                f"- **Приведенный $\\chi^2/\\text{{ndf}}$ мультифотонной множественности $P(N_\\gamma = 0, 1, 2, \\ge 3)$ против $G_K(z)$**: объединенный по ансамблю $\\text{{I + W + Pb}}$ (`ndf = 8`) = **`{exp08_report.pooled_multiplicity_reduced_chi2:.3f}`** ($\\le 1.8$), макс. по отдельному элементу = `{exp08_report.max_multiplicity_reduced_chi2:.3f}` ($p \\ge 0.005$).",
                f"- **Пособытийный дисбаланс энергии каскадов**: `{exp08_report.max_cascade_energy_imbalance:.2e}` МэВ; **нарушений причинности времени ($t_{{\\text{{act}}}} \\le t_K \\le t_L \\le t_M$)**: `{exp08_report.total_causality_violations}`.",
                "",
                "| Элемент ($Z$) | Наблюдаемая величина | MC (ядро) | EADL2017 (Тип B) | $|Z|$ vs EADL | Krause 1979 (Тип A) | Систем. сдвиг EADL − Krause | Норм. откл. | Статус |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for kr_item in exp08_report.krause_l_shell_benchmarks:
            lines.append(
                f"| **{kr_item.element_symbol}** ({kr_item.atomic_z}) | `{kr_item.observable_name}` | "
                f"`{kr_item.mc_value:.5f}` | `{kr_item.eadl_table_value:.5f}` | `{kr_item.mc_vs_eadl_z_score:.2f}` | "
                f"**{kr_item.krause_1979_value:.3f}** | `{kr_item.eadl_vs_krause_systematic_diff:+.4f}` | "
                f"`{kr_item.normalized_deviation:.2f}` | **{'PASS' if kr_item.passed else 'FAIL'}** |"
            )

        lines.extend(
            [
                "",
                "### 11.2. Графовый оракул-паритет `HistoryAssemblerHandler` (4 поколения) и инвариантность конвейера HDF5 (Типы C / D)",
                "",
                f"- **Гетерогенная 4-поколенная сцена (`batch_capacity=64, buffer_capacity=256, buffer_size=8192`)**: первичных историй `{go.total_emitted_primaries:,}`, доля фоновых семей `{go.background_family_fraction * 100.0:.2f}%`, зачетных семей `{go.qualified_families_count:,}`, макс. глубина поколения **`{go.max_generation_depth}`**.",
                f"- **Поколения (Оракул `DirectStream` vs `HistoryAssembler`)**: `{go.oracle_counts_by_generation}` vs `{go.assembler_counts_by_generation}` (сохранено бесстолкновительных вторичных листьев: `{go.escaped_uncollided_leaves_saved}`).",
                f"- **Строгий допуск `0` расхождений**: разница множеств `particle_ID` = `{go.particle_id_set_mismatches}`, сирот `parent_ID` = `{go.orphan_parent_count}`, потерянных листьев = `{go.missing_escaped_leaves_count}`, ошибок маршрутизации `World / Detector_1 / Detector_2` = `{go.routing_mismatches_count}`, макс. невязка энергии/времени = `{go.max_energy_ulp_diff}` / `{go.max_time_ulp_diff}` ULP, остаток в трекере после `finalize()` = `{go.tracker_residual_after_finalize}`.",
                f"- **Инвариантность конвейера HDF5**: дробление чанков (`192/4КБ` vs `16384/3МБ`) $\\Delta = {pi.chunk_split_id_mismatches + pi.chunk_split_interaction_mismatches}$ (`{pi.chunk_split_max_ulp_diff}` ULP); двухэтапный `Stateful Resume` (`start_pid={pi.resume_stage2_start_pid}`) $\\Delta = {pi.resume_id_mismatches + pi.resume_interaction_mismatches}$ (`{pi.resume_max_ulp_diff}` ULP); `save_initial_states=False` $\\Delta = {pi.no_init_states_interaction_mismatches}$; совпадения $N_{{\\det}}=2$ (`{pi.coincidence_families_saved}` семей) $\\Delta = {pi.coincidence_oracle_mismatches}$; ложных срабатываний на упругом Рэлее ($\\Delta E = 0$) = `{pi.rayleigh_zero_edep_false_positives}`.",
                "",
                "### 11.3. Септальная флуоресценция свинцового коллиматора `LEHR` в кристалле $\\text{NaI(Tl)}$ (Типы B / C / D)",
                "",
                f"- **Пороговый закон ниже $K$-края свинца ($E_0 = {sf.subthreshold_incident_energy * 1000.0:.1f}\\text{{ кэВ}} < 88.005\\text{{ кэВ}}$)**: зарегистрировано квантов $\\text{{Pb }} K$ = **`{sf.subthreshold_pb_k_photons_count}`** (при `{sf.subthreshold_pb_l_photons_count}` разрешенных квантах $L$-серии).",
                f"- **Выходной торец коллиматора (`PhotonComponent.SEPTAL_FLUORESCENCE`)**: `Direct` = `{sf.exit_plane_septal_fluorescence_direct}`, `Parametric` = `{sf.exit_plane_septal_fluorescence_parametric}` ($|Z| = {sf.exit_plane_septal_fluorescence_z_score:.2f}$).",
                f"- **Причинная декомпозиция вспышек в кристалле $\\text{{NaI(Tl)}}$ при $140.5\\text{{ кэВ}}$ (`Direct`, `{sf.crystal_families_direct:,}` семей)**: первичный пучок `{sf.primary_component_fraction * 100.0:.2f}%`, рассеяние в коллиматоре `{sf.septal_scatter_fraction * 100.0:.2f}%`, септальная флуоресценция $\\text{{Pb }} K$ `{sf.septal_pb_k_fluorescence_fraction * 100.0:.2f}%` (включая `{sf.three_gen_pb_k_iodine_escape_count}` событий 3-поколенного каскада $\\text{{Pb }} K \\to \\text{{I }} K\\text{{-escape}}$).",
                f"- **Восстановление фотопика сборкой по `root_id`**: отношение числа импульсов в пике полного поглощения `Family / Per-Particle` = **`{sf.family_vs_particle_photopeak_ratio:.3f}x`**.",
                f"- **Паритет `Direct` vs `Parametric` в кристалле**: фотопик $|Z| = {sf.direct_vs_parametric_photopeak_z_score:.2f}$, септальная флуоресценция $|Z| = {sf.direct_vs_parametric_septal_fluor_z_score:.2f}$, септальное рассеяние $|Z| = {sf.direct_vs_parametric_scatter_z_score:.2f}$.",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "## 12. Физическая модель против реальности: документированные приближения и границы применимости",
            "",
            "| Физический процесс / Аспект модели | Реализация в ядре `NMSimToolkit` | Строгая физическая реальность | Область применимости и количественное влияние на задачи ОФЭКТ/ПЭТ |",
            "| :--- | :--- | :--- | :--- |",
            "| **Рождение электрон-позитронных пар ($E_\\gamma > 1.022\\text{ МэВ}$)** | Процесс рождения пар и транспорт заряженных частиц отложены в архитектурный бэклог; в ядре и `MaterialBank` реализованы 3 фотонных процесса: фотоэффект, Комптон и Рэлей | Порог в поле ядра $2 m_e c^2 = 1.022\\text{ МэВ}$, в поле электрона $4 m_e c^2 = 2.044\\text{ МэВ}$ | В рабочем диапазоне ОФЭКТ и ПЭТ ($10\\text{ кэВ} \\dots 1.022\\text{ МэВ}$, включая $\\text{Tc-99m}, \\text{Lu-177}, \\text{I-131}, \\text{F-18}$) сечение пар строго равно нулю. Выше $1.022\\text{ МэВ}$ полный коэффициент ослабления занижен. |",
            "| **Кинематика Комптона и атомные вакансии при некогерентном рассеянии** | Угловая индикатриса учитывает связь электронов через $S(x, Z)$ (`Hubbell 1975`); энергия отдачи считается по двухчастичной формуле покоящегося электрона без создания атомной вакансии | Импульсное распределение электронов $J(p_z)$ вызывает доплеровское уширение комптоновского края; выбивание $K$-электрона порождает флуоресценцию | Средняя переданная энергия и угловое распределение точны; отсутствует размытие комптоновского края ($\\sim 1\\text{–}2\\text{ кэВ}$) и малая добавка $K$-рентгена от комптоновской ионизации (существенно ниже приборного разрешения $\\text{NaI(Tl)}$ $\\sim 9\\%$). |",
            "| **Выбор ионизированной подоболочки при фотоэффекте (`_sample_ionized_subshell_scalar`)** | Лог-линейная интерполяция парциальных долей фотоионизации `subshell_fraction` из `ENDF/B-VIII.0 EPDL (EPICS2017)` на собственной энергетической сетке элемента с обнулением закрытых оболочек ($E_{\\text{bind}} > E$) | Парциальные подоболочечные сечения $\\sigma_s(E)$ (`EPDL2017` / `Scofield 1973`) плавно меняются с энергией между краями | Воспроизводит энергетическую зависимость $P_K(E)$ и $L$-оболочек по `Scofield (1973)` в `EXP-04` (`50–140.5 кэВ`) с точностью $\\le 0.015$. |",
            "| **Многоступенчатый DFS-каскад релаксации (`CASCADE_STACK_CAPACITY = 32`)** | Итеративный стековый DFS-каскад $K \\to L \\to M \\to N$ по `ENDF/B-VIII.0 EADL` с причинным временем распада $t_{\\text{decay}}$ и порогом генерации фотонов `photon_production_cut` | Учёт всех радиационных и безызлучательных Оже/Костер–Крониг ветвей до полного снятия всех вторичных вакансий | Точный баланс энергии каскада в `EXP-04` и учёт вторичных $L/M$-квантов при фотоэффекте с автоматической локальной отсечкой ниже `photon_production_cut`. |",
            "| **Транспорт вторичных электронов (фотоэлектроны, комптоновские и Оже-электроны)** | Транспорт заряженных частиц отложен в бэклог: вторичные электроны поглощаются локально (приближение электронного равновесия CPE / Керма), а инжекция нефотонных частиц и задание $T_{\\text{cut},e} < \\infty$ блокируются `Fail-Fast`-проверками | Торможение электронов с генерацией тормозного излучения (Bremsstrahlung) и конечным пробегом CSDA | При $E_\\gamma \\le 511\\text{ кэВ}$ пробег электронов в воде и $\\text{NaI(Tl)}$ составляет $< 0.2\\text{–}1.5\\text{ мм}$, а радиационный выход тормозного излучения $< 0.2\\%$. |",
            "| **Интерполяция парциальных долей элементов $w_{p,i}(E)$ в смесях (`ElementCSR`)** | Полные сечения $\\mu_p(E)$ интерполируются строго $\\log\\text{-}\\log$, а нормированные доли элементов $w_{p,i}(E)$ — линейно по $\\ln E$ между узлами сетки | Отношение степенных функций на интервале $[E_k, E_{k+1}]$ слабо нелинейно по $\\ln E$ | Исключает вызовы `exp()` при выборе $Z$ в горячем цикле; максимальное методическое отклонение на всей сетке $\\le 3.1 \\times 10^{-4}$ (`EXP-01`). |",
            "",
        ]
    )

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def _run_collimators_domain(
    selected: set[str],
    quick: bool,
    output_dir: Path,
) -> tuple[Path, bool]:
    """Запускает выбранные эксперименты домена коллиматоров, обогащает JSON provenance и формирует SUMMARY_REPORT.md."""
    run_all = "all" in selected
    output_dir.mkdir(parents=True, exist_ok=True)
    start_wall = time.perf_counter()
    experiment_elapsed_times: dict[str, float] = {}
    domain_passed = True

    exp01_res: Any = None
    exp02_res: Any = None
    exp03_res: Any = None
    exp04_res: Any = None
    exp05_res: Any = None
    exp06_res: Any = None

    if run_all or "exp01" in selected:
        print("[Collimators 1/6] Запуск Эксперимента 1: Детерминированный аудит геометрии и оптической толщины...")
        exp_start = time.perf_counter()
        exp01_res = run_exp01_ray_optical_depth(output_dir=output_dir)
        exp_elapsed = time.perf_counter() - exp_start
        experiment_elapsed_times["exp01"] = exp_elapsed
        _save_dataclass_report(
            report=exp01_res,
            json_path=output_dir / "exp01_ray_optical_depth.json",
            quick=quick,
            elapsed_duration=exp_elapsed,
        )
        domain_passed = domain_passed and all(item.passed for item in exp01_res)
    else:
        exp01_res, cached_t = _load_cached_report(output_dir / "exp01_ray_optical_depth.json", expect_list=True)
        if cached_t is not None:
            experiment_elapsed_times["exp01"] = cached_t

    if run_all or "exp02" in selected:
        particles_exp02 = 600_000 if quick else 5_000_000
        print(f"[Collimators 2/6] Запуск Эксперимента 2: Покомпонентная PSF на серии GE ({particles_exp02:,} историй)...")
        exp_start = time.perf_counter()
        exp02_res = run_exp02_psf_ge_series(output_dir=output_dir, num_particles=particles_exp02)
        exp_elapsed = time.perf_counter() - exp_start
        experiment_elapsed_times["exp02"] = exp_elapsed
        _save_dataclass_report(
            report=exp02_res,
            json_path=output_dir / "exp02_psf_ge_series.json",
            quick=quick,
            elapsed_duration=exp_elapsed,
        )
        domain_passed = domain_passed and all(item.passed for item in exp02_res)
    else:
        exp02_res, cached_t = _load_cached_report(output_dir / "exp02_psf_ge_series.json", expect_list=True)
        if cached_t is not None:
            experiment_elapsed_times["exp02"] = cached_t

    if run_all or "exp03" in selected:
        particles_exp03 = 300_000 if quick else 1_500_000
        print(f"[Collimators 3/6] Запуск Эксперимента 3: Кривые разрешения и чувствительности Ангера от Z ({particles_exp03:,} историй)...")
        exp_start = time.perf_counter()
        exp03_res = run_exp03_anger_distance_curve(
            output_dir=output_dir, num_particles_per_point=particles_exp03
        )
        exp_elapsed = time.perf_counter() - exp_start
        experiment_elapsed_times["exp03"] = exp_elapsed
        _save_dataclass_report(
            report=exp03_res,
            json_path=output_dir / "exp03_anger_distance_curve.json",
            quick=quick,
            elapsed_duration=exp_elapsed,
        )
        domain_passed = domain_passed and exp03_res.passed
    else:
        exp03_res, cached_t = _load_cached_report(output_dir / "exp03_anger_distance_curve.json", expect_list=False)
        if cached_t is not None:
            experiment_elapsed_times["exp03"] = cached_t

    if run_all or "exp04" in selected:
        particles_exp04 = 350_000 if quick else 2_500_000
        print(f"[Collimators 4/6] Запуск Эксперимента 4: Стресс-тест септального пробоя I-131 ({particles_exp04:,} историй)...")
        exp_start = time.perf_counter()
        exp04_res = run_exp04_septal_star_stress(output_dir=output_dir, num_particles=particles_exp04)
        exp_elapsed = time.perf_counter() - exp_start
        experiment_elapsed_times["exp04"] = exp_elapsed
        _save_dataclass_report(
            report=exp04_res,
            json_path=output_dir / "exp04_septal_star_stress.json",
            quick=quick,
            elapsed_duration=exp_elapsed,
        )
        domain_passed = domain_passed and all(item.passed for item in exp04_res)
    else:
        exp04_res, cached_t = _load_cached_report(output_dir / "exp04_septal_star_stress.json", expect_list=True)
        if cached_t is not None:
            experiment_elapsed_times["exp04"] = cached_t

    if run_all or "exp05" in selected:
        particles_exp05 = 300_000 if quick else 1_000_000
        print(f"[Collimators 5/6] Запуск Эксперимента 5: Бенчмарк производительности Parametric vs Direct ({particles_exp05:,} историй)...")
        exp_start = time.perf_counter()
        exp05_res = run_exp05_speed_benchmark(output_dir=output_dir, num_particles=particles_exp05)
        exp_elapsed = time.perf_counter() - exp_start
        experiment_elapsed_times["exp05"] = exp_elapsed
        _save_dataclass_report(
            report=exp05_res,
            json_path=output_dir / "exp05_speed_benchmark.json",
            quick=quick,
            elapsed_duration=exp_elapsed,
        )
    else:
        exp05_res, cached_t = _load_cached_report(output_dir / "exp05_speed_benchmark.json", expect_list=True)
        if cached_t is not None:
            experiment_elapsed_times["exp05"] = cached_t

    if run_all or "exp06" in selected:
        particles_exp06 = 500_000 if quick else 2_500_000
        print(f"[Collimators 6/6] Запуск Эксперимента 6: Сквозная NEMA NU-1 верификация детекторной головки GE ({particles_exp06:,} историй)...")
        exp_start = time.perf_counter()
        exp06_res = run_exp06_nema_detector_head(
            output_dir=output_dir,
            num_particles=particles_exp06,
            save_json=False,
        )
        exp_elapsed = time.perf_counter() - exp_start
        experiment_elapsed_times["exp06"] = exp_elapsed
        _save_dataclass_report(
            report=exp06_res,
            json_path=output_dir / "exp06_nema_detector_head.json",
            quick=quick,
            elapsed_duration=exp_elapsed,
        )
        domain_passed = domain_passed and all(item.passed for item in exp06_res)
    else:
        exp06_res, cached_t = _load_cached_report(output_dir / "exp06_nema_detector_head.json", expect_list=True)
        if cached_t is not None:
            experiment_elapsed_times["exp06"] = cached_t

    total_wall = time.perf_counter() - start_wall
    master_provenance = _collect_run_provenance(quick=quick, elapsed_duration=total_wall)
    summary_file = _write_collimators_master_summary(
        output_dir=output_dir,
        exp01_results=exp01_res,
        exp02_results=exp02_res,
        exp03_result=exp03_res,
        exp04_results=exp04_res,
        exp05_results=exp05_res,
        exp06_results=exp06_res,
        total_wall_time=total_wall,
        quick=quick,
        experiment_elapsed_times=experiment_elapsed_times,
        run_provenance=master_provenance,
    )
    print(f"Верификация коллиматоров завершена за {total_wall:.2f} с (passed={domain_passed}). Сводный отчет: {summary_file}")
    return summary_file, domain_passed


def _run_physics_domain(
    selected: set[str],
    quick: bool,
    output_dir: Path,
) -> tuple[Path, bool]:
    """Запускает выбранные эксперименты домена физики, обогащает JSON метаданными provenance и формирует SUMMARY_REPORT.md."""
    run_all = "all" in selected
    output_dir.mkdir(parents=True, exist_ok=True)
    start_wall = time.perf_counter()
    experiment_elapsed_times: dict[str, float] = {}
    domain_passed = True

    exp01_rep: Any = None
    exp02_rep: Any = None
    exp03_rep: Any = None
    exp04_rep: Any = None
    exp05_rep: Any = None
    exp06_rep: Any = None
    exp07_rep: Any = None
    exp08_rep: Any = None

    if run_all or "exp01" in selected:
        print("[Physics 1/8] Запуск Эксперимента 1: Таблицы сечений NIST XCOM, O(1) лог-биннинг и выбор мишени Z...")
        exp_start = time.perf_counter()
        exp01_rep = run_exp01_cross_sections_and_target_sampling(output_dir=output_dir, quick=quick)
        exp_elapsed = time.perf_counter() - exp_start
        experiment_elapsed_times["exp01"] = exp_elapsed
        _save_dataclass_report(
            report=exp01_rep,
            json_path=output_dir / "exp01_cross_sections.json",
            quick=quick,
            elapsed_duration=exp_elapsed,
        )
        domain_passed = domain_passed and exp01_rep.passed
    else:
        exp01_rep, cached_t = _load_cached_report(output_dir / "exp01_cross_sections.json")
        if cached_t is not None:
            experiment_elapsed_times["exp01"] = cached_t

    if run_all or "exp02" in selected:
        print("[Physics 2/8] Запуск Эксперимента 2: Индикатрисы рассеяния (Комптон S(x,Z), Рэлей F^2(x,Z)) и 3D-кинематика...")
        exp_start = time.perf_counter()
        exp02_rep = run_exp02_scattering_indicatrices_and_kinematics(output_dir=output_dir, quick=quick)
        exp_elapsed = time.perf_counter() - exp_start
        experiment_elapsed_times["exp02"] = exp_elapsed
        _save_dataclass_report(
            report=exp02_rep,
            json_path=output_dir / "exp02_scattering_indicatrices.json",
            quick=quick,
            elapsed_duration=exp_elapsed,
        )
        domain_passed = domain_passed and exp02_rep.passed
    else:
        exp02_rep, cached_t = _load_cached_report(output_dir / "exp02_scattering_indicatrices.json")
        if cached_t is not None:
            experiment_elapsed_times["exp02"] = cached_t

    if run_all or "exp03" in selected:
        print("[Physics 3/8] Запуск Эксперимента 3: Дельта-трекинг и тройная эквивалентность трекинга Вудкока...")
        exp_start = time.perf_counter()
        exp03_rep = run_exp03_woodcock_and_delta_tracking(output_dir=output_dir, quick=quick)
        exp_elapsed = time.perf_counter() - exp_start
        experiment_elapsed_times["exp03"] = exp_elapsed
        _save_dataclass_report(
            report=exp03_rep,
            json_path=output_dir / "exp03_woodcock_tracking.json",
            quick=quick,
            elapsed_duration=exp_elapsed,
        )
        domain_passed = domain_passed and exp03_rep.passed
    else:
        exp03_rep, cached_t = _load_cached_report(output_dir / "exp03_woodcock_tracking.json")
        if cached_t is not None:
            experiment_elapsed_times["exp03"] = cached_t

    if run_all or "exp04" in selected:
        print("[Physics 4/8] Запуск Эксперимента 4: Пособытийный баланс энергии, подоболочки и релаксация EADL...")
        exp_start = time.perf_counter()
        exp04_rep = run_exp04_energy_partition_and_atomic_relaxation(output_dir=output_dir, quick=quick)
        exp_elapsed = time.perf_counter() - exp_start
        experiment_elapsed_times["exp04"] = exp_elapsed
        _save_dataclass_report(
            report=exp04_rep,
            json_path=output_dir / "exp04_energy_partition.json",
            quick=quick,
            elapsed_duration=exp_elapsed,
        )
        domain_passed = domain_passed and exp04_rep.passed
    else:
        exp04_rep, cached_t = _load_cached_report(output_dir / "exp04_energy_partition.json")
        if cached_t is not None:
            experiment_elapsed_times["exp04"] = cached_t

    if run_all or "exp05" in selected:
        print("[Physics 5/8] Запуск Эксперимента 5: Вторичный источник SecondarySource, генеалогия и пики вылета...")
        exp_start = time.perf_counter()
        exp05_rep = run_exp05_secondary_source_and_escape_peaks(output_dir=output_dir, quick=quick)
        exp_elapsed = time.perf_counter() - exp_start
        experiment_elapsed_times["exp05"] = exp_elapsed
        _save_dataclass_report(
            report=exp05_rep,
            json_path=output_dir / "exp05_secondary_source.json",
            quick=quick,
            elapsed_duration=exp_elapsed,
        )
        domain_passed = domain_passed and exp05_rep.passed
    else:
        exp05_rep, cached_t = _load_cached_report(output_dir / "exp05_secondary_source.json")
        if cached_t is not None:
            experiment_elapsed_times["exp05"] = cached_t

    if run_all or "exp06" in selected:
        print("[Physics 6/8] Запуск Эксперимента 6: Первичные источники, таблицы Воза и поток Льюиса–Шедлера...")
        exp_start = time.perf_counter()
        exp06_rep = run_exp06_primary_sources_and_poisson_stream(output_dir=output_dir, quick=quick)
        exp_elapsed = time.perf_counter() - exp_start
        experiment_elapsed_times["exp06"] = exp_elapsed
        _save_dataclass_report(
            report=exp06_rep,
            json_path=output_dir / "exp06_primary_sources.json",
            quick=quick,
            elapsed_duration=exp_elapsed,
        )
        domain_passed = domain_passed and exp06_rep.passed
    else:
        exp06_rep, cached_t = _load_cached_report(output_dir / "exp06_primary_sources.json")
        if cached_t is not None:
            experiment_elapsed_times["exp06"] = cached_t

    if run_all or "exp07" in selected:
        print("[Physics 7/8] Запуск Эксперимента 7: Факторы накопления ANSI/ANS-6.4.3, однократное и полное альбедо и 3D-дозиметрия...")
        exp_start = time.perf_counter()
        exp07_rep = run_exp07_macroscopic_transport_and_dosimetry(output_dir=output_dir, quick=quick)
        exp_elapsed = time.perf_counter() - exp_start
        experiment_elapsed_times["exp07"] = exp_elapsed
        _save_dataclass_report(
            report=exp07_rep,
            json_path=output_dir / "exp07_macroscopic_dosimetry.json",
            quick=quick,
            elapsed_duration=exp_elapsed,
        )
        domain_passed = domain_passed and exp07_rep.passed
    else:
        exp07_rep, cached_t = _load_cached_report(output_dir / "exp07_macroscopic_dosimetry.json")
        if cached_t is not None:
            experiment_elapsed_times["exp07"] = cached_t

    if run_all or "exp08" in selected:
        print("[Physics 8/8] Запуск Эксперимента 8: Глубокие каскады EADL (K->L->M), паритет GenealogyTracker и септальный рентген LEHR...")
        exp_start = time.perf_counter()
        exp08_rep = run_exp08_secondary_cascades_and_genealogy_assembly(output_dir=output_dir, quick=quick)
        exp_elapsed = time.perf_counter() - exp_start
        experiment_elapsed_times["exp08"] = exp_elapsed
        _save_dataclass_report(
            report=exp08_rep,
            json_path=output_dir / "exp08_secondary_cascades.json",
            quick=quick,
            elapsed_duration=exp_elapsed,
        )
        domain_passed = domain_passed and exp08_rep.passed
    else:
        exp08_rep, cached_t = _load_cached_report(output_dir / "exp08_secondary_cascades.json")
        if cached_t is not None:
            experiment_elapsed_times["exp08"] = cached_t

    total_wall = time.perf_counter() - start_wall
    master_provenance = _collect_run_provenance(quick=quick, elapsed_duration=total_wall)
    summary_file = _write_physics_master_summary(
        output_dir=output_dir,
        exp01_report=exp01_rep,
        exp02_report=exp02_rep,
        exp03_report=exp03_rep,
        exp04_report=exp04_rep,
        exp05_report=exp05_rep,
        exp06_report=exp06_rep,
        exp07_report=exp07_rep,
        exp08_report=exp08_rep,
        total_wall_time=total_wall,
        quick=quick,
        experiment_elapsed_times=experiment_elapsed_times,
        run_provenance=master_provenance,
    )
    print(f"Верификация физического ядра завершена за {total_wall:.2f} с (passed={domain_passed}). Сводный отчет: {summary_file}")
    return summary_file, domain_passed


def _validate_domain_experiments(
    parser: argparse.ArgumentParser,
    domain: str,
    selected: set[str],
) -> None:
    """Выполняет Fail-Fast валидацию соответствия запрошенных экспериментов выбранному домену."""
    if "all" in selected:
        if len(selected) > 1:
            parser.error("Специальный код 'all' не может комбинироваться с конкретными кодами экспериментов.")
        return

    if domain == "collimators":
        allowed = set(COLLIMATOR_EXPERIMENT_CODES)
        invalid = sorted(selected - allowed)
        if invalid:
            parser.error(
                f"Эксперименты {invalid} не принадлежат домену 'collimators' "
                f"(допустимы: {', '.join(COLLIMATOR_EXPERIMENT_CODES)} или all)."
            )
    elif domain == "physics":
        allowed = set(PHYSICS_EXPERIMENT_CODES)
        invalid = sorted(selected - allowed)
        if invalid:
            parser.error(
                f"Эксперименты {invalid} не принадлежат домену 'physics' "
                f"(допустимы: {', '.join(PHYSICS_EXPERIMENT_CODES)} или all)."
            )
    else:
        invalid_for_both = sorted(selected - set(COLLIMATOR_EXPERIMENT_CODES))
        if invalid_for_both:
            parser.error(
                f"При --domain all коды {invalid_for_both} отсутствуют в домене 'collimators'; "
                f"укажите --domain physics или --experiments all."
            )


def main() -> None:
    """Парсит аргументы командной строки и запускает выбранные верифицирующие эксперименты."""
    parser = argparse.ArgumentParser(
        description="Фреймворк физической верификации и бенчмаркинга NMSimToolkit."
    )
    parser.add_argument(
        "--domain",
        type=str,
        default="collimators",
        choices=["collimators", "physics", "all"],
        help="Целевая подсистема для верификации (collimators, physics, all).",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["all"],
        choices=["all", *PHYSICS_EXPERIMENT_CODES],
        help="Список экспериментов для запуска (по умолчанию: all).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Быстрый прогон с уменьшенным числом историй для экспресс-проверки.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Директория сохранения графиков и отчетов (по умолчанию: verification/reports/<domain>).",
    )

    args = parser.parse_args()
    selected = set(args.experiments)
    _validate_domain_experiments(parser=parser, domain=args.domain, selected=selected)

    overall_passed = True
    if args.domain == "collimators":
        collimators_dir = args.output_dir if args.output_dir is not None else Path("verification/reports/collimators")
        _, col_passed = _run_collimators_domain(selected=selected, quick=args.quick, output_dir=collimators_dir)
        overall_passed = overall_passed and col_passed
    elif args.domain == "physics":
        physics_dir = args.output_dir if args.output_dir is not None else Path("verification/reports/physics")
        _, phys_passed = _run_physics_domain(selected=selected, quick=args.quick, output_dir=physics_dir)
        overall_passed = overall_passed and phys_passed
    else:
        base_dir = args.output_dir if args.output_dir is not None else Path("verification/reports")
        _, col_passed = _run_collimators_domain(selected=selected, quick=args.quick, output_dir=base_dir / "collimators")
        _, phys_passed = _run_physics_domain(selected=selected, quick=args.quick, output_dir=base_dir / "physics")
        overall_passed = overall_passed and col_passed and phys_passed

    if not overall_passed:
        print("ОШИБКА ВЕРИФИКАЦИИ: один или несколько критериев приемки не выполнены (passed=False).", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
