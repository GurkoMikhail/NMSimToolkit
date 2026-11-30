# План комплексной верификации вторичного излучения, сборки семейного древа (`EXP-08`) и выравнивания архитектуры `verification/`

> [!IMPORTANT]
> План объединяет две взаимосвязанные задачи: **(1)** устранение выявленных архитектурных нелогичностей и устаревших допущений в общем каркасе `verification/`, мешающих корректному учёту вторичной флуоресценции, и **(2)** создание эталонного физико-математического эксперимента **`EXP-08`** для глубоких атомных каскадов `ENDF/B-VIII.0 EADL` и движка причинной сборки родословных `GenealogyTracker` + `HistoryAssemblerHandler`.

---

## 1. Аудит текущих нелогичностей архитектуры `verification/` и план их исправления

При сквозной ревизии пакетов `verification/common/`, `verification/collimators/` и `verification/physics/` обнаружены **5 системных архитектурных дефектов**, возникших до внедрения многоступенчатой релаксации и `GenealogyTracker`:

| № | Узел / Файл | Суть архитектурной нелогичности | Целевое инженерное решение |
| :---: | :--- | :--- | :--- |
| **1** | [`scene_builders.py`](../../verification/common/scene_builders.py), [`exp06_nema_detector_head.py`](../../verification/collimators/exp06_nema_detector_head.py) | **Устаревший костыль `QuotaBoundedSimulationManager`:** создаёт `SimulationManager` со `stop_time = 1.0 с`, а затем вручную перезаписывает `primary_source.stop_time = inf`, оставляя `self.stop_time` и `secondary_source.stop_time` равными `1.0 с` (рассинхронизация первичного и вторичного источников и нарушение правила *No Legacy Crutches*). Плюс ошибка типизации `mypy` при передаче `max_polar_angle`. | Полностью удалить `QuotaBoundedSimulationManager`. Перевести оба вызова на штатный режим ядра ([`simulation_managers.py`](../../core/transport/simulation_managers.py)): `SimulationManager(..., stop_time=None, particles_number=total_quota, batch_capacity=effective_batch)`. Добавить в `run_collimator_simulation` явные параметры `enable_atomic_relaxation` и `photon_production_cut`. |
| **2** | [`exp06_nema_detector_head.py`](../../verification/collimators/exp06_nema_detector_head.py) | **Почастичная вместо посемейной реконструкции вспышек в `NemaDetectorHeadHandler`:** (а) атомная релаксация выключена (`enable_atomic_relaxation=False`), порог завышен до `5 кэВ`; (б) группировка хитов в кристалле ведётся по `particle_ID` — при включении флуоресценции перепоглощённый в том же кристалле квант $\text{I } K_\alpha$ ($28.6\text{ кэВ}$) дробит единую вспышку $140.5\text{ кэВ}$ на два нефотопиковых импульса ($111.9 + 28.6\text{ кэВ}$), разрушая чувствительность NEMA; (в) невязка PSF `scint_x - birth_x` для септального рентгена $\text{Pb } K$ берёт координату рождения в септе вместо источника корня семьи, искусственно обнуляя ошибку позиционирования. | Включить в `collimators/exp06` честную физику (`enable_atomic_relaxation=True`, `photon_production_cut=1.0*keV`, `min_energy=1.0*keV`). Перевести `NemaDetectorHeadHandler` на агрегацию энерговыделения, 3D-центроида Ангера и флагов рассеяния/флуоресценции **по корню причинной семьи `root_id`** (с отсчётом `relative_x/y` от вершины первичного распада `root_id`). Добавить метрики `septal_fluorescence_fraction_in_crystal` и `septal_fluorescence_fraction_in_peak`. |
| **3** | [`history_classifier.py`](../../verification/common/history_classifier.py) | **Слепота `CollimatorExitPlaneHandler` к септальной флуоресценции:** `PhotonComponent` содержит только 3 класса (`0..2`) и игнорирует `parent_ID`. Нерассеянный вторичный квант $\text{Pb } K/L$ (`parent_ID >= 0`), рождённый в перегородке и вышедший из коллиматора, попадает в `unscattered_mask` и ложно классифицируется как `GEOMETRIC` или `SEPTAL_PENETRATION`. | Расширить `PhotonComponent` значением `SEPTAL_FLUORESCENCE = 3`. Сохранять `parent_ID` из `INITIAL_STATES`, восстанавливать координаты первичного предка `root_id` для расчёта `relative_x/y`, а все вышедшие кванты с `parent_ID >= 0` относить к `SEPTAL_FLUORESCENCE` (при выключенной релаксации поведение на `EXP-02..04` остаётся 100% прежним). |
| **4** | [`transport_and_telemetry.py`](../../verification/common/transport_and_telemetry.py) | **Плотная аллокация `max_pid + 1` в `audit_manager_telemetry_energy_balance`:** выделяет массивы размера `max_pid + 1`, что при проверке `Stateful Resume` с большим смещением `particle_id_start` приводит к неконтролируемому расходу RAM. | Выделить переиспользуемую компактную функцию `resolve_compact_family_roots(particle_ids, parent_ids)` на базе сортировки и `np.searchsorted` ($O(N \log N)$ по числу реально записанных частиц независимо от величины `particle_ID`) и перевести на неё `audit_manager_telemetry_energy_balance`, `CollimatorExitPlaneHandler` и `NemaDetectorHeadHandler`. |
| **5** | [`run_verification.py`](../../verification/run_verification.py) | **Асимметрия CLI, метаданных `provenance` и кода возврата:** (а) список `--experiments` захардкожен без валидации принадлежности домену (`--domain collimators --experiments exp07` молча ничего не запускает); (б) домен `collimators` не пишет криптографический паспорт `provenance` (Git SHA, SHA-256 таблиц); (в) при `passed == False` процесс завершается с кодом `0`. | Разделить реестры допустимых экспериментов по доменам (`exp01..exp06` и `exp01..exp08`) с `Fail-Fast` проверкой аргументов, добавить блок `provenance` в JSON и `SUMMARY_REPORT.md` коллиматоров, возвращать ненулевой код выхода (`sys.exit(1)`) при падении любого критерия приёмки. |

---

## 2. Архитектура нового физического эксперимента `EXP-08`

В пакет `verification/physics/` добавляется восьмой самодостаточный эксперимент:
* **Модуль:** `verification/physics/exp08_secondary_cascades_and_genealogy_assembly.py`
* **Визуализация:** `plot_exp08_secondary_cascades_and_genealogy` в [`plotting.py`](../../verification/physics/plotting.py) $\to$ `exp08_secondary_cascades.png` (4 панели)
* **Интеграция:** [`run_verification.py`](../../verification/run_verification.py) (`exp08_secondary_cascades.json` + новый раздел в `verification/reports/physics/SUMMARY_REPORT.md`) и обновление матрицы покрытия в [`physics_verification_suite_plan.md`](physics_verification_suite_plan.md).

```mermaid
flowchart TD
    Common["Фаза 1: Рефакторинг verification/common (удаление QuotaBounded, compact root resolver, SEPTAL_FLUORESCENCE)"]
    Common --> Head["Фаза 2: Модернизация collimators/EXP-06 (посемейная реконструкция Ангера + релаксация EADL)"]
    Common --> B1["EXP-08 Блок 1 (Типы A, B, C): Глубокий каскад K-L-M-N, Костер-Крониг и производящая функция P(N)"]
    Common --> B2["EXP-08 Блок 2 (Типы C, D): Графовый оракул-паритет GenealogyTracker vs DirectStreamHandler"]
    B2 --> B3["EXP-08 Блок 3 (Тип C): Инвариантность чанков, Stateful Resume, save_initial_states и ПЭТ-совпадений"]
    B1 --> B4["EXP-08 Блок 4 (Типы B, C, D): Септальный рентген Pb -> NaI(Tl), Direct vs Parametric и спектр по семьям"]
    B3 --> B4
    Head --> CLI["Фаза 4: Унификация CLI run_verification.py (валидация доменов, provenance SHA-256 и CI exit code)"]
    B4 --> CLI
```

### Матрица независимости эталонов `EXP-08`

| Подблок | Проверяемая физическая / алгоритмическая величина | Тип эталона | Независимый эталон и строгий критерий приёмки |
| :---: | :--- | :---: | :--- |
| **8.1a** | Собственный выход $\omega_{L3}$ и эффективные выходы $\nu_{L1}, \nu_{L2}$ с усилением Костера–Кронига для $\text{I}\ (Z=53)$, $\text{W}\ (Z=74)$, $\text{Pb}\ (Z=82)$ | **Тип A** (`EXTERNAL_STANDARD`) | Оцененные таблицы Krause M.O. (1979), *J. Phys. Chem. Ref. Data* 8(2), 307, Table 3; нормированное отклонение $\le 1.0$ |
| **8.1b** | Распределение мультифотонной множественности $P(N_\gamma = 0, 1, 2, \ge 3)$ из одной $K$-вакансии и спектр $K+L+M$ линий | **Тип B** (`KERNEL_ANALYTIC`) | Точный полином производящей функции вероятностей $G_s(z)$ на ациклическом графе переходов EADL; объединённый $\chi^2_{\text{pooled}}/\text{ndf} \le 1.8$ (`ndf = 8`), индивидуальный $p \ge 0.005$, $\max |Z| \le 3.5$ |
| **8.1c** | Ступенчатая кривая `photon_production_cut` $\in [0.5, 90]\text{ кэВ}$ и причинная монотонность времён каскада $t_{\text{act}} \le t_K \le t_L \le t_M$ | **Тип B / C** (`SELF_CONSISTENCY`) | Аналитическое матожидание $\langle E_{\text{dep}}(E_{\text{cut}})\rangle$ ($|Z| \le 3.0$), пособытийный дисбаланс $< 10^{-14}\text{ МэВ}$, `0` нарушений причинности времени |
| **8.2** | Сквозной паритет [`genealogy_tracker.py`](../../core/data/genealogy_tracker.py) + `HistoryAssemblerHandler` против постфактум-оракула по полному дампу `DirectStreamHandler` (4 поколения транспорта) | **Тип D** (`CROSS_IMPLEMENTATION`) | Абсолютный допуск **`0` расхождений**: `0` разницы множеств `particle_ID`, `0` сирот `parent_ID`, `0` потерянных вылетевших листьев, `0 ULP` по энергиям и временам |
| **8.3** | Инвариантность HDF5 к `(batch_capacity, buffer_capacity, buffer_size)`, двухэтапному `Stateful Resume` $[0, T/2] + [T/2, T]$, `save_initial_states=False` и фильтру совпадений (`min_coincidence_detectors=2`) | **Тип C** (`SELF_CONSISTENCY`) | Тождественное совпадение множеств сохранённых семей, таблиц `interactions/<Volume>` и посемейных спектров; `0` ложных срабатываний на упругом рассеянии Рэлея ($\Delta E = 0$) |
| **8.4** | Септальная $K/L$-флуоресценция коллиматора `LEHR` ($\text{Pb}$) в кристалле $\text{NaI(Tl)}$ (`80 кэВ` ниже $K$-края vs `140.5 кэВ` выше $K$-края; `Direct` vs `Parametric`; спектр по семьям vs по частицам) | **Тип B / C / D** | Строгий `0` квантов $\text{Pb } K$ при $80\text{ кэВ} < E_K(\text{Pb})$; согласие `Direct` и `Parametric` по септальной флуоресценции и фотопику ($|Z| \le 3.0$); восстановление фотопика при сборке по корню семьи |

---

## 3. Детальная спецификация расчётных блоков `EXP-08`

### Блок 8.1. Глубокий DFS-каскад ($K \to L \to M \to N$), переходы Костера–Кронига и `photon_production_cut`
1. **Точная производящая функция множественности вторичных квантов $G_s(z)$ (Тип B):**
   * В отличие от `EXP-04` (проверяющего только первый переход с $K$-оболочки), здесь верифицируется рекурсивное ветвление двухвакансионных переходов Оже и внутриоболочечных переходов Костера–Кронига (`auger_vacancy_shell_1`, `auger_vacancy_shell_2` в [`processes_kernels.py`](../../core/physics/processes_kernels.py)).
   * По таблицам `PhysicsBuffer` вне JIT строится мемоизированный полином производящей функции числа фотонов с энергией выше порога $E_{\text{cut}}$:
     $$G_s(z) = \omega_s \sum_{r \in \text{Rad}(s)} p_r \, z^{\mathbb{I}(E_r > E_{\text{cut}})} \, G_{v_1(r)}(z) \;+\; (1 - \omega_s) \sum_{a \in \text{Auger}(s)} p_a \, G_{v_1(a)}(z) \, G_{v_2(a)}(z),$$
     где $G_s(z) \equiv 1$ при $s < 0$ или $E_{\text{bind}}(s) \le E_{\text{cut}}$.
   * Коэффициенты $G_K(z) = \sum_{k=0}^{K_{\max}} P_{\text{th}}(N_\gamma = k)\, z^k$ сравниваются с эмпирическим распределением из $5 \cdot 10^5$ ($10^5$ в `--quick`) вызовов `partition_photoelectric_energy_kernel` для $\text{I}, \text{W}, \text{Pb}$ по критерию $\chi^2/\text{ndf}$.
2. **Внешняя сверка $L$-подоболочек и переходов Костера–Кронига с Krause (1979) (Тип A):**
   * Измеряются собственный выход $\omega_{L3}$ и эффективные выходы $\nu_{L1}, \nu_{L2}$ (полное среднее число $L$-рентгеновских фотонов на одну первичную вакансию $L_1$ или $L_2$ с учётом безызлучательной перекачки вакансий $L_1 \to L_2, L_3$ и $L_2 \to L_3$) в сравнении с таблицей 3 стандарта Krause (1979).
3. **Сканирование `photon_production_cut` и причинность времени внутри каскада (Тип B / C):**
   * Прогон по сетке порогов $\{0.5, 2.0, 5.0, 15.0, 40.0, 90.0\}\text{ кэВ}$ в $\text{Pb}$ и $\text{NaI}$ при $140.5\text{ кэВ}$: проверка аналитического $\langle E_{\text{dep}}(E_{\text{cut}}) \rangle$, последовательного исчезновения $M$-, $L$- и $K$-линий, нулевого дисбаланса энергии ($< 10^{-14}\text{ МэВ}$) и строгого неравенства $t_{\text{act}} \le t_K \le t_L \le t_M$ на каждом ребре вакансионного дерева.

### Блок 8.2. Сквозной графовый оракул-паритет `GenealogyTracker` + `HistoryAssemblerHandler`
1. **Четырёхпоколенная гетерогенная сцена:**
   * Источник $140.5\text{ кэВ}$ $\to$ фантом `Water` ($15\text{ мм}$) $\to$ свинцовая щелевая маска `Pb` ($4\text{ мм}$) $\to$ два независимых детектора `Detector_1`, `Detector_2` (`Sodium Iodide`, $6\text{ мм}$) $\to$ световод `Pyrex` ($25\text{ мм}$).
   * Генерирует $> 85\%$ фоновых семей (проверка удаления Кнута R без tombstones и отсутствия утечек слотов) и деревья глубиной до 4 поколений (`первичный фотон в Pb -> Pb K_alpha -> фотоэффект в NaI -> I K_alpha -> I L_alpha`).
2. **Стресс-сверка с полным потоком `DirectStreamHandler`:**
   * В один `DataManager` параллельно подключаются `HistoryAssemblerHandler` и эталонный `DirectStreamHandler` при жёстком микро-дроблении (`batch_capacity = 64`, `buffer_capacity = 256`, `buffer_size = 8192`), форсирующем растяжение семей на десятки чанков, `pending_parent_ids`, сжатие `RETAIN`-буферов и переиспользование хеш-таблицы.
   * Независимый графовый оракул строит по дампу `DirectStreamHandler` полный лес историй и проверяет **нулевое расхождение** по множествам `particle_ID`, маршрутизации в `interactions/World`, `interactions/Detector_1`, `interactions/Detector_2`, отсутствию висячих `parent_ID`, сохранению бесстолкновительно вылетевших вторичных листьев и полной очистке трекера после `finalize()`.

### Блок 8.3. Инвариантность конвейера HDF5, `Stateful Resume` и ПЭТ-совпадений
1. **Инвариантность к дроблению батчей и чанков:** прогон одной сцены с одним `seed` при `(batch_capacity=64, buffer_capacity=192, buffer_size=4096)` против `(batch_capacity=4096, buffer_capacity=16384, buffer_size=3*1024**2)` даёт тождественные таблицы `initial_states` и `interactions/*`.
2. **Двухэтапный `Stateful Resume` с `HistoryAssemblerHandler`:** непрерывный пуассоновский расчёт на $[0, T]$ с задержанными уровнями против расчёта $[0, T/2]$ + досчёта $[T/2, T]$ через `DataManager.inspect_resume_state` (с ненулевым `particle_id_start` и точной отсечкой кандидатов $t_{\text{emit}} \ge T/2$ на стыке) — побитовое совпадение выходного HDF5.
3. **Режим `save_initial_states=False` и фильтр двухдетекторных совпадений:**
   * Проверка 100% совпадения `interactions/*` при `save_initial_states=False` (включая запись фоновых предков из воды и свинца в `interactions/World` без удержания чанков `initial_states`).
   * Проверка `min_coincidence_detectors=2, min_energy_deposit=0.050` против оракула, включая строгий отсев ложных совпадений от упругого рассеяния Рэлея ($\Delta E = 0$).

### Блок 8.4. Физический бенчмарк септальной флуоресценции коллиматора (`Pb X-Ray Crosstalk`)
1. **Сцена:** источник перед свинцовым гексагональным коллиматором `LEHR` $\to$ алюминиевое окно $\to$ кристалл $\text{NaI(Tl)}$ ($9.5\text{ мм}$), подключённый к `HistoryAssemblerHandler`.
2. **Проверяемые физические законы:**
   * **Пороговый закон ниже $K$-края свинца ($E_0 = 80.0\text{ кэВ} < 88.005\text{ кэВ}$):** строго `0` событий септального $K$-рентгена свинца в окне $[70, 88]\text{ кэВ}$.
   * **Четырёхкомпонентная причинная декомпозиция при $E_0 = 140.5\text{ кэВ}$ ($^{99\text{m}}\text{Tc}$):** разделение спектра кристалла по родословной семьи на `Collimated Primary` ($140.5\text{ кэВ}$ + escape $111.9\text{ кэВ}$), `Septal Scatter`, `Septal Pb K-Fluorescence Crosstalk` ($72.8\text{–}87.3\text{ кэВ}$) и 3-поколенный пик `Pb K_alpha -> I K-Escape` ($\sim 46.4\text{ кэВ}$), а также количественное сравнение честного посемейного спектра против искажённого почастичного спектра.
   * **Кросс-навигационный паритет `DirectParallelCollimator` vs `ParametricParallelCollimator` (Тип D):** согласие выхода септальной флуоресценции (чувствительного к приповерхностному слою перегородок $\sim 100\text{–}300\text{ мкм}$), комптоновского рассеяния и фотопика в пределах $|Z| \le 3.0$.

---

## 4. Поэтапный план исполнения и контракты изменений

### Фаза 1: Рефакторинг общих утилит в `verification/common/`
* **[`scene_builders.py`](../../verification/common/scene_builders.py):**
  - Удалить класс `QuotaBoundedSimulationManager`.
  - В `run_collimator_simulation` перейти на `SimulationManager(..., stop_time=None, particles_number=particles_number, batch_capacity=effective_batch)`, исправить передачу `Float(max_polar_angle)` и добавить опциональные аргументы `enable_atomic_relaxation: bool = False`, `photon_production_cut: Float | float = Float(1.0 * units.keV)`.
* **[`transport_and_telemetry.py`](../../verification/common/transport_and_telemetry.py):**
  - Реализовать компактный резолвер корней и родителей `resolve_compact_family_roots(particle_ids, parent_ids)` на базе `np.searchsorted` без аллокации `max_pid + 1`.
  - Перевести `audit_manager_telemetry_energy_balance` на компактную индексацию (поддержка произвольных `particle_id_start` после `Stateful Resume`).
* **[`history_classifier.py`](../../verification/common/history_classifier.py):**
  - Добавить `PhotonComponent.SEPTAL_FLUORESCENCE = 3` и поле `parent_id` в `ClassifiedExitPhotons`.
  - Обновить `CollimatorExitPlaneHandler.finalize`: разрешать координаты первичного предка `root_id` для `relative_x/y` и классифицировать вышедшие вторичные фотоны (`parent_ID >= 0`) в `SEPTAL_FLUORESCENCE`.

### Фаза 2: Модернизация сквозного теста головки `verification/collimators/exp06_nema_detector_head.py`
* **[`exp06_nema_detector_head.py`](../../verification/collimators/exp06_nema_detector_head.py) и [`plotting.py`](../../verification/common/plotting.py):**
  - Переключить симуляцию на штатный `SimulationManager` с `stop_time=None`, `enable_atomic_relaxation=True`, `photon_production_cut=Float(1.0 * units.keV)`, `min_energy=Float(1.0 * units.keV)`.
  - Обновить `NemaDetectorHeadHandler`: сохранять `parent_ID` из `INITIAL_STATES`, отображать все взаимодействия кристалла, коллиматора и световода `Pyrex` на `root_id` первичного распада, вычислять суммарное энерговыделение вспышки, взвешенный 3D-центроид Ангера и смещение `relative_x/y` относительно координат рождения `root_id`.
  - Добавить в `CrystalScintillationEvents` булеву маску `is_septal_fluorescence` и поля `septal_fluorescence_fraction_in_crystal`, `septal_fluorescence_fraction_in_peak` в `SingleHeadRunMetrics` и сводные таблицы отчёта.

### Фаза 3: Реализация `EXP-08` и 4-панельной графики в `verification/physics/`
* **Новый модуль `verification/physics/exp08_secondary_cascades_and_genealogy_assembly.py`:**
  - Реализовать неизменяемые датаклассы паспорта `Exp08SecondaryCascadesAndGenealogyReport` и расчётные блоки `8.1–8.4` с поддержкой режимов `--quick` (`~4–6 с`) и полного публикационного расчёта (`~18–30 с`).
* **[`plotting.py`](../../verification/physics/plotting.py):**
  - Реализовать `plot_exp08_secondary_cascades_and_genealogy` (`exp08_secondary_cascades.png`: Панель A — $P(N_\gamma)$ vs $G_K(z)$ и кривая `photon_production_cut`; Панель B — $K/L/M$-спектр $\text{Pb}$ и сверка $\omega_{L3}, \nu_{L1}, \nu_{L2}$ с Krause 1979; Панель C — оракул-паритет `HistoryAssemblerHandler` по глубине поколений `1..4` и инвариантности конвейера; Панель D — 4-компонентный спектр кристалла $\text{NaI(Tl)}$ за коллиматором `LEHR`, `Direct` vs `Parametric`, посемейный vs почастичный спектр).

### Фаза 4: Унификация CLI, паспорта `provenance` и документации
* **[`run_verification.py`](../../verification/run_verification.py):**
  - Подключить `exp08` в `_run_physics_domain` и `_write_physics_master_summary`.
  - Ввести строгую доменную валидацию `--experiments` (`exp01..exp06` для `collimators`, `exp01..exp08` для `physics`).
  - Добавить запись `provenance` (Git SHA, UTC, SHA-256 таблиц) в отчёты домена `collimators` и завершать `main()` с `sys.exit(1)`, если хотя бы один запущенный эксперимент вернул `passed == False`.
* **Документация (`docs/plans/`):**
  - Актуализировать матрицу экспериментов в [`physics_verification_suite_plan.md`](physics_verification_suite_plan.md) и настоящий документ.

### Фаза 5: Контроль качества и приёмочная верификация
1. Целевые модульные тесты `tests/data/` и проверка обновлённых хелперов `verification/common/`.
2. Экспресс-прогоны обоих доменов:
   - `.\.venv\Scripts\python.exe verification/run_verification.py --domain physics --experiments exp08 --quick`
   - `.\.venv\Scripts\python.exe verification/run_verification.py --domain collimators --experiments exp02 exp06 --quick`
3. Статический анализ типов `.\.venv\Scripts\python.exe -m mypy --follow-imports=silent` по всем затронутым файлам и переиндексация графа `index_repository(name="NMSimToolkit")`.
4. **Триггеры перепланирования и зафиксированные результаты исполнения (Статус: РЕАЛИЗОВАНО):**
   - Межбазовое систематическое различие выходов $L$-подоболочек между релятивистскими расчётами Дирака–Хартри–Слейтера `ENDF/B-VIII.0 EADL` и полуэмпирическими таблицами Krause (1979) Table 3 явно декомпозировано в `LSubshellKrauseBenchmark` (`eadl_table_value` Типа B со статистическим $|Z| \le 3.5$ и внешний справочный допуск Krause Типа A с полем `eadl_vs_krause_systematic_diff`).
   - В Блоках `8.2` и `8.3` подтверждён строгий `0` расхождений (`0` разницы множеств `particle_ID`, `0` сирот `parent_ID`, `0` потерянных бесстолкновительных листьев, `0 ULP` по энергиям и временам) между потоковым `HistoryAssemblerHandler` и постфактум-оракулом `DirectStreamHandler`, а также при дроблении буферов и двухэтапном `Stateful Resume` через `DataManager.inspect_resume_state`.
