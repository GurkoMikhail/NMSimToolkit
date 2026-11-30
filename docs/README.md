# Техническая документация NMSimToolkit

Добро пожаловать в репозиторий технической и архитектурной документации программного комплекса **NMSimToolkit** (Python 3.12+) — высокопроизводительного пакета для физико-математического моделирования методами Монте-Карло приборов ядерной медицины (ОФЭКТ, ПЭТ, дозиметрия).

---

## 📚 Основные разделы документации

Вся действующая архитектурная и инженерная документация поддерживается в актуальном виде и сгруппирована по доменам:

1. **[Архитектура расчетного ядра (`core_architecture.md`)](core_architecture.md)**
   * Data-Oriented Design (DoD) и упаковка частиц в Structure of Arrays (SoA);
   * Разделение горячих (`ParticleState`) и холодных данных (`InitialStateBuffer`), единое `@njit`-ядро финализации шага (`finalize_step_kernel`);
   * Трассировка Вудкока (Woodcock Tracking) по точной поточечной огибающей суммарного макроскопического сечения объема (`WoodcockMajorantBank`) и аналитический RayCasting периодических коллиматоров (`PeriodicHexPrism` в `DirectParallelCollimator`);
   * Компиляция плоской геометрии (`GeometryCompiler`), композиционных источников (`SourceCompiler`, `Source`, иерархия `ParticleSource`: `PrimarySource`, `SecondarySource`) и физических таблиц (`PhysicsCompiler`: CSR-состав элементов `ElementCSR` с парциальными долями сечений `element_partial_fractions` и банк атомной релаксации `AtomicRelaxationBank` на базе `NIST XCOM + EPDL2017 + EADL`);
   * Паспортные метаданные протокола исследования (`SourceMetadataConfig` в `BaseProtocolConfig.metadata`), независимые уровни логирования (`file_level`, `console_level` в `LoggingConfig`) и строгий `Roundtrip`-инвариант конфигурации;
   * Асинхронный конвейер записи взаимодействий (`DataManager`) в HDF5 с причинно-следственной сборкой деревьев историй по `parent_ID` (`HistoryAssemblerHandler`).

2. **[Архитектура графического интерфейса (`gui_architecture.md`)](gui_architecture.md)**
   * Паттерн MVVM (Model-View-ViewModel), обобщенный `NodeViewModel[TCoreNode]` и медиаторы сессий (`SceneViewportController`, `OrchestratorSession`);
   * Принцип единого источника истины (Single Source of Truth, SSOT) для параметров расчета и привязки переменных (`Property Binding`);
   * 3D-интерактивный вьюпорт на базе VTK/PyVista и UE-Style манипулятор (`TransformGizmo`);
   * Архитектура межпроцессного взаимодействия (IPC) и потоковая телеметрия.

3. **[Кинематическая система и детекторы (`kinematic_system.md`)](kinematic_system.md)**
   * Декларативная слотовая сборка гамма-камеры (`GammaCameraNode` со слотами `casing`, `detector_box`, `collimator`, `crystal`, `glass_backend`);
   * Кинематика станины томографа (`GantryNode`) и расчет орбитальных траекторий ОФЭКТ/ПЭТ в канонических радианах `hepunits`;
   * Контракт кинематических ограничений (`IKinematicConstraint`);
   * Синхронизация 3D Gizmo, панели инструментов и инспектора свойств (`PropertyInspector`).

4. **[Архитектурный бэклог проекта (`architecture_backlog.md`)](architecture_backlog.md)**
   * Реестр реализованных и отложенных архитектурных решений, планов оптимизации, межпакетных контрактов и дорожной карты физического развития и верификации.

5. **[Фреймворк верификации, валидации и профилирования (`../verification/README.md`)](../verification/README.md)**
   * Классификация независимости эталонов (`Типы A / B / C / D`), контроль групповой статистической ошибки Холма–Бонферрони и криптографическая паспортизация прогонов (`provenance`);
   * **[Сводный отчет верификации физического ядра (`EXP-01`–`EXP-08`)](../verification/reports/physics/SUMMARY_REPORT.md)** — сверка сечений `NIST XCOM`, скачков `McMaster`, индикатрис `Hubbell`, каскадов релаксации `EADL` / `Krause`, трекинга Вудкока, факторов накопления `ANSI/ANS-6.4.3-1991` и генеалогии историй;
   * **[Сводный отчет верификации коллиматоров и головки ОФЭКТ (`EXP-01`–`EXP-06`)](../verification/reports/collimators/SUMMARY_REPORT.md)** — покомпонентная сверка `Direct` vs `Parametric` коллиматоров и сквозная валидация головки GE Discovery NM/CT 670 по паспорту **NEMA NU-1**;
   * **[Сводный отчет профилирования производительности (`PROFILING_REPORT.md`)](../verification/reports/profiling/PROFILING_REPORT.md)** — пофазное профилирование шага, микробенчмарки `M1..M7`, динамика размера батча и масштабируемость пула воркеров.

---

## 🗂️ Активные планы (`plans/`) и архив завершенных спецификаций (`archive_drafts/`)

* Каталог **`plans/`** зарезервирован исключительно для рабочих спецификаций текущих незавершенных задач.
* Каталог **`archive_drafts/`** хранит историю полностью реализованных архитектурных планов, отчетов ревью и технических спецификаций прошлых итераций:
  * **Аудит и архитектура метаданных / I/O:**
    * [`archive_drafts/project_review_plan.md`](archive_drafts/project_review_plan.md) и [`archive_drafts/project_review_report.md`](archive_drafts/project_review_report.md) — план и сводный отчет 8-этапного комплексного аудита кодовой базы и 5-фазного рефакторинга.
    * [`archive_drafts/protocol_sweep_bindings_and_scene_integrity_plan.md`](archive_drafts/protocol_sweep_bindings_and_scene_integrity_plan.md) — унификация протоколов `StepAndShoot`/`CustomSweep`, `Property Binding` и целостности сериализации сцены.
    * [`archive_drafts/handoff_spec_metadata_architecture.md`](archive_drafts/handoff_spec_metadata_architecture.md), [`archive_drafts/metadata_specialization_plan.md`](archive_drafts/metadata_specialization_plan.md) и [`archive_drafts/metadata_feedback.md`](archive_drafts/metadata_feedback.md) — изоляция провайдеров метаданных `ProcedureMetadataCollector` и отказ от нулевых fallback-атрибутов в HDF5.
    * [`archive_drafts/data_manager_write_buffer_plan.md`](archive_drafts/data_manager_write_buffer_plan.md) — буферизация записи целыми чанками HDF5 (`DatasetWriteBuffer`, `data_manager.buffer_size`).
    * [`archive_drafts/simulation_resume_and_accumulation_plan.md`](archive_drafts/simulation_resume_and_accumulation_plan.md) — предварительная инспекция HDF5 и побитово воспроизводимый досчет симуляций (`Stateful Resume`).
  * **Физическое ядро, источники и верификация:**
    * [`archive_drafts/cross_sections_and_source_sampling_plan.md`](archive_drafts/cross_sections_and_source_sampling_plan.md) — таблицы `NIST XCOM v3.1` с краями поглощения, $\mathcal{O}(1)$ лог-индекс, выбор элемента-мишени `ElementCSR`, таблицы Воза и пуассоновский поток распадов.
    * [`archive_drafts/composable_sources_and_secondary_radiation_plan.md`](archive_drafts/composable_sources_and_secondary_radiation_plan.md) — композиционная модель `Source` и архитектура вторичного излучения (`SecondarySource`, `AtomicRelaxationBank`).
    * [`archive_drafts/physics_core_refinement_plan.md`](archive_drafts/physics_core_refinement_plan.md) — точная мажоранта Вудкока, подоболочечные доли `EPDL2017`, полный DFS-каскад `EADL` ($K \to L \to M \to N$) и генеалогия историй.
    * [`archive_drafts/verification_framework_and_collimators_plan.md`](archive_drafts/verification_framework_and_collimators_plan.md), [`archive_drafts/physics_verification_suite_plan.md`](archive_drafts/physics_verification_suite_plan.md) и [`archive_drafts/secondary_radiation_and_genealogy_verification_plan.md`](archive_drafts/secondary_radiation_and_genealogy_verification_plan.md) — спецификации пакетов верификации коллиматоров (`EXP-01..06`) и физического ядра (`EXP-01..08`).
    * [`archive_drafts/profiling_and_bottleneck_analysis_plan.md`](archive_drafts/profiling_and_bottleneck_analysis_plan.md) — архитектура профилировочного стенда `verification/profiling/`.
  * **Графический интерфейс и производительность 3D-вьюпорта:**
    * [`archive_drafts/property_inspector_decomposition_plan.md`](archive_drafts/property_inspector_decomposition_plan.md) — декомпозиция `PropertyInspector` на модульный реестр секций `BaseInspectorSection`.
    * [`archive_drafts/viewport_kinematics_performance_plan.md`](archive_drafts/viewport_kinematics_performance_plan.md) — коалесцирующий рендеринг, иерархия `vtkTransform` и устранение обратных петель синхронизации в 3D-вьюпорте.

