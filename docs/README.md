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
   * Реестр реализованных и отложенных архитектурных решений, планов оптимизации и долгосрочных улучшений (согласно Правилу №11 проекта).

---

## 🗂️ Проектные планы и отчеты (`plans/`)

* **[`plans/project_review_plan.md`](plans/project_review_plan.md)** — План и матрица инвариантов комплексного 8-этапного архитектурного и физического аудита проекта.
* **[`plans/project_review_report.md`](plans/project_review_report.md)** — Сводный отчет результатов аудита, карта консолидации доменных пакетов `tests/` и выполненная 5-фазная дорожная карта исправлений.
* **[`plans/cross_sections_and_source_sampling_plan.md`](plans/cross_sections_and_source_sampling_plan.md)** — План реализации точных сечений NIST XCOM с краями поглощения, $\mathcal{O}(1)$ лог-индекса, выбора элемента-мишени по парциальным сечениям и генерации первичных частиц (Vose's Alias, `@njit`-инжектор, пуассоновский поток).
* **[`plans/simulation_resume_and_accumulation_plan.md`](plans/simulation_resume_and_accumulation_plan.md)** — План механизма предварительного сканирования HDF5 и побитово идентичного досчёта симуляции (`Stateful Resume`).
* **[`plans/composable_sources_and_secondary_radiation_plan.md`](plans/composable_sources_and_secondary_radiation_plan.md)** — Архитектурная спецификация и план перехода к композиционной модели источников (`SpatialDistribution` + `RadiationChannel` для $\gamma, \beta^\pm, \alpha$) и буферизованному вторичному источнику (`SecondarySource`, `SecondaryActivationBuffer`, `AtomicRelaxationBank`).
* **[`plans/physics_core_refinement_plan.md`](plans/physics_core_refinement_plan.md)** — Пофазовый план оздоровления физического ядра по итогам ревью: точная суммарная мажоранта ВудКока, подоболочечные сечения `EPDL` и полный причинный каскад релаксации $K \to L \to M \to N$, LIFO-буфер вторичных частиц, генеалогия историй в `HistoryAssemblerHandler`, ленивая загрузка БД и точечные оптимизации без потери читаемости.

