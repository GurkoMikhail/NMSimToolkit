# Архитектурный бэклог и планы развития NMSimToolkit

В данном документе фиксируются отложенные архитектурные задачи, проектные решения и концепции для будущих итераций развития программного комплекса.

---

## 1. Кинематика и протоколы сканирования: Синхронизация протокол ↔ сцена и версионирование

### Проблема:
* На текущем этапе протоколы сканирования (ОФЭКТ, ПЭТ) могут приводить к неявной перезаписи геометрии сцены (дефолтные радиусы, углы головок) при открытии сцен без явного блока `protocol:`.
* Автоматическая обратная синхронизация «сцена → протокол» (инспекция координат камер для восстановления параметров орбиты) порождает сложности при миграции старых конфигураций на новые схемы протоколов.

### План реализации:
1. **Явное разделение режимов синхронизации:**
   * Протокол не должен мутировать граф сцены в фоновом режиме при загрузке файлов без протокола.
   * Рассмотреть явное действие в UI (кнопка / команда «Привязать протокол к сцене» / «Сформировать траекторию по геометрии») с предварительным предпросмотром изменений (diff).
2. **Система миграции схем конфигураций (Config Schema Migration):**
   * Введение версионирования структуры конфигурационных файлов (`schema_version: 1.x`).
   * Реализация изолированных пайплайнов миграции для автоматического обновления устаревших структур сцен и протоколов до актуального стандарта перед валидацией Pydantic.

---

## 2. Пространственная математика и библиотека 3D-трансформаций [РЕАЛИЗОВАНО]

### Статус:
* **Завершено:** В [`core/other/transform.py`](../core/other/transform.py) реализован канонический класс [`Transform`](../core/other/transform.py) (TRS: `translation`, унитарный кватернион `rotation` на базе `scipy.spatial.transform.Rotation`, `scale`) со строгой валидацией ортогональности матриц поворота, поддержкой прямого и обратного преобразования аффинных матриц $4 \times 4$ и экспортом `MatrixTransformConfig` (`type: "matrix"`).

---

## 3. Модульная сборка детекторных головок (`GammaCamera` со слотами / sockets) [РЕАЛИЗОВАНО]

### Статус:
* **Завершено:** Перевод `GammaCamera` на декларативную архитектуру со слотами (Slots / Sockets) полностью реализован и верифицирован на сквозной модели детекторной головки GE Discovery NM/CT 670 (`verification/collimators/exp06_nema_detector_head.py`).

### Реализованная архитектура:
1. **Узел расчетного ядра (`GammaCameraNode`):**
   * Класс [`GammaCameraNode(CompositeNode)`](../core/scene/gamma_camera_node.py) является чистым составным узлом без собственного физического материала и геометрии.
   * Содержит открытый словарь слотов `slots: Dict[str, str]`, связывающий функциональные роли компонентов (`casing`, `detector_box`, `collimator`, `crystal`, `glass_backend`) с точными именами дочерних узлов `childs`.
   * Полностью удален процедурный генератор `core/geometry/gamma_cameras.py`.
2. **Конфигурационная схема и сериализация:**
   * В [`core/config/models.py`](../core/config/models.py) объявлены Pydantic-модели `GammaCameraSlotsConfig` и `GammaCameraConfig(CompositeNodeConfig)`.
   * Поле `children: List[AnyNodeConfig]` открыто для произвольных дочерних узлов.
   * `SceneBuilder` и `SceneExporter` оперируют строгими слотами без эвристик и угадывания имен по подстрокам.
3. **Инкапсуляция геометрии в ViewModel (`gui/viewmodels/nodes/gamma_camera_vm.py`):**
   * Вся логика параметризации (размер чувствительного поля `detector_size`, толщины слоев, зазор `gap`, защита `shielding_thickness`) и их пересчет инкапсулированы в `GammaCameraViewModel`.
   * Доступ к дочерним компонентам осуществляется через строго типизированные свойства слотов (`crystal_vm`, `collimator_vm`, `casing_vm`, `detector_box_vm`, `glass_backend_vm`).
   * Реализованы фабричные функции `create_default_gamma_camera(...)` (`gui/factories/gamma_camera_factory.py`) и `create_default_gamma_camera_vm(...)` (`gui/viewmodels/nodes/gamma_camera_vm.py`).

### Перспективы развития (Future Work):
* Поддержка пикселированных полупроводниковых детекторов (CZT) с сеточной компоновкой модулей в слоте `crystal`.
* Поддержка коллиматоров произвольной геометрии (веерные, конические, пинхол-коллиматоры) через расширение слотовой спецификации.

---

## 4. Детерминированный RayCasting для периодических коллиматоров [РЕАЛИЗОВАНО]

### Статус:
* **Завершено:** В [`core/geometry/geometry_kernels.py`](../core/geometry/geometry_kernels.py) реализован и верифицирован аналитический детерминированный RayCasting в пространстве периодической гексагональной ячейки (`PeriodicHexPrism`, `_hex_prism_intersect`, `_trace_single_ray`) со 100% физической точностью (Zero-Compromise Physics).
* Выделены константы `GEOMETRY_EPSILON`, `SQRT_THREE`, `BOUNDARY_PUSH_EPSILON`, устранена слепая зона `[0, GEOMETRY_EPSILON]` и обрыв луча при наклонном входе через торец $Z$ в `_hex_prism_intersect`, исправлен клиппинг `closest_dist` родительским объемом в `_trace_single_ray`, а также выровнена фаза квадратных отверстий в `ParametricParallelCollimator`.
* Разработан фреймворк физической верификации коллиматоров (`verification/collimators/exp01..exp06`) со сверкой `DirectParallelCollimator` и `ParametricParallelCollimator` по теории Хола Ангера и паспортным эталонам GE NEMA NU-1 (`NemaPassportSpecification`).

---

## 5. Физическая визуализация воксельных фантомов на базе палитры материалов и глобального псевдорентгена [РЕАЛИЗОВАНО]

### Статус:
* **Завершено:** В [`gui/viewport_3d/voxel_volume_renderer.py`](../gui/viewport_3d/voxel_volume_renderer.py) и [`gui/viewport_3d/material_palette.py`](../gui/viewport_3d/material_palette.py) реализованы ступенчатые передаточные функции VTK с прямым маппингом дискретных ID материалов на физические цвета палитры NIST и суммарный коэффициент линейного ослабления $\mu(E)$ по всем каналам сечений, точный фильтр газовых сред, синхронизация с глобальным режимом `pseudo_xray_mode` (`xray_energy`), ячеечная сетка `cell_data` (`dimensions = (Nx + 1, Ny + 1, Nz + 1)`) с интерполяцией Nearest Neighbor и янтарная рамка выделения фантома.

---

## 6. Строгая статическая типизация переменных биндинга (Property Binding Typing)

### Проблема:
* В первой итерации механизма привязки параметров (Property Binding / UE-Style Variables) переменные `grid_variables` и `zipped_variables` оперируют универсальными числами `float`.
* Отсутствует проверка соответствия физических размерностей на уровне интерфейса (например, попытка привязать переменную углов к координате смещения).

### Согласованное архитектурное решение:
* Введение метаданных типов для переменных протокола: `Length`, `Angle`, `Time`, `Energy`, `Unitless`.
* Фильтрация доступных для бинда переменных в выпадающем меню `[🔗 Bind]` по физической размерности целевого свойства.
* Интеграция валидации размерностей в `BindableDoubleField` при выборе переменной.

---

## 7. Глобальная унификация распределений и скалярных величин в расчетном ядре [РЕАЛИЗОВАНО]

### Статус:
* **Завершено (расширено в Разделе 31):** В [`core/source/sources.py`](../core/source/sources.py) и [`core/config/models.py`](../core/config/models.py) (`SourceConfig`) реализована композиционная модель первичного источника `Source(spatial, channels)` с явными типами пространственного распределения (`PointDistribution` без выделения воксельных массивов, `VoxelDistribution` с `RawDistributionConfig` / `NumpyDistributionConfig`), спектра (`DiscreteSpectrum` для табличных линий `[energy, probability]`, `ContinuousSpectrum` для кусочно-линейных плотностей) и углового распределения (`IsotropicAngular`, `ConeAngular`).

---

## 8. Динамическое отображение значений привязанных переменных в BindableDoubleField при предпросмотре шагов симуляции (Simulation Step/Task Preview)

### Проблема:
* При связывании числового поля с переменной протокола (`Property Binding`) виджет `BindableDoubleField` переводится в режим `ReadOnly` и блокирует ручное редактирование, отображая имя привязанной переменной на кнопке связи (`🔗 ${var}`).
* При этом в самом поле `QDoubleSpinBox` сохраняется статическое базовое значение узла сцены. Поле не отражает фактическое вычисленное значение переменной для текущей выбранной задачи из пула свипа (`SweepTask`) или выбранного номера шага процедуры при предпросмотре.
* Механизм предпросмотра шага симуляции (`task/step preview`) в текущей реализации требует аудита и стабилизации консистенции состояния сцены и отображения значений.

### Согласованное архитектурное решение / План реализации:
1. **Аудит и стабилизация системы предпросмотра шагов (Step & Task Preview System):**
   - Провести ревизию механизма генерации пула задач симуляции (`SweepCompiler` / `SweepTask`) и предпросмотра шагов для всех типов процедур (`StepAndShootProcedureViewModel`, `SpectProcedureViewModel`, `CustomSweepProcedureViewModel`).
   - Обеспечить детерминированное извлечение словаря значений переменных `Dict[str, float]` для каждого конкретного шага симуляции.
2. **Реактивное обновление значений в `BindableDoubleField` при навигации по шагам:**
   - Реализовать во `ViewModel` / контроллере интерфейса передачу текущего контекста значений шага (`step_variable_values: Dict[str, float]`) в `PropertyInspector`.
   - При смене текущего шага предпросмотра, если поле привязано к переменной `${var}`, программно обновлять отображаемое в `QDoubleSpinBox` числовое значение (`setValue(val)`) с учетом единиц измерения, сохраняя блокировку редактирования (`ReadOnly`).
   - Реализовать информативный `tooltip` для заблокированного поля (например: *«Шаг 3: 45.00 deg (значение переменной: ${gantry_angle})»*), гарантируя наглядность и обратную связь для оператора.

---

## 9. Поддержка Property Binding для временных интервалов симуляции (`start_time` и `stop_time`) и динамического фреймирования [РЕАЛИЗОВАНО]

### Статус:
* **Завершено:**
  1. **Временная шкала `StepAndShoot`, авто-подстановка макросов и запись в HDF5:**
     * В [`StepAndShootProtocolConfig`](../core/config/models.py), [`StepAndShootProcedureViewModel`](../gui/viewmodels/procedure_viewmodel.py) и [`ProcedureInspectorSection`](../gui/views/inspectors/procedure_section.py) реализованы параметры и элементы управления `initial_time` и `sequential_time` для настройки начального смещения $t_0$ и последовательного хронологического отсчета времени между ракурсами.
     * В [`SweepCompiler.compile_protocol`](../core/config/sweep_compiler.py) реализована генерация переменных `start_time`, `stop_time` и `step_time` во внутренних единицах `hepunits`, а также автоматическая подстановка шаблонов `${start_time}` и `${stop_time}` в `simulation_manager` (`SweepCompiler.apply_protocol_defaults`, [`OrchestratorSession._get_start_time_cfg`](../gui/controllers/orchestrator_session.py)).
     * В [`DataManager`](../core/data/data_manager.py) и [`ProcedureMetadataCollector`](../core/data/metadata_collector.py) реализована запись фактических границ интервала каждой задачи (`actual_start_time`, `actual_stop_time`, `frame_duration` в `/metadata/tasks/task_{id}`), кумулятивное обновление `/metadata/gantry/frame_duration` и бесшовный досчёт симуляции (`inspect_resume_state`) с сохранением `rng_state`, `t_ref`, `t_last`, `pending_arrival_time`, `batch_capacity` и `particle_id_end`.
  2. **Интеграция `BindableDoubleField` для `start_time` и `stop_time` в GUI и полный Roundtrip:**
     * В [`BaseProcedureViewModel`](../gui/viewmodels/procedure_viewmodel.py) и [`CustomSweepProcedureViewModel`](../gui/viewmodels/procedure_viewmodel.py) добавлены свойства `start_time` и `stop_time` с двусторонней синхронизацией `bindings["start_time"]`, `bindings["stop_time"]` и `bindings_registry["simulation_manager"]`.
     * В [`ProcedureInspectorSection`](../gui/views/inspectors/procedure_section.py) для `CustomSweep` добавлена секция временного интервала с полями [`BindableDoubleField`](../gui/views/widgets/bindable_field.py) (`spin_start_time`, `spin_stop_time`, `unit="s"`), а в [`OrchestratorSession`](../gui/controllers/orchestrator_session.py) и [`MainWindow`](../gui/views/main_window.py) обеспечен полный Roundtrip численных значений и строковых макросов `"${var} s"`.

---

## 10. Математический конвейер вычисляемых выражений над BindableVariable (Computed Variables / Math Operations Grid)

### Проблема:
* Физические параметры протокола часто задаются в канонической лабораторной системе отсчета (например, «чистый радиус орбиты» $R$ от изоцентра до коллиматора, или базовый угол поворота ротора $\theta$).
* При этом пространственное положение компонентов сцены требует учета их геометрических габаритов или фазовых сдвигов:
  - Координата $Y$ центра гамма-камеры равна $R + \text{half\_thickness}$;
  - Угол второй противоположной детекторной головки равен $\theta + 180^\circ$;
  - Смещение коллиматора по $Z$ требует масштабирования или интерполяции.
* В настоящее время для таких преобразований требуется либо зашивать формулы в специализированный код кинематики, либо вручную высчитывать массивы чисел в таблицах.

### Согласованное архитектурное решение / План реализации:
1. **Табличный конвейер математических операций (Math Operations Grid):**
   * Расширение функционала `CustomSweep` таблицей вычисляемых выражений из 4 столбцов:
     | Левый операнд (Left) | Операция (Op) | Правый операнд (Right) | Результирующий бинд (Result Target) |
     | :--- | :---: | :--- | :--- |
     | `radius` (🔗 Bind) | `+` | `half_thickness` (число / 🔗) | `camera_1_y` (🔗 Result Bind) |
     | `gantry_angle` (🔗 Bind) | `+` | `180.0` (число) | `camera_2_angle` (🔗 Result Bind) |
     | `bed_velocity` (🔗 Bind) | `*` | `step_time` (🔗 Bind) | `bed_delta_z` (🔗 Result Bind) |

2. **Правила операндов и поддерживаемые операции:**
   * Операнды могут быть:
     - Именем переменной протокола (`BindableVariable` из Grid или Zipped);
     - Числовой константой (`float`).
   * Поддерживаемые операции: `+`, `-`, `*`, `/`, `mod`, `deg2rad`, `rad2deg`.
   * Результирующее имя переменной (`Result Target`) автоматически регистрируется в реестре доступных переменных протокола и сразу появляется в выпадающем меню `[🔗 Bind]` для назначения на любые свойства узлов сцены.

3. **Интеграция с `SweepCompiler` и генератором задач:**
   * Перед генерацией задач компилятор траекторий вычисляет топологический порядок выражений (DAG).
   * На каждом шаге симуляции вычисляемые переменные автоматически рассчитываются и подставляются в контекст задачи `${camera_1_y}` для трансляции в геометрию.

---

## 11. Интеллектуальный парсинг и конвертация единиц измерения при вводе в текстовые и чипсовые поля (Natural Unit Input Parsing) [РЕАЛИЗОВАНО]

### Статус:
* **Завершено:**
  1. **Единый парсер размерных величин и конвертация макросов (`core/config/units.py`, `core/config/sweep_compiler.py`):**
     * В [`core/config/units.py`](../core/config/units.py) сосредоточены реестр `ureg`, словарь русско-английских алиасов `UNIT_ALIASES`, функции [`parse_unit_value`](../core/config/units.py), [`parse_unit_tokens`](../core/config/units.py) (с проверкой физической совместимости категорий `length`, `energy`, `time`, `angle`, `activity`, поддержкой выражений с `pi`/`π` и конвертацией в `default_unit` или `hepunits`), `unit_validator_factory` и [`convert_from_hepunits`](../core/config/units.py).
     * В [`SweepCompiler.inject_variables`](../core/config/sweep_compiler.py) реализована поддержка синтаксиса `${var unit}` в одиночных полях и составных строковых шаблонах.
  2. **Виджеты с поддержкой размерного ввода (`UnitAwareDoubleSpinBox`, `BindableDoubleField`, `GridChip`, `GridVariableChipsRow`, `GridRangeDialog`):**
     * В [`gui/views/widgets/bindable_field.py`](../gui/views/widgets/bindable_field.py) реализован подкласс [`UnitAwareDoubleSpinBox`](../gui/views/widgets/bindable_field.py) и параметр `unit` в [`BindableDoubleField`](../gui/views/widgets/bindable_field.py) (с автовыводом единицы из `suffix`), позволяющие вводить выражения вида `"25 cm"`, `"140 keV"`, `"pi/2 rad"`, `"2 min"` прямо в спинбокс с автоматическим пересчетом в целевую единицу поля.
     * В [`gui/views/widgets/grid_chips_widget.py`](../gui/views/widgets/grid_chips_widget.py) реализован автоматический вывод базовых единиц стандартных переменных (`infer_variable_default_unit`) и парсинг размерных строк при инлайн-редактировании `GridChip`, пакетном добавлении значений в `GridVariableChipsRow` и генерации диапазонов в `GridRangeDialog`.

---

## 12. Расширение и многоуровневая архитектура телеметрии и логирования симуляций (Advanced Logging Architecture)

### Контекст и цели:
В ходе восстановления и модернизации файлового логирования через конфигурацию YAML (`LoggingConfig`) реализован базовый каркас: изоляция логов задач воркеров (`task_{task_id}.log`), логирование оркестратора (`orchestrator.log`) и строгое соблюдение Zero-Overhead на горячем пути переноса частиц (отсутствие микро-логирования отдельных частиц или проверок геометрии в циклах физики).
Для дальнейшего развития подсистемы логирования требуется детальный план расширения охвата событий расчетного ядра и интеграции с внешними каналами оповещения.

### Анализ необходимых уровней логирования и событий:

1. **Макро-события оркестрации и пакетирования (`core.config.orchestrator`):**
   * `INFO`: Старт пакета моделирования, суммарное число задач, размер пула (`pool_size`), сгенерированные сиды генератора случайных чисел `SeedSequence`.
   * `INFO`: Успешное завершение всего пакета задач, общее астрономическое время выполнения, средняя производительность (число задач в секунду).
   * `WARNING`: Обнаружение задержек ввода-вывода или повторных блокировок файлов.
   * `ERROR`: Фатальные исключения в оркестраторе или сбои рабочих процессов с фиксацией трассировки стека (`exc_info=True`).

2. **Жизненный цикл воркера симуляции (`core.config.simulation_worker`):**
   * `INFO`: Старт отдельной задачи с фиксацией `task_id`, `seed` и распакованного контекста варьируемых параметров (`_context`).
   * `DEBUG`: Детализированный отчет сборки графа сцены (`SceneBuilder`): количество загруженных узлов, воксельных матриц, материалов NIST, активных процессов переноса (`propagator.processes`).
   * `INFO`: Завершение симуляции: длительность расчета в секундах, итоговый путь к выходному HDF5-файлу.
   * `ERROR`: Исключения на этапе сборки сцены, инициализации метаданных или выполнения симуляции с немедленной записью в HDF5-метаданные (`status="failed"`) и файл лога задачи.

3. **Сбор данных, буферизация и I/O (`core.data.data_manager`):**
   * `DEBUG`: Инициализация схемы HDF5, регистрация обработчиков (`DirectStreamHandler`, `SensitiveVolumeHandler`, `HistoryAssemblerHandler`, `DoseMapHandler`).
   * `WARNING`: Срабатывание механизма повторных попыток записи `_write_with_retry` (`retry_index > 0`) при временной конкурентной блокировке файла HDF5 (`BlockingIOError` / `OSError`).
   * `INFO`: Завершение сессии записи HDF5: итоговое количество сохраненных чанков событий, размер HDF5-файла на диске.

4. **Физический менеджер моделирования (`core.transport.simulation_managers`):**
   * `INFO`: Старт и остановка физического таймера (`global_timer`), моделируемый интервал времени (`stop_time`).
   * `DEBUG`: Периодическая макро-статистика по завершении обработки крупных чанков буфера взаимодействия (например, каждые $10^5$ частиц): доля поглощенных частиц, частиц вышедших за границы мира (`escaped`), средняя глубина трекинга.
   * ⛔ **Строгий запрет (Zero-Overhead):** Никаких логов внутри горячих функций ядра: `_invalidate_by_volume`, `_step`, `woodcock_tracking_kernel`, циклов физических процессов.

5. **Каналы нотификации и алертинга (Monitoring & Notification):**
   * В [`infra/monitoring/telegram.py`](../infra/monitoring/telegram.py) реализован `TeleBotHandler` с чтением учетных данных из переменных окружения; для декларативной конфигурации требуется добавить в [`LoggingConfig`](../core/config/models.py#L315-L357) опциональную секцию `telegram: Optional[TelegramLoggingConfig] = None` (`token`, `chat_id`, `min_level="WARNING"`), позволяющую автоматически отправлять уведомления об ошибках и окончании длительных серий симуляций из YAML.

---

## 13. Архитектура параллельного ввода-вывода: Lock-Free шардирование и HDF5 Virtual Datasets (VDS)

### Проблема:
* В [`core/config/orchestrator.py`](../core/config/orchestrator.py) параллельный пул воркеров использует общий межпроцессный замок `multiprocessing_manager.Lock()` для каждого выходного файла HDF5.
* Внутри каждого воркера класс [`DataManager`](../core/data/data_manager.py) при каждом сбросе чанков данных вызывает `_write_with_retry` с циклом повторных попыток (до 100 раз с `time.sleep(0.1)`), открывая и закрывая `h5py.File(..., "a")`.
* По данным бенчмарка масштабируемости (`verification/profiling/orchestrator_scaling.py`, Раздел 6 `PROFILING_REPORT.md`) при `pool_size = 4` ускорение составляет `2.48x–2.49x` (эффективность `61%–62%`), а при масштабировании на десятки воркеров и частых сбросах детектора общая блокировка файла порождает конкуренцию за дисковый мьютекс (I/O lock contention) и риск `BlockingIOError`.

### Согласованное архитектурное решение / План реализации:
1. **Изолированная запись задач (Lock-Free Sharding):**
   * Каждый воркер пишет строго в собственный независимый файл-шард `output data/shards/{simulation_name}_task_{task_id}.h5` без межпроцессных блокировок и без `_write_with_retry` (с удержанием открытого дескриптора `h5py.File` на время работы задачи и поддержкой предварительной инспекции `inspect_resume_state`).
2. **Агрегация через HDF5 Virtual Datasets (VDS):**
   * По завершении всех задач оркестратор собирает единый мастер-файл `output data/{simulation_name}.h5` через стандартное API `h5py.VirtualLayout` / `VirtualSource` (HDF5 VDS).
   * Просмотрщик `ResultsViewer` и внешние алгоритмы реконструкции (CASToR, PyTomography) работают с единым непрерывным датасетом с нулевым оверхедом копирования.

---

## 14. $\mathcal{O}(1)$ поиск интервала энергетической сетки для интерполяции макроскопических сечений (двухуровневый лог-индекс) [РЕАЛИЗОВАНО]

### Статус:
* **Завершено (Фаза 3 плана [`docs/archive_drafts/cross_sections_and_source_sampling_plan.md`](archive_drafts/cross_sections_and_source_sampling_plan.md)):**
  1. **Структуры данных и инварианты ([`core/materials/material_bank.py`](../core/materials/material_bank.py)):** в `MaterialPointerDType` добавлено поле `lookup_offset: Index`; в `MaterialBank` добавлены предвычисленные логарифмы сеток и сечений (`physics_log_energy_grid`, `physics_log_lac_table`), плоский массив начальных индексов лог-корзин `lookup_bin_start` длины `num_scene_materials * lookup_num_bins` и скалярные параметры индекса (`lookup_log_e_min`, `lookup_inv_dlog_e`, `lookup_num_bins = 512`, `lookup_max_advance`); в `MaterialBank._validate()` реализована проверка форм/типов всех буферов, границ указателей, а также положительности и монотонности `physics_energy_grid` и `lookup_bin_start` внутри каждого материала.
  2. **Построение индекса и контроль `lookup_max_advance` ([`core/physics/physics_compiler.py`](../core/physics/physics_compiler.py)):** в `PhysicsCompiler._build_material_bank` формируются 512 равномерных по $\ln E$ корзин в диапазоне `[E_min, E_max]`, вычисляются `bin_start[b] = searchsorted(grid, E_b, side='right') - 1` с IEEE 754 `nextafter`-защитой от перескока границ корзин при округлении плавающей точки и контролируется жесткое предусловие `lookup_max_advance <= max_allowed_advance` (`MAX_LOOKUP_ADVANCE_LIMIT = 16`, на таблицах NIST XCOM `lookup_max_advance <= 5`).
  3. **Ядра поиска интервала и интерполяции сечений ([`core/physics/physics_kernels.py`](../core/physics/physics_kernels.py), [`core/transport/transport_kernels.py`](../core/transport/transport_kernels.py)):** реализованы `@njit(cache=True, inline='always')` функции `_compute_log_energy_and_bin`, `_locate_row_with_linear`, `_locate_row` и `_get_macroscopic_cross_sections`, обеспечивающие побитовое совпадение (`0 ULP`) с эталонным `np.searchsorted(..., side='right')` на всех 12 материалах базы данных, узлах сеток, парах/тройках краев поглощения, окрестностях $\pm 1\text{ ULP}$ и произвольных энергиях; за счет доминирования цикла `while` на верхнем уровне CFG и развернутой интерполяции без вложенного цикла `for` проход `RefCountPrunePass` в Numba полностью устраняет внутренние атомарные операции `NRT_incref`/`NRT_decref` в горячем цикле (`M1a`: `94.00 -> 47.66 нс/запрос`, ускорение `1.97x`; `M1b`: `191.91 -> 77.59 нс/шаг`, ускорение `2.47x`; доля `P5_Woodcock_Transport` на `W3`: `8.73%`).

---

## 15. Генерация первичных частиц: Vose's Alias, `@njit`-инжектор и пуассоновский поток распадов [РЕАЛИЗОВАНО]

### Статус:
* **Завершено (Фазы 4–5 плана [`docs/archive_drafts/cross_sections_and_source_sampling_plan.md`](archive_drafts/cross_sections_and_source_sampling_plan.md)):**
  1. **Таблицы Воза и компактный `SourceBuffer` ([`core/source/alias_tables.py`](../core/source/alias_tables.py), [`core/source/sources.py`](../core/source/sources.py), [`core/source/source_buffer.py`](../core/source/source_buffer.py), [`core/source/source_compiler.py`](../core/source/source_compiler.py)):** реализовано построение таблиц псевдонимов Уокера–Воза `build_alias_tables` за $\mathcal{O}(K)$ (`prob: float64`, `alias: int32`) для воксельных распределений и энергетических спектров, хранение разреженных ненулевых вокселей в виде плоских индексов `int32` и компиляция всех активных источников сцены в единый иммутабельный `NamedTuple` `SourceBuffer`.
  2. **Zero-Allocation `@njit`-ядра выборки и пуассоновского потока ([`core/source/source_kernels.py`](../core/source/source_kernels.py)):** реализованы примитивы `_sample_alias`, `_sample_voxel_position`, `_sample_isotropic_direction`, `_sample_cone_direction`, `_write_primary`, `_emit_primary_from_source` и пуассоновское ядро `inject_poisson_sources_kernel` с прореживанием Льюиса–Шедлера ($A_{\max} = \sum_s A_s(t_{\text{ref}})$), проверкой наличия свободного слота в `ParticleBank` до обращения к ГСЧ, сохранением отложенного кандидата `pending_arrival_time` при достижении $t \ge \text{stop\_time}$ и точной обрезкой по `stop_time`.
  3. **Единый ГСЧ симуляции и бесшовный досчёт ([`core/transport/simulation_managers.py`](../core/transport/simulation_managers.py), [`core/data/data_manager.py`](../core/data/data_manager.py), [`core/data/metadata_collector.py`](../core/data/metadata_collector.py), [`core/config/simulation_worker.py`](../core/config/simulation_worker.py)):** в `SimulationManager` используется единый генератор `self.rng` (`self.rng_ctx`) на весь поток симуляции (и для `inject_poisson_sources_kernel`, и для `ParticlePropagator`), добавлен параметр `batch_capacity`, полностью удалены `_calculate_time_step` (метод Ньютона), `_distribute_quotas`, `MIN_TIME_STEP`, блочные методы `generate_*` и поле `Source.rng`; в паспортах задач HDF5 `/metadata/tasks/task_{id}` сохраняются и валидируются при досчёте единый `rng_state`, `t_ref`, `t_last`, `pending_arrival_time`, `batch_capacity`, что гарантирует побитовую независимость прямого потока `InitialState` от `batch_capacity` и побитовую идентичность `[0, T_1] + [T_1, T_2] ≡ [0, T_2]`.

---

## 16. Канонический кинематический тип `Transform` (TRS) и устранение Gimbal Lock [РЕАЛИЗОВАНО — см. Раздел 2]

### Статус:
* **Завершено:** Полностью консолидировано с Разделом 2 ([`core/other/transform.py`](../core/other/transform.py)).

---

## 17. Мульти-акторная визуализация нескольких сеток дозы в `DoseVolumeRenderer` [РЕАЛИЗОВАНО]

### Статус:
* **Завершено:** В [`DoseVolumeRenderer`](../gui/viewport_3d/dose_volume_renderer.py) внедрены датакласс [`DoseActorEntry`](../gui/viewport_3d/dose_volume_renderer.py) и реестр `_entries: Dict[str, DoseActorEntry]`, хранящий независимые `pv.ImageData`, `volume_actor`, `volume_mapper`, `volume_property` и матрицы трансформации для каждой именованной сетки дозы (`grid_name`). В [`SceneViewportController`](../gui/controllers/viewport_controller.py) (`on_dose_volume_received`, `on_node_transform_changed`, `on_node_property_changed`, `on_node_removed`) реализовано одновременное обновление всех активных сеток из словаря `Dict[str, np.ndarray]` с индивидуальными `voxel_size`, `origin`, `global_matrix`, синхронизацией видимости и удалением акторов при удалении `DoseGridViewModel`.

---

## 18. Декомпозиция процедурной геометрии манипулятора `TransformGizmo`

### Проблема:
* Модуль [`gui/viewport_3d/transform_gizmo.py`](../gui/viewport_3d/transform_gizmo.py) совмещает процедурную генерацию полигональных VTK-мешей стрелок, дуг, плоскостей и кубов масштабирования с математикой пересечения лучей мыши (Ray-Plane / Ray-Line Intersection, перевод вектора перемещения `filtered_delta` в базис родителя) и обработкой событий перетаскивания.

### Согласованное архитектурное решение / План реализации:
1. **Выделение построителя геометрии (`GizmoMeshBuilder`):**
   * Вынос процедурного создания `pv.PolyData` для всех осей и режимов (`TRANSLATE`, `ROTATE`, `SCALE`) в изолированный модуль `gui/viewport_3d/gizmo_mesh_builder.py`.
2. **Выделение математического солвера проекции луча (`GizmoRayProjector`):**
   * Изоляция чистых геометрических функций вычисления проекции курсора на ось/плоскость и дискретного снэппинга от состояния VTK-рендерера.

---

## 19. Предрасчет обратных матриц трансформации на шаге симуляции (`GeometryCompiler`)

### Проблема:
* При компиляции иерархии сцены или обновлении кинематического положения узлов на шаге томографического сканирования обратные матрицы перехода `global_to_local` в [`GeometryCompiler`](../core/geometry/geometry_compiler.py) вычисляются через общий `np.linalg.inv(matrix)` для каждого объема.

### Согласованное архитектурное решение / План реализации:
1. **Аналитическое обращение ортонормированных аффинных матриц SE(3):**
   * Использование блочной структуры жесткого преобразования $\mathbf{M}^{-1} = \begin{bmatrix} \mathbf{R}^T & -\mathbf{R}^T \mathbf{t} \\ \mathbf{0}^T & 1 \end{bmatrix}$ вместо универсального LU-разложения `np.linalg.inv`, что ускоряет перекомпиляцию сцены между шагами свипа и исключает численную деградацию ортогональности.

---

## 20. Полная унификация имен свойств без суффиксов единиц в `gui/viewmodels/` и `gui/viewport_3d/` [РЕАЛИЗОВАНО]

### Статус:
* **Завершено:** Полностью устранены суффиксы единиц измерения (`_deg`, `_rad`) в [`core/geometry/spect_kinematics.py`](../core/geometry/spect_kinematics.py) (`compute_orbit_matrix`, `compute_spect_poses`), [`gui/viewmodels/nodes/gantry_vm.py`](../gui/viewmodels/nodes/gantry_vm.py) (`gantry_angle`), [`gui/views/inspectors/gantry_section.py`](../gui/views/inspectors/gantry_section.py), [`gui/viewport_3d/spect_manipulator.py`](../gui/viewport_3d/spect_manipulator.py) (`angle`, `delta_angle`), [`gui/viewport_3d/kinematic_constraints.py`](../gui/viewport_3d/kinematic_constraints.py) (`proposed_angle`, `angle`, `roll`, `gantry_angle`) и [`gui/controllers/viewport_controller.py`](../gui/controllers/viewport_controller.py) (`_extract_camera_roll`, `angle`, `roll`).

---

## 21. Явное разделение режимов буферизации `DoseMapHandler` (In-Memory vs IPC `SharedMemory`)

### Проблема:
* В [`DoseMapHandler`](../core/data/dose_map_handler.py) и [`DoseGridEntry`](../core/data/dose_map_handler.py) булевый флаг `create_shm: bool = True` совмещает две разные обязанности: выбор между выделением буфера в разделяемой памяти ОС (`multiprocessing.shared_memory.SharedMemory`) и ролью процесса (создатель против клиента).
* При `create_shm=True` (дефолт в headless/CLI-запуске [`simulation_worker_task`](../core/config/simulation_worker.py), когда `shm_name` не задан) воркер ненужно создает именованные сегменты `SharedMemory` в ядре ОС, хотя никакой процесс GUI их не читает.
* При `create_shm=False` `DoseGridEntry._init_shared_memory` безусловно пытается подключиться к существующему сегменту `SharedMemory(name=self.shm_name, create=False)`, перехватывает `FileNotFoundError`, спамит предупреждениями `WARNING: SharedMemory '...' для сетки '...' не найден.` и лишь затем откатывается на локальный массив `np.zeros(self.grid_shape, dtype=np.float64)`.

### Согласованное архитектурное решение / План реализации:
1. **Трехрежимная стратегия хранения буфера дозы (`shm_mode: Literal["none", "create", "attach"]` или `shm_name: Optional[str] = None`):**
   * Если `shm_name is None` (штатный CLI/headless-режим и автономные тесты без GUI-стриминга), `DoseGridEntry` сразу выделяет локальный массив `np.zeros(self.grid_shape, dtype=np.float64)` без системных вызовов `shared_memory.SharedMemory` и без ложных предупреждений в лог.
   * Если `shm_name` задан явно, режим `create_shm=True` создает сегмент в родительской сессии GUI (`OrchestratorSession`), а `create_shm=False` подключается к нему из воркера.

---

## 22. Устранение повторной компиляции фабрик замыканий Numba при инстанциации `ParticlePropagator` и `Process` (Приоритет P0)

### Проблема:
* По результатам комплексного профилирования (`verification/profiling/step_profiler.py`, Разделы 3.2 и 8.1 [`PROFILING_REPORT.md`](../verification/reports/profiling/PROFILING_REPORT.md)) создание каждого нового экземпляра [`ParticlePropagator`](../core/transport/propagator.py) приводит к принудительной перекомпиляции Numba/LLVM (**`~3.57 с` Cold Propagator Overhead** на инстанс, тогда как чистое время расчета `Warm Steady-State` для `150,000–300,000` историй с полной записью в HDF5 составляет всего **`0.32–0.80 с`**, т. е. перекомпиляция замедляет короткие запуски в **`5.4x – 12.3x` раз**):
  1. Конструкторы [`PhotoelectricEffect.__init__`](../core/physics/processes.py), [`CoherentScattering.__init__`](../core/physics/processes.py) и [`ComptonScattering.__init__`](../core/physics/processes.py) при каждом создании объекта вызывают фабрики [`make_photoelectric_kernel`](../core/physics/processes_kernels.py), [`make_coherent_kernel`](../core/physics/processes_kernels.py) и [`make_compton_kernel`](../core/physics/processes_kernels.py) (причем `ComptonScattering` через `super().__init__` сначала вызывает `make_coherent_kernel` и тут же перезаписывает `self._kernel`).
  2. Конструктор [`ParticlePropagator.__init__`](../core/transport/propagator.py) вызывает фабрику [`make_transport_kernel(self.process_ids)`](../core/transport/transport_kernels.py).
  3. Поскольку внутри этих фабрик функции `@njit(cache=True)` создаются заново как локальные замыкания (захватывающие свежие экземпляры `_device_func` и массив `process_ids`), Numba создает новые объекты `CPUDispatcher` и на первом шаге симуляции заново запускает полную компиляцию LLVM.

### Согласованное архитектурное решение / План реализации:
1. **Декомпозиция ядер процессов на уровень модуля и кэширование фабрик:**
   * Вынести `@njit(cache=True)`-ядра `_photoelectric_kernel`, `_compton_kernel`, `_coherent_kernel` и их `_device_func` на верхний уровень [`core/physics/processes_kernels.py`](../core/physics/processes_kernels.py) (передавая `process_id` аргументом либо кэшируя фабрики через `@functools.lru_cache`).
   * Исключить лишний вызов `make_coherent_kernel` при инициализации `ComptonScattering`.
2. **Кэширование `make_transport_kernel` по неизменяемой сигнатуре процессов:**
   * Кэшировать скомпилированный диспетчер в [`core/transport/transport_kernels.py`](../core/transport/transport_kernels.py) по ключу `tuple(int(pid) for pid in process_ids)` (либо передавать `process_ids` аргументом в top-level `@njit(cache=True)` ядро), сокращая инициализацию `ParticlePropagator` с `~3.57 с` до `< 1 мс`.

---

## 23. Алгоритмическая оптимизация и векторизация горячих узлов по результатам микробенчмарков `M1..M7`

### Проблема:
* Изолированные микробенчмарки ([`verification/profiling/micro_benchmarks.py`](../verification/profiling/micro_benchmarks.py), Раздел 5 [`PROFILING_REPORT.md`](../verification/reports/profiling/PROFILING_REPORT.md)) зафиксировали метрики 5 алгоритмических узких мест (`M1..M5`) и 2 эталонных соотношений ядер (`M6..M7`):
  1. **`M1_CrossSections` (Интерполяция сечений LAC в Вудкоке):** на каждую историю приходится до `17.82` вызовов бинарного поиска `np.searchsorted` (`39.0 нс/оп` против `7.2 нс/оп` на равномерной лог-сетке, ускорение **`5.44x`**).
  2. **`M2_EmissionTableInit` (Инициализация `EmissionTable` воксельного фантома):** построение полного 3D `np.meshgrid` + `np.stack` на сетках $128\times 128\times 92$ тратит `21.1 мс` против `4.7 мс` при разреженной инициализации (ускорение **`4.46x`**).
  3. **`M3_VoxelPositionSampling` (Генерация позиций в `Source`):** выбор активных вокселей через `rng.choice(origins, size=N, p=probabilities)` тратит `125.8 нс/частицу` против `19.5 нс/частицу` для `Vose's Alias + Direct SoA` (ускорение **`6.44x`**).
  4. **`M4_SensitiveVolumeMapping` ([`SensitiveVolumeHandler`](../core/data/data_handlers.py)):** фильтрация и маппинг чанка через цикл Python с `dtype=object` тратит `87.2 нс/событие` против `2.5 нс/событие` для целочисленного LUT (ускорение **`34.63x`**).
  5. **`M5_HistoryAssemblerFiltering` ([`HistoryAssemblerHandler`](../core/data/data_handlers.py)):** фильтрация взаимодействий через `np.intersect1d` и 4 повторных вызова `np.isin` тратит `67.5 нс/событие` против `2.3 нс/событие` при прямой булевой индексации (ускорение **`28.87x`**).
  6. **Справочные метрики ядер (`M6_GeometryPrimitives`, `M7_TransportVsProcessKernel`):** аналитическое пересечение `_hex_prism_intersect` (Voronoi 6-slab) занимает `22.0 нс/луч` против `3.0 нс/луч` для `_box_intersect` (`7.33x`); один шаг `cast_path + _transport_kernel` занимает `275.0 нс/частицу` против `335.4 нс/частицу` для `_compton_kernel + rotate` (`0.82x`).

### Согласованное архитектурное решение / План реализации:
1. **[РЕАЛИЗОВАНО — см. Разделы 14 и 15] $\mathcal{O}(1)$ поиск интервала энергетической сетки (`M1`, см. Раздел 14):**
   * Двухуровневый лог-индекс (общая сетка корзин по $\ln E$ + таблица `bin_start` поверх точных узлов NIST) вместо бинарного поиска `np.searchsorted`; побитовое совпадение результата интерполяции. Прототип `M1` (`5.44x`) измерен для чисто равномерной таблицы — ускорение двухуровневой схемы подлежит повторному замеру.
2. **[РЕАЛИЗОВАНО — см. Разделы 14 и 15] `Vose's Alias Method` и `@njit`-инжектор в `Source` (`M3` `6.44x`, см. Раздел 15):**
   * Разреженная инициализация (`M2`) незначима: хранение таблицы эмиссии уже разреженное, полный `np.meshgrid` строится однократно.
   * Предрасчет таблиц `prob` и `alias` (метод псевдонимов Уокера–Воза) для выборки индекса вокселя за $\mathcal{O}(1)$ и прямая генерация `x, y, z` в SoA-массивы `ParticleBank`.
3. **[РЕАЛИЗОВАНО] Векторизованные целочисленные LUT и причинно-следственная сборка историй в [`core/data/data_handlers.py`](../core/data/data_handlers.py):**
   * Замена Python-цикла со строками `dtype=object` и `np.isin` в [`SensitiveVolumeHandler`](../core/data/data_handlers.py) на предрассчитанные булеву маску `_is_target_lut` и целочисленную таблицу отображения `_volume_to_group_lut` по `volume_id`.
   * Перевод [`HistoryAssemblerHandler`](../core/data/data_handlers.py) с глобальной конкатенации `np.intersect1d` + `np.isin` на инкрементальную сборку причинных семей по `parent_ID` с удержанием ветвей при наличии ожидающих в `SecondaryActivationBuffer` потомков (`pending_parent_ids`) и сбросом полных семей только после завершения всех участников *(де-питонизация и перевод на плоский `@njit`-реестр `GenealogyTracker` выполнены в Разделе 35)*.

---

## 24. Клиппинг времени экспозиции в `SimulationManager._replenish_bank`, двухфазная динамика банка (`Full-Bank` vs `Tail Depletion`) и разделение `batch_capacity` и квоты историй

### Исходная проблема (устранена в п. 15) и динамика банка:
* Ранее в [`SimulationManager.__init__`](../core/transport/simulation_managers.py) аргумент `particles_number` задавал емкость пула [`ParticleBank.allocate(self.particles_number)`](../core/particles/particles.py) без отдельного параметра `batch_capacity`, а в `_replenish_bank` при вычислении шага методом Ньютона отсутствовало ограничение `target_time <= self.stop_time` из-за блочно-векторизованной генерации в `Source.inject` (при переходе на пуассоновский `@njit`-инжектор `inject_poisson_sources_kernel` и параметр `batch_capacity` обе проблемы полностью устранены).
* **Двухфазная динамика банка на 6,000,000 историй ([`verification/profiling/batch_size_benchmark.py`](../verification/profiling/batch_size_benchmark.py), Разделы 3.3, 7 и 8.2 [`PROFILING_REPORT.md`](../verification/reports/profiling/PROFILING_REPORT.md)):**
  1. **Малые батчи (`2,500 – 5,000`):** требуют тысяч вызовов `Source.inject`; в воксельном фантоме `W2_NEMA_Tb161` генерация источника съедает **`32.5% – 34.8%`** времени стационарной фазы (`245–247 тыс. ист./с` против `413–437 тыс. ист./с` в оптимуме).
  2. **Оптимальный стационарный диапазон (`30,000 – 120,000`):** обеспечивает пик пропускной способности как в стационарной фазе `Full-Bank Sustained Phase`, так и по сквозному времени (**`2.13 – 2.16 млн ист./с`** в `W1_PointSource` при `30,000–60,000` и **`403.5 – 436.7 тыс. ист./с`** в `W2_NEMA_Tb161` при `60,000–120,000`), снижая долю `Source.inject` до `9.7%–10.8%` и удерживая долю хвостовой фазы `Tail Depletion Phase` в пределах `0.6%–1.1%`.
  3. **Сверхбольшие батчи (`250,000 – 500,000`) и замедление на хвосте (`Tail Depletion Phase`):** рабочий набор SoA-массивов (`20–40 МБ`) выходит за пределы L3-кэша CPU (снижая скорость `Full-Bank` в `W1` на `9%–14%`), а на хвостовой фазе долетывания последних частиц (когда среднее заполнение банка падает до `2.6%–30.1%`) удельная скорость чистого трекинга (`Треков/с`) падает в **`1.23x – 3.79x` раз** из-за разреженного массива `active_indices`.

### Согласованное архитектурное решение / План реализации:
1. **[РЕАЛИЗОВАНО] Точная обрезка по `stop_time` через пуассоновский поток распадов (реализовано в п. 15):**
   * В [`inject_poisson_sources_kernel`](../core/source/source_kernels.py) и [`SimulationManager._replenish_bank`](../core/transport/simulation_managers.py) кандидаты распада генерируются последовательно по времени и останавливаются на первом кандидате с $t \geq$ `stop_time`, сохраняя его время как `pending_arrival_time` в состоянии досчёта; при этом `global_timer` фиксируется строго на `stop_time`. Благодаря проверке наличия свободного слота до обращения к единому генератору `self.rng` (`self.rng_ctx`) последовательность `InitialState` на прямом цикле инжекции не зависит от `batch_capacity`, а досчёт `Stateful Resume` с фиксированным `batch_capacity` побитово идентичен непрерывному расчёту; метод Ньютона `_calculate_time_step`, `_distribute_quotas` и `MIN_TIME_STEP` удалены.
2. **[ВЫПОЛНЕНО] Явная параметризация `batch_capacity` и компактификация хвоста:**
   * В `SimulationManager.__init__` добавлен параметр `batch_capacity: Optional[int] = None` (емкость пула `ParticleBank`, по умолчанию `particles_number`), позволяющий разделять размер рабочего пула и квоту историй при `stop_time=None`; дальнейшее развитие — периодическое уплотнение активных слотов на фазе `Tail Depletion Phase`.

---

## 25. Нагрузка на ядро ОС (Page Faults, переключения контекста) и NUMA-локальность при многопроцессном моделировании (`Orchestrator` / `SimulationManager` / `Source` / `WoodcockVoxelVolume`)

### Наблюдение:
* При боевом запуске 30 воркеров на 32-ядерном мульти-NUMA сервере (`AMD EPYC 7551P`, 4 кристалла / узла NUMA, 8 комплексов CCX по `8 МБ` L3-кэша) общесистемные счетчики Windows зафиксировали: `394,465 Page Faults/sec` (`~1.58 ГБ/с` страниц), `25%–48%` времени ядра (`Kernel Time`), `30,093 Context Switches/sec` (`~1,000/с` на процесс) и `> 4,400` потоков в системе.
* Атрибуция счетчиков к конкретным участкам кода выполнена по косвенным признакам (системные счетчики, а не стеки вызовов) и требует подтверждения измерением (см. п. 1 плана).

### Верифицированный по коду диагноз:
1. **Крупные временные массивы на шаге пополнения банка (подтверждено частично):**
   * В [`Source.generate_position`](../core/source/sources.py#L252-L260) вызов `self.rng.choice(voxel_origins, count, p=probability)` на каждом шаге строит массив `cdf` длины `K` (число активных вокселей; до `~12 МБ` при `K ≈ 1.5·10⁶`) и булеву маску проверки `p < 0` той же длины.
   * Это не единственный источник: на батч из `N` частиц `generate_position`, `generate_direction`, `convert_to_global_position` (`(N, 4)` + `matmul`) и `inject` (`astype`) создают около десятка временных массивов размером `N×3–4×8 байт`. Блоки свыше `~1 МБ` куча Windows (UCRT → `HeapAlloc`) выделяет через `VirtualAlloc` и возвращает через `VirtualFree`, поэтому каждое повторное касание порождает demand-zero page fault.
   * `generate_energy` к проблеме не относится: дискретный спектр содержит единицы линий, аллокации `< 1 КБ`.
2. **Безусловный поток `escaped_particles` (подтверждено и устранено в `460fbf4` / `9689ea6`):**
   * Ранее `SimulationManager._collect_escaped_particles` на каждом шаге `next_step` создавал 8 копий массивов (с двойным копированием: fancy indexing + `copy=True`) и выполнял `queue.put`, пробуждая поток `DataManager.run` и провоцируя передачу GIL, хотя ни один файловый обработчик ядра (`DirectStreamHandler`, `SensitiveVolumeHandler`, `HistoryAssemblerHandler`, `DoseMapHandler`) не потребляет `ESCAPED_PARTICLES` (единственный потребитель — [`GuiStreamDataHandler`](../gui/controllers/stream_handlers.py) при `show_escaped_tracks=True`).
3. **Карта материалов фантома в `int64` (арифметика подтверждено, механизм уточнен):**
   * В [`WoodcockVoxelVolume._compile_cfunc`](../core/geometry/voxel_volumes.py#L105-L134) массив `mat_dist_1d` хранится в `int64` (`12.06 МБ` для $128\times 128\times 92$) и захватывается замыканием `@cfunc`, т. е. вшивается константой в LLVM-модуль (раздувая также время и память компиляции).
   * Промах L3 на Zen 1 обслуживается контроллером памяти своего кристалла; межкристальный трафик по Infinity Fabric возникает только при обращении к удаленной NUMA-памяти (см. п. 4). Полное удержание фантома в L3 недостижимо при любом типе: на одном CCX работают 4+ воркера с собственными копиями фантома, таблиц сечений и SoA-банка частиц.
   * [`MaterialArray.ID`](../core/materials/materials.py#L111-L116) содержит **глобальный** идентификатор `material.ID` — порядковый номер `next(self.counter)` в `MaterialDataBase`, а не локальный индекс. Его значение может превышать `127`/`255` при любом числе материалов в фантоме, поэтому прямое приведение к `int8`/`uint8` недопустимо.
4. **Потоки BLAS и размещение процессов по NUMA (диагноз не подтвержден кодом):**
   * Лимиты `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `OMP_NUM_THREADS = 1` уже выставляются до импорта `numpy` в [`run_simulation.py`](../run_simulation.py#L1-L5) и [`gui/app.py`](../gui/app.py#L13-L16); spawn-воркеры наследуют окружение, OpenBLAS при отсутствии `OPENBLAS_NUM_THREADS` использует `OMP_NUM_THREADS`. Наблюдение `> 4,400` потоков указывает на запуск через иную точку входа (verification-скрипты, `pytest`, Jupyter), в которой лимиты не заданы.
   * `NUMBA_NUM_THREADS` не влияет на работу: в `core/` отсутствуют `parallel=True` / `prange`.
   * Утверждение об «упаковке» процессов планировщиком Windows по 2 на физическое ядро не подтверждено измерением; планировщик SMT-осведомлен, а типичная причина подобной картины — парковка ядер (Core Parking) в плане электропитания `Balanced`.

### Согласованное архитектурное решение / План реализации:
1. **Измерение до оптимизации (обязательный первый этап):**
   * Расширить `step_profiler` пофазными дельтами `psutil.Process().num_page_faults()` и числом потоков процесса; для подтверждения стеков — трасса `WPR`/`WPA` с профилями `CPU` и `VirtualAllocation`.
   * Зафиксировать точку входа и окружение боевого запуска; проверить план электропитания (`High Performance`) и режим NUMA в BIOS сервера.
   * Все последующие пункты сопровождаются A/B-замером на том же стенде.
2. **[ВЫПОЛНЕНО] Декларативная подписка на `ChunkType(Enum)`, унификация `TelemetryBuffer` и `@njit`-буферизация с контролем переполнения (`460fbf4`, `9689ea6`, `f1da1f1`):**
   * Введены перечисление [`ChunkType`](../core/physics/interaction_buffers.py#L15-L23) (`INITIAL_STATES`, `INTERACTIONS`, `DEAD_PARTICLES`, `ESCAPED_PARTICLES`), канонический причинно-следственный порядок каналов [`TELEMETRY_ORDER`](../core/physics/interaction_buffers.py#L25-L30) (`INITIAL_STATES -> INTERACTIONS -> ESCAPED_PARTICLES -> DEAD_PARTICLES`) и протокол [`TelemetryBuffer`](../core/physics/interaction_buffers.py#L36-L54) с единым методом `flush(clear=True)` и свойством `is_enabled`. В [`BaseDataHandler`](../core/data/data_handlers.py) введено свойство `consumed_chunk_types: FrozenSet[ChunkType]`, а [`DataManager`](../core/data/data_manager.py) предвычисляет таблицу маршрутизации `Dict[ChunkType, Tuple[BaseDataHandler, ...]]`.
   * Из [`ParticleBank`](../core/particles/particles.py) и [`InitialState`](../core/particles/initial_state.py) удален телеметрический признак `has_interacted`; [`EscapedParticlesBuffer`](../core/physics/interaction_buffers.py) минимизирован до `(particle_ID, position)`. В рамках [`docs/archive_drafts/physics_core_refinement_plan.md`](archive_drafts/physics_core_refinement_plan.md) прежняя эвристика сравнения направления/энергии `_is_uncollided` заменена явным булевым флагом `KinematicState.is_uncollided`, а питоновская фаза инвалидации и записи выбывших частиц консолидирована в единое `@njit`-ядро [`finalize_step_kernel`](../core/transport/transport_kernels.py).
   * Через фабрику [`SimulationDataBuffer.allocate_for(capacity, enabled)`](../core/physics/interaction_buffers.py#L448-L459) неподписанным каналам выделяется `capacity == 0` без затрат памяти и записи в `@njit`-ядрах (с полным сохранением потока ГСЧ в `_sample_Z_scalar`). Во всех `@njit`-ядрах записи (`_write_single_initial_state`, `_push_to_dead_particles_kernel`, `_push_to_escaped_particles_kernel`, `_push_to_interaction_buffer`) кольцевой оператор `% capacity` заменен на линейный инкремент курсора с граничной отсечкой `idx >= capacity`.
   * В [`SimulationManager`](../core/transport/simulation_managers.py) внедрены предусловие шага [`_ensure_step_capacity`](../core/transport/simulation_managers.py#L236-L242) (каскадный сброс [`_flush_through`](../core/transport/simulation_managers.py#L222-L227) в порядке `TELEMETRY_ORDER`), постусловие [`_check_no_overflow`](../core/transport/simulation_managers.py#L244-L252) (строгий `RuntimeError`), кооперативная отправка в очередь [`_put_to_queue`](../core/transport/simulation_managers.py#L195-L207) с таймаутом и проверкой `is_stopped`, а также устранены избыточные сканирования `bank.state.is_active` в `SimulationManager`, `ParticlePropagator.step` и `Source.inject`. По замерам `PROFILING_REPORT.md` доля буферного управления в `cProfile` снижена до **`1.3% – 2.4%`**, а доля фазы `P9_Invalidation_Escaped` — до **`2.0% – 2.8%`**.
3. **[ВЫПОЛНЕНО] Устранение крупных временных аллокаций на шаге (реализация пп. 15 и 23.2):**
   * Выборка вокселя методом `Vose's Alias Method` по таблицам, построенным один раз при инициализации источника: `alias: int32`, `prob: float64` (точность `float32` недопустима по принципу Zero-Compromise Physics).
   * Генерация позиций, направлений и энергий напрямую в `ParticleBank` через `@njit`-инжектор `inject_poisson_sources_kernel` с единым `RNGContext` (`self.rng`), без промежуточных `(N, 3)` / `(N, 4)` массивов.
   * Смена потока случайных чисел сопровождена статистическими тестами (критерий $\chi^2$ частот выборки вокселей и спектральных линий, критерий KS).
4. **Компактная карта материалов в `WoodcockVoxelVolume`:**
   * Хранить в `mat_dist_1d` локальный индекс материала в `material_list` типа `uint8` и передавать в `@cfunc` малую таблицу отображения `local_to_global: int64[≤256]` (размещается в L1).
   * При компиляции проверять предусловие `len(material_list) <= 256` с немедленным отказом (Fail-Fast) при нарушении.
   * Ожидаемый эффект умеренный (снижение промахов кэша и объема вшитой константы `12.06 МБ → 1.50 МБ`); подтверждается A/B-замером.
5. **Лимит потоков BLAS и опциональная привязка воркеров к ядрам:**
   * Дополнительно к установке в точках входа (необходимой для собственного процесса и режима `pool_size == 1`, т. к. к моменту вызова оркестратора `numpy` уже импортирован) выставлять `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS` в [`Orchestrator.run`](../core/config/orchestrator.py#L72-L143) до создания `Pool` (наследуется spawn-воркерами независимо от точки входа) либо применять `threadpoolctl.threadpool_limits(1)` в воркере. Установка переменных окружения в инициализаторе пула неэффективна: на Windows модули с `numpy` импортируются при распаковке задачи до вызова инициализатора.
   * Привязку воркеров к физическим ядрам равномерно по узлам NUMA реализовать как опцию конфигурации (`cpu_binding: Literal["none", "physical_cores"] = "none"`), выполняемую в начале воркера до построения сцены (NUMA-локальность по first-touch). Соседние SMT-потоки определять по топологии ОС (`GetLogicalProcessorInformationEx` / `os.sched_getaffinity`), а не по формуле `[2*k, 2*k+1]`. По умолчанию выключено, чтобы не лишать GUI процессорного времени на рабочих станциях.


---

## 26. Перегенерация таблиц NIST XCOM с краями поглощения и согласование энергетического диапазона [РЕАЛИЗОВАНО]

### Статус:
* **Завершено (Фаза 1 плана [`docs/archive_drafts/cross_sections_and_source_sampling_plan.md`](archive_drafts/cross_sections_and_source_sampling_plan.md)):**
  1. **Воспроизводимый генератор и новая схема HDF5 (`tables/scripts/generate_nist_xcom_mac.py`, `tables/NIST XCOM Elements MAC.h5`):** реализован прямой парсер официального веб-сервиса NIST XCOM v3.1 (`https://physics.nist.gov/cgi-bin/Xcom/xcom3_1`, флаг `--fetch-nist`), таблица перегенерирована на родной стандартной сетке NIST XCOM v3.1 (`1 кэВ – 20 МэВ`, `46` базовых регулярных узлов + пары узлов краев поглощения $(E_{\text{edge}}, \mu^-), (E_{\text{edge}}, \mu^+)$, всего `46–76` узлов на элемент), добавлены подгруппы `/<Element>/Edges/energy` и `/<Element>/Edges/label` (`K`, `L1..L3`, `M1..M5`, `N1..N3`) и атрибуты файла (актуализировано до `schema_version = "2.2"` с добавлением релаксации `EADL` и парциальных долей подоболочек `EPDL2017`).
  2. **Валидация схемы и смешивание материалов ([`core/materials/attenuation_database.py`](../core/materials/attenuation_database.py)):** в `AttenuationDataBase._load_elements_MAC` реализована Fail-Fast проверка монотонности, наличия `Edges` и строгого скачка фотоэффекта вверх на краях поглощения; в `_add_material` удален мертвый сдвиг `-1 эВ`, регулярные узлы дедуплицируются при сохранении краев элементов, а интерполяция каждого элемента выполняется кусочно в координатах $(\ln E, \ln(\mu/\rho))$ с учетом односторонних пределов на краях.
  3. **Кусочная log-log интерполяция и контроль диапазона ([`core/materials/attenuation_functions.py`](../core/materials/attenuation_functions.py), [`core/physics/physics_compiler.py`](../core/physics/physics_compiler.py), [`core/physics/physics_kernels.py`](../core/physics/physics_kernels.py), [`core/physics/processes.py`](../core/physics/processes.py), [`gui/viewport_3d/material_palette.py`](../gui/viewport_3d/material_palette.py)):** `AttenuationFunction` и `_get_macroscopic_cross_sections` переведены на кусочную log-log интерполяцию с право-непрерывным выбором ветви на краях (`searchsorted(..., side='right')`), `_build_material_bank` копирует узлы `attenuation_function[material]` напрямую по индексам без повторной интерполяции, а `PhysicsCompiler.compile_scene` проверяет вхождение всех спектральных линий источников в рабочий диапазон `[E_min, E_max]`.

---

## 27. Выбор элемента-мишени взаимодействия по парциальным сечениям процесса [РЕАЛИЗОВАНО]

### Статус:
* **Завершено (Фаза 2 плана [`docs/archive_drafts/cross_sections_and_source_sampling_plan.md`](archive_drafts/cross_sections_and_source_sampling_plan.md)):**
  1. **Предрасчет нормированных парциальных долей на сетке `MaterialBank` ([`core/physics/physics_buffer.py`](../core/physics/physics_buffer.py), [`core/physics/physics_compiler.py`](../core/physics/physics_compiler.py)):** устаревшее одномерное поле статических массовых долей в `ElementCSR` заменено трехмерной таблицей `element_partial_fractions` формы `(num_grid_rows, num_processes, max_elements)` с нормированными парциальными долями элементов $w_{p,i}(E_k) = \mu_{p,i}(E_k) / \mu_p(E_k)$ в порядке `element_Z`, вычисляемыми в `PhysicsCompiler._build_element_csr` непосредственно на финальной сетке `MaterialBank` с учетом односторонних пределов на парах узлов краев поглощения и Fail-Fast контролем инварианта суммы вкладов с относительной погрешностью `≤ 1e-12`.
  2. **Выбор $Z$ во всех процессах и индексация по `process_col_idx` ([`core/physics/physics_kernels.py`](../core/physics/physics_kernels.py), [`core/physics/processes_kernels.py`](../core/physics/processes_kernels.py), [`core/physics/processes.py`](../core/physics/processes.py), [`core/transport/propagator.py`](../core/transport/propagator.py)):** функция `_sample_Z_scalar(mat_id, process_col_idx, row, fraction, physics_buffer, rng_ctx)` выполняет линейную интерполяцию нормированных парциальных долей по найденным в `_locate_energy_interval` значениям `(row, fraction)` без вызовов `exp` (и без потребления случайных чисел для однокомпонентных материалов `count == 1`); во все три ядра (`PhotoelectricEffect`, `ComptonScattering`, `CoherentScattering`) передается порядковый индекс столбца процесса `process_col_idx`, а в `_photoelectric_device_func` выбор $Z$ выполняется до обнуления энергии фотона.

---

## 28. Атомная релаксация после фотоэффекта: выбор оболочки и специализированный вторичный источник характеристической флуоресценции [РЕАЛИЗОВАНО — см. Раздел 31]

### Статус:
* **Завершено:** Полностью реализовано и верифицировано в рамках Фаз 2–4 плана [`docs/archive_drafts/composable_sources_and_secondary_radiation_plan.md`](archive_drafts/composable_sources_and_secondary_radiation_plan.md) (см. подробное описание в Разделе 31).

---

## 29. Атомарность сброса группы в `DatasetWriteBuffer` при частичной записи

> **Статус: отложено.**

### Проблема:
* [`DatasetWriteBuffer`](../core/data/dataset_write_buffer.py) сбрасывает группу датасетов (`initial_states`, `interactions/<объём>`) поле за полем внутри одного вызова `write_func`, который выполняется через `DataManager._write_with_retry`.
* Если `write_func` падает на середине группы (например, `OSError` на записи второго поля), ретрай `_write_with_retry` повторно вызывает запись, а в файле часть полей группы уже стала длиннее (после `resize` и частичной записи).
* Результат: проверка согласованности длин полей группы бросает `RuntimeError` «длины различаются» (Fail-Fast). Тихой порчи данных нет, но прогон завершается ошибкой вместо успешного ретрая.

### Согласованное архитектурное решение:
1. Фиксировать длину $L$ датасетов группы до начала сброса; при исключении откатывать `resize` всех уже изменённых полей до $L$ (`try/finally` без широкого `except`), чтобы повторный вызов `write_func` стартовал из согласованного состояния.
2. Покрыть откат тестом: инъекция `OSError` на записи второго поля группы, затем успешный ретрай и проверка равенства длин всех полей.

### План реализации:
* Доработка `DatasetWriteBuffer.write_full_chunks` / `write_all` (откат `resize` по `try/finally`) и тест в `tests/data/test_dataset_write_buffer.py`; выполняется отдельной задачей после этапов 1–4 плана [`docs/archive_drafts/data_manager_write_buffer_plan.md`](archive_drafts/data_manager_write_buffer_plan.md).

---

## 30. Верификационное исследование точности линейной и логарифмической интерполяции сечений и парциальных долей элементов

> **Статус: отложено.**

### Постановка задачи:
* При переходе на компактную родную сетку NIST XCOM (`46` базовых регулярных узлов в диапазоне `[1 кэВ, 20 МэВ]` + пары узлов краев поглощения) для полных макроскопических сечений $\mu_p(E)$ используется кусочная логарифмическая (log-log) интерполяция, а при выборе элемента-мишени в `_sample_Z_scalar` (`ElementCSR.element_partial_fractions`) между узлами сетки применяется линейная комбинация нормированных узловых долей $w_{p,i}(t) = (1 - t)\,w_{p,i}(E_0) + t\,w_{p,i}(E_1)$.
* Требуется провести количественное верификационное исследование и визуализацию различий между линейной и логарифмической схемами интерполяции:
  1. Для полных и парциальных массовых/линейных коэффициентов ослабления ($\mu_{\text{pe}}, \mu_{\text{comp}}, \mu_{\text{coh}}, \mu_{\text{tot}}$) на компактной сетке NIST XCOM относительно эталонных плотных выборок NIST XCOM и теоретических параметризаций;
  2. Для вероятностей выбора элемента-мишени $w_{p,i}(E)$ в сложных сцинтилляторах, полупроводниках и тканях (`NaI`, `CZT`, костная и мягкая ткань ИКРП): линейная интерполяция узловых долей $w_{p,i}^{\text{lin}}(t)$ против точного отношения кусочно-степенных (log-log) парциальных сечений $w_{p,i}^{\text{log-log}}(E) = \mu_{p,i}^{\text{log-log}}(E) / \sum_j \mu_{p,j}^{\text{log-log}}(E)$.

### План реализации:
1. Подготовить скрипт в `verification/` для расчета абсолютной и относительной погрешностей во всем диапазоне `[1 кэВ, 20 МэВ]` (с отдельным анализом межканальных участков между краями поглощения и окрестностей K/L/M-краев).
2. Построить сравнительные графики сечений, парциальных долей $w_{p,i}(E)$ и кривых относительной/абсолютной ошибки для репрезентативных материалов (`Pb`, `W`, `I`, `NaI`, `CZT`, `Water`, `Cortical Bone`).
3. Зафиксировать в отчете верификации максимальную, медианную и среднюю погрешности по энергетическим поддиапазонам.

---

## 31. Композиционная архитектура источников частиц, распределение переданной энергии и модель вторичного излучения (`SecondarySource`) [РЕАЛИЗОВАНО]

### Статус:
* **Завершено (Фазы 1–4 плана [`docs/archive_drafts/composable_sources_and_secondary_radiation_plan.md`](archive_drafts/composable_sources_and_secondary_radiation_plan.md)):**
  1. **Композиционная модель `Source(CompositeNode)` и уплощенный `SourceBuffer` ([`core/source/sources.py`](../core/source/sources.py), [`core/source/source_buffer.py`](../core/source/source_buffer.py), [`core/source/source_compiler.py`](../core/source/source_compiler.py), [`core/source/source_kernels.py`](../core/source/source_kernels.py)):**
     * Устранено наследование `PointSource(Source)` и `ConePointSource(PointSource)`; внедрены ортогональные компоненты `SpatialDistribution` (`PointDistribution` с `0 байт` воксельных таблиц и опциональным `cell_jitter`, `VoxelDistribution`), `RadiationChannel(species, spectrum, angular, branching_ratio)`, `EnergySpectrum` (`DiscreteSpectrum`, `ContinuousSpectrum` с $\mathcal{O}(1)$ выборкой трапеций по таблицам Воза) и `AngularDistribution` (`IsotropicAngular`, `ConeAngular`).
     * В `InitialState`, `InitialStateBuffer` и выходную HDF5-схему `initial_states` добавлено каноническое поле генеалогии `parent_ID: NDArray[ID]` (`-1` для первичных частиц).
     * Обновлены конфигурационные Pydantic-схемы (`PointSpatialConfig`, `VoxelSpatialConfig`, `DiscreteSpectrumConfig`, `ContinuousSpectrumConfig`, `IsotropicAngularConfig`, `ConeAngularConfig`, `RadiationChannelConfig`), `SceneBuilder`, `SceneExporter`, `SourceViewModel` и `SourceInspectorSection` со строгим соблюдением инварианта `Roundtrip`.
  2. **Гибридные таблицы атомной релаксации и `AtomicRelaxationBank` ([`tables/scripts/generate_nist_xcom_mac.py`](../tables/scripts/generate_nist_xcom_mac.py), [`core/materials/attenuation_database.py`](../core/materials/attenuation_database.py), [`core/physics/physics_buffer.py`](../core/physics/physics_buffer.py), [`core/physics/physics_compiler.py`](../core/physics/physics_compiler.py)):**
     * В `tables/NIST XCOM Elements MAC.h5` (`schema_version = "2.2"`) для всех 92 элементов записана подгруппа `/<Symbol>/Relaxation` (пороги $E_{\text{bind}}(Z, s)$ из краёв `NIST XCOM`, табулированные парциальные доли подоболочек `subshell_fraction` из `ENDF/B-VIII.0 EPDL / EPICS2017`, выходы флуоресценции $\omega_s$, постоянные распада вакансий $\lambda_{\text{sec}}(Z, s)$ и CSR-таблицы радиационных и Оже/Костер–Крониг-переходов из `ENDF/B-VIII.0 EADL`).
     * В `PhysicsCompiler._build_atomic_relaxation_bank` данные активных элементов сцены компилируются в `AtomicRelaxationBank(NamedTuple)` с предразрешенными глобальными индексами дочерних вакансий и таблицами Воза для каждого уровня.
  3. **Ядро распределения переданной энергии, `SecondaryActivationBuffer` и иерархия `ParticleSource` ([`core/physics/interaction_buffers.py`](../core/physics/interaction_buffers.py), [`core/physics/processes_kernels.py`](../core/physics/processes_kernels.py), [`core/source/primary_source.py`](../core/source/primary_source.py), [`core/source/secondary_source.py`](../core/source/secondary_source.py), [`core/transport/simulation_managers.py`](../core/transport/simulation_managers.py)):**
     * Реализованы специализированные `@njit(inline='always')`-ядра `partition_photoelectric_energy_kernel` (выбор подоболочки по долям `EPDL2017` и полный стек-ориентированный DFS-каскад $K \to L \to M \to N$ с причинным временем испускания `emission_time`, порогом `photon_production_cut` и нулевым расходом ГСЧ при выключенной релаксации) и `partition_compton_energy_kernel`.
     * Введен единый абстрактный базовый класс `ParticleSource` (`replenish_bank`, `has_pending`, `export_state`, `restore_state`) для `PrimarySource` (`inject_poisson_sources_kernel`) и универсального `SecondarySource` (`inject_secondary_sources_kernel`, LIFO-выгрузка за $\mathcal{O}(1)$ с поддержкой направленной и изотропной эмиссии без зависимости от `AtomicRelaxationBank`), обеспечивающий двухфазное пополнение `ParticleBank` с соблюдением квоты первичных историй `emitted_primaries == particles_number` и бесшовным `Stateful Resume` на инварианте полного дренирования батча.
   4. **Комплексный пакет верификации физического ядра (`verification/physics/exp01..exp07`):**
      * Реализован 7-уровневый пакет верификации всех подсистем физического ядра (`EXP-01`..`EXP-07`) без подгоночных параметров со сверкой против аналитических решений и первичных стандартов `NIST XCOM`, `ENDF/B-VIII.0 EADL`, `Hubbell et al. (1975)`, `ANSI/ANS-6.4.3-1991` и полупространственного интеграла Чандрасекара.

---

## 32. Доплеровское уширение комптоновского рассеяния, транспорт заряженных частиц ($e^\pm$) и процесс рождения электрон-позитронных пар

> **Статус: в бэклоге (перспективное расширение физической модели).**
> *(Примечание: многоступенчатый DFS-каскад атомной релаксации $K \to L \to M \to N$, табличный выбор подоболочек `EPDL2017`, `Fail-Fast`-запрет нефотонного транспорта и предупреждение о пороге $1.022\text{ МэВ}$ реализованы в рамках [`docs/archive_drafts/physics_core_refinement_plan.md`](archive_drafts/physics_core_refinement_plan.md), Фазы 1–2; неиспользуемая заглушка `PairProduction` удалена в Фазе 5).*

### Суть проблемы и текущие ограничения:
1. **Двухчастичная кинематика энергии отдачи в комптоновском рассеянии (без доплеровского уширения):**
   * В [`_generate_compton_theta_scalar`](../core/physics/g4compton.py) угловое распределение рассеянных фотонов учитывает связность электронов атома через некогерентную функцию рассеяния $S(x, Z)$ (`Hubbell et al., 1975`), однако переданная энергия в [`_calculate_compton_energy_deposit_scalar`](../core/physics/g4compton.py) вычисляется по формуле кинематики Комптона для покоящегося электрона.
   * Вследствие этого комптоновский край $E_{\text{edge}} = E_0 \cdot 2\varepsilon / (1 + 2\varepsilon)$ имеет вид строгой ступеньки без теплового/орбитального размытия (Compton Doppler broadening), обусловленного распределением проекции импульса связанных электронов $J(p_z)$.
2. **Отсутствие конденсированного транспорта заряженных частиц ($e^\pm$) и рождения электрон-позитронных пар:**
   * Кинетическая энергия всех вторичных электронов (фотоэлектронов, комптоновских электронов отдачи, Оже-электронов) депонируется строго локально (приближение Кермы с учётом радиационного вылета флуоресценции), а инжекция нефотонных частиц закрыта `Fail-Fast`-проверками.
   * Сечения рождения пар в поле ядра и электронов присутствуют в `tables/NIST XCOM Elements MAC.h5`, но исключены из расчётных таблиц до реализации транспорта $e^\pm$ и двухфотонной аннигиляции позитрона ($2 \times 0.511\text{ МэВ}$).

### Пошаговый план будущей реализации:
1. **Доплеровское уширение комптоновского рассеяния (Impulse Approximation / Ribberfors — PENELOPE):**
   * Добавить в таблицы атомных свойств аналитические или табличные хартри-фоковские профили Комптона $J_s(p_z)$ по подоболочкам (модель Бруса–Пеннела / PENELOPE).
   * При розыгрыше комптоновского рассеяния выбирать активную подоболочку, сэмплировать проекцию импульса электрона $p_z$ из $J_s(p_z)$ методом отбора и вычислять доплеровски уширенную энергию рассеянного фотона $E'(\theta, p_z)$ с проверкой энергетического порога ионизации $E_0 - E' \ge E_{\text{bind}}(Z, s)$ и запуском каскада релаксации образовавшейся вакансии.
2. **Конденсированный транспорт электронов/позитронов (Class II Condensed History) и рождение электрон-позитронных пар:**
   * Добавить таблицы тормозных способностей (ESTAR: столкновительная + радиационная $S(E)$), многократного кулоновского рассеяния (Гушмидт–Саундерсон / Мольер) и генерации надпорогового тормозного излучения с разделением трекинга по `state.species` и точной интеграцией времени пролёта вдоль шага с переменной скоростью $v(E)$.
   * Включить сечения рождения пар выше $1.022\text{ МэВ}$ (и триплетного рождения выше $2.044\text{ МэВ}$) с генерацией $e^+e^-$ и последующей аннигиляцией позитрона (включая учёт времени жизни орто-/парапозитрония и коллинеарный разлёт квантов $2 \times 0.511\text{ кэВ}$ через поле `direction` в `SecondaryActivationBuffer`).

---

## 33. Модульные top-level `@cfunc` с передачей контекста по указателю и `uint8`-картой вокселей

> **Статус: отложено (связано с Разделами 22 и 25.4).**

### Суть проблемы и текущие ограничения:
* В [`ParametricParallelCollimator._compile_cfunc`](../core/geometry/parametric_collimators.py) и [`WoodcockVoxelVolume._compile_cfunc`](../core/geometry/voxel_volumes.py) функции обратного вызова `@cfunc` создаются как локальные замыкания на каждый экземпляр объёма.
* Поскольку вызов `call_cfunc_ptr` в [`_transport_kernel_impl`](../core/transport/transport_kernels.py) является косвенным (`indirect call`), LLVM не инлайнит тело `@cfunc` в цикл транспорта, а захваченный замыканием крупный воксельный массив `mat_dist_1d` (`int64`, десятки–сотни МБ для КТ-фантомов) сериализуется в `GlobalVariable` скомпилированного LLVM-модуля:
  1. Это не ускоряет произвольное чтение вокселя из памяти по случайному индексу по сравнению с указателем на массив;
  2. Скомпилированные модули LLVM не выгружаются сборщиком мусора Python, что при многократной перезагрузке/пересборке КТ-сцен в длительной сессии GUI приводит к необратимому росту потребления RAM и накоплению сотен одноразовых `.nbc`/`.nbi` файлов в `core/geometry/__pycache__/`;
  3. Хранение глобальных `ID` материалов в `int64` занимает в `8x` больше места в кэше L3, чем локальный индекс `uint8`.

### Принятое архитектурное решение:
* Перейти от per-instance замыканий к единым модульным функциям верхнего уровня `@cfunc("int64(float64, float64, float64, intp)")`, скомпилированным один раз за время жизни проекта и принимающим четвёртым аргументом адрес компактного дескриптора параметров объёма.

### Пошаговый план будущей реализации:
1. Определить плоские C-совместимые структуры (`np.dtype(..., align=True)`) параметров для `ParametricParallelCollimator` (шаги решётки, радиусы, `hole_mat_id`, `septa_mat_id`) и `WoodcockVoxelVolume` (размеры сетки, шаги вокселей, адрес массива локальных индексов `uint8`/`uint16` и таблица отображения `local_to_global_mat_id`).
2. Сохранять владельцев буферов параметров в скомпилированном состоянии сцены (`PhysicsBuffer`) и передавать их `ctypes.data` (`intp`) в расширенную сигнатуру `call_cfunc_ptr(cfunc_addr, loc_x, loc_y, loc_z, ctx_addr)`.
3. Провести A/B-замер времени холодного старта, потребления RAM при пересборке КТ-фантомов и скорости стационарного трекинга на стенде `PROFILING_REPORT.md`.

---

## 34. Кооперативная мягкая остановка расчёта в CLI с дренированием батча (`Graceful CLI Stop & Resume`)

> **Статус: отложено.**

### Суть проблемы и текущие ограничения:
* Бесшовный досчёт по времени (`Stateful Resume`) в [`SimulationManager`](../core/transport/simulation_managers.py) и [`simulation_worker_task`](../core/config/simulation_worker.py) опирается на инвариант полного опустошения `ParticleBank` и `SecondaryActivationBuffer` в конце расчётного интервала (`cursor == 0`).
* При запуске длительного расчёта из командной строки (`run_simulation.py`) принудительное прерывание (`SIGINT` / `Ctrl+C`) останавливает воркеры посреди активного батча: летящие в `ParticleBank` истории обрываются и теряются, из-за чего прерванный файл HDF5 нельзя корректно дозапустить в режиме `Stateful Resume`.

### Принятое архитектурное решение:
* Реализовать двухступенчатую обработку сигнала остановки в CLI без сериализации `ParticleBank` и `SecondaryActivationBuffer` в HDF5: по первому сигналу `SIGINT` переводить воркеры в режим **кооперативного дренирования (`Drain Mode`)** — мгновенно блокировать генерацию новых первичных распадов в `PrimarySource`, за `~20–50 мс` штатно доводить до завершения уже находящиеся в `ParticleBank` и `SecondarySource` истории и сохранять валидный чекпоинт `status = "completed"` (или `"paused"`) на `actual_stop_time = primary_source.t_last` (повторный `Ctrl+C` выполняет немедленный аварийный выход).

### Пошаговый план будущей реализации:
1. Добавить в `SimulationManager` метод `request_graceful_drain()` (флаг `_drain_requested`), при установке которого `PrimarySource.replenish_bank` прекращает эмиссию новых первичных частиц и фиксирует `t_last` на последнем принятом распаде, позволяя циклу `while has_active_particles or secondary_source.has_pending` штатно завершиться.
2. Пробросить межпроцессное событие `drain_event` из [`Orchestrator`](../core/config/orchestrator.py) / [`run_simulation.py`](../run_simulation.py) по первому перехвату `SIGINT` во все активные воркеры пула.
3. Верифицировать тестом побитовую/статистическую эквивалентность расчёта с мягкой остановкой и последующим досчётом `[0, t_drain] + [t_drain, T_stop]` непрерывному расчёту `[0, T_stop]`.

---

## 35. Векторизация и `@njit`-ускорение причинной сборки семейных историй в `HistoryAssemblerHandler` [РЕАЛИЗОВАНО]

### Статус:
* **Завершено:**
  1. **Безаллокационный `@njit(nogil=True, cache=True)`-реестр генеалогии ([`core/data/genealogy_kernels.py`](../core/data/genealogy_kernels.py), [`core/data/genealogy_tracker.py`](../core/data/genealogy_tracker.py)):**
     * Реализован переиспользуемый класс [`GenealogyTracker`](../core/data/genealogy_tracker.py) поверх плоского пакета массивов [`GenealogyBuffers`](../core/data/genealogy_kernels.py) с открытой хеш-таблицей степени двойки (`SplitMix64`) и удалением методом обратного сдвига кластера (алгоритм Кнута R без образования `tombstones`), благодаря чему потребление памяти зависит строго от числа одновременно живых/отложенных частиц, а не от разброса `particle_ID` или наличия долгоживущих ветвей.
     * Внедрены направленный лес непересекающихся множеств (`_union_to_parent`, сжатие путей половинным шагом), интрузивные циклические односвязные списки участников семьи (`next_member` со склейкой за $\mathcal{O}(1)$ и полным возвратом слотов в `free_slots`), идемпотентный конечный автомат состояния слота (`STATE_UNSEEN -> STATE_ALIVE -> STATE_DEAD`), явный учёт отложенных корней `deferred_roots` (корректно освобождаемых даже при отсечке вторичных потомков по `emission_time >= stop_time`), а также агрегация на корне семьи 64-битной маски сработавших детекторов `hit_mask` и суммарного энерговыделения `scored_energy` (задел под ПЭТ-совпадения и энергетические пороги триггера).
  2. **Перевод [`HistoryAssemblerHandler`](../core/data/data_handlers.py) и оптимизация горячего контура телеметрии ([`core/transport/simulation_managers.py`](../core/transport/simulation_managers.py)):**
     * Полностью удалены класс `_FamilyTree`, словари `_pid_to_tree` / `_deferred_trees` и конвертации `.tolist()`; хранение входных пакетов переведено на очереди `collections.deque[_RetainedChunk]` с однопроходной `@njit`-классификацией строк (`EMIT / RETAIN / DROP`) и автоматическим сжатием неполных старых чанков до `RETAIN`-среза.
     * В [`DirectStreamHandler._format_raw_interactions`](../core/data/data_handlers.py) устранены холостые аллокации 9 нулевых массивов при `fill_missing=True`, а в [`SimulationManager._collect_pending_parent_ids`](../core/transport/simulation_managers.py) выборка ожидающих `parent_ID` переведена на однопроходное ядро `collect_pending_parent_ids_kernel` без сортировки `np.unique`.
  3. **Верификация и контрольный бенчмарк ([`tests/data/test_genealogy_tracker.py`](../tests/data/test_genealogy_tracker.py), [`verification/profiling/data_handlers_benchmark.py`](../verification/profiling/data_handlers_benchmark.py)):**
     * На контрольном стенде `25,000` историй доля собственного CPU-времени `HistoryAssemblerHandler` снижена до **`0.0–4.3 мс`** на `W1_PointSource` (ускорение **`~19x–39x`**) и до **`4.8–8.9 мс`** (`2.8%–4.8%` от времени транспорта против прежних `85%–88%`, относительное ускорение **`~18x–25x`**) на воксельном фантоме `W2_NEMA_Tb161` с полным каскадом атомной релаксации.

---

## 36. Причинная агрегация вторичных флуоресцентных и каскадных вспышек в онлайн-спектре и проекциях `GuiStreamDataHandler`

> **Статус: в бэклоге.**

### Суть проблемы и текущие ограничения:
* В [`GuiStreamDataHandler._accumulate_hits_for_detector`](../gui/controllers/stream_handlers.py) накопление сцинтилляционной вспышки (центроида Ангера и суммарной энергии для онлайн-спектра GUI) выполняется в словаре `_pending_histories` по ключу `(particle_id, det_idx)` без учёта генеалогии `parent_ID` и ожидающих вторичных частиц `pending_parent_ids`.
* При включённой атомной релаксации (`enable_atomic_relaxation=True`) вторичный характеристический рентгеновский фотон кристалла (например, $K_\alpha$-квант иода $\approx 28.6\text{ кэВ}$ в $\text{NaI(Tl)}$, испущенный после фотоэффекта первичного фотона $140.5\text{ кэВ}$ и поглощённый на субмиллиметровом расстоянии в том же кристалле спустя $\sim 10^{-15}\text{ с}$) получает собственный `particle_ID`:
  1. Онлайн-обработчик разбивает единую физическую сцинтилляционную вспышку на два отдельных ложных отсчёта ($\approx 112\text{ кэВ}$ и $\approx 28.6\text{ кэВ}$) вместо формирования единого отсчёта фотопика $140.5\text{ кэВ}$ с объединённым энергетически взвешенным центроидом;
  2. Поштучный обход словаря `_pending_histories` и `set(dead_arr.tolist())` в `_handle_dead_particles` создаёт лишнюю нагрузку на Python/GIL при потоковой визуализации.

### Принятое архитектурное решение:
* Перевести агрегацию сцинтилляционных импульсов в [`GuiStreamDataHandler`](../gui/controllers/stream_handlers.py) с индивидуального `particle_ID` на корень причинной семьи `root_pid` (с опциональным разделением по разрешающему окну времени детектора $\Delta t \le \tau_{\text{resolve}}$ для задержанных изомерных распадов), переиспользовав реализованный в Разделе 35 Data-Oriented реестр [`GenealogyTracker`](../core/data/genealogy_tracker.py).

### Пошаговый план будущей реализации:
1. Подписать `GuiStreamDataHandler` на регистрацию связей `(particle_ID, parent_ID)` из `ChunkType.INITIAL_STATES` через экземпляр `GenealogyTracker` (даже если визуализация 3D-треков отключена или усечена лимитом `max_tracks_per_batch`) и передавать `pending_parent_ids` при обработке `ChunkType.DEAD_PARTICLES`.
2. Агрегировать энерговыделение $E_{\text{sum}}$ и взвешенные координаты $(w_x, w_y)$ в кристалле по ключу `(family_root_id, det_idx)`, коммитя итоговый импульс в `_projection_array` и кольцевой буфер спектра только после полного завершения всех участников семьи (`ready_roots`).
3. Покрыть тестом в [`tests/data/test_data_handlers.py`](../tests/data/test_data_handlers.py) сценарий фотоэффекта с перепоглощением флуоресцентного кванта иода в том же кристалле (проверка формирования ровно одного отсчёта суммарной энергии $E_0$ в проекции и спектре) и сценарий вылета флуоресцентного кванта из кристалла (формирование отсчёта пика вылета $E_0 - E_{K\alpha}$).

---

## 37. Программа внешней кросс-кодовой верификации фотонного ядра (`AAPM TG-195`, ядра Berger/MIRD) и синхронизация генеалогии на шве с `NMSpectToolkit`

> **Статус: в бэклоге.**

### Суть проблемы и текущие ограничения:
* Существующий пакет [`verification/`](../verification/README.md) (`EXP-01..08` в `physics/` и `EXP-01..06` в `collimators/`) проверяет микрофизику против первичных табличных стандартов (`NIST XCOM`, `EPDL2017`, `EADL`, `Hubbell`, `Krause`, `ANSI/ANS-6.4.3-1991`) и паспорта головки GE Discovery (`NEMA NU-1` в воздухе), однако пока не включает ни одной прямой перекрёстной сверки (**Code-to-Code Intercomparison**) с внешними эталонными МК-кодами (`Geant4/GATE`, `PENELOPE`, `SIMIND`, `EGSnrc`) и количественной карты границ применимости текущих модельных допущений (отсутствие доплеровского уширения Комптона и приближение локального поглощения электронов CPE).
* На межпакетном шве `NMSimToolkit -> HDF5 -> NMSpectToolkit` сцинтилляционная агрегация и подсчёт кратности рассеяния в `NMSpectToolkit` опираются на индивидуальный `particle_ID` без разрешения дерева `/initial_states/parent_ID -> root_id`, что при включённой атомной релаксации (`enable_atomic_relaxation=True`) дробит перепоглощённые в кристалле каскадные рентгеновские кванты на отдельные ложные импульсы.

### Принятое архитектурное направление:
* Расширить пакет `verification/` эталонными международными кросс-кодовыми бенчмарками на текущем фотонном ядре без изменения его физической модели, численно задокументировать пороги применимости приближений CPE и бездоплеровского Комптона, а также зафиксировать сквозной интеграционный тест причинного контракта HDF5 со смежным пакетом `NMSpectToolkit`.

### Пошаговый план будущей реализации:
1. **Синхронизация причинного шва `NMSimToolkit <-> NMSpectToolkit`:**
   * Обеспечить группировку микроскопических актов и наследование `scattering_order` в конвейере постобработки по корню семьи `root_id` (с разделением задержанных изомерных переходов по разрешающему окну времени детектора) и проверить `0` расхождений площадей фотопика и пика вылета иода относительно `verification/physics/exp08_secondary_cascades_and_genealogy_assembly.py`.
2. **Международный бенчмарк `AAPM Task Group 195` (Cases 1–5):**
   * Реализовать в `verification/` сценарии отчёта AAPM TG-195 (*Med. Phys.* 42, 2015) для транспорта фотонов `10–150 кэВ` (фильтрация, полупространственный и воксельный фантомы, угловое рассеяние, КТ-фантом) со сверкой против опубликованных эталонных таблиц `Geant4`, `PENELOPE`, `EGSnrc` и `MCNP`.
3. **Сферические точечные дозовые ядра (Berger / MIRD) и количественный аудит приближений:**
   * Расширить `EXP-07` на сетку энергий ядерной медицины (`20, 30, 70, 140.5, 245, 364.5, 511 кэВ`) до глубин `10–15 MFP` в воде и на границах `Water -> Lung -> Cortical Bone`;
   * Численно определить границы размеров вокселя/кристалла и энергий, при которых погрешность отсутствия доплеровского уширения Комптона и утечки вторичных электронов остаётся ниже `1%`.
4. **Сквозная системная сверка ОФЭКТ (`NMSimToolkit + NMSpectToolkit` vs `SIMIND` / `GATE` / `PyTomography`):**
   * Провести перекрёстную валидацию аппаратурных спектров, оценки рассеяния `DEW/TEW`, полного набора метрик **NEMA NU 1** (включая разрешение с рассеянием и кривую скорости счёта при добавлении мёртвого времени и межисторийного pile-up в `NMSpectToolkit`) и коэффициентов восстановления контраста (`CRC`) в фантоме **NEMA IEC** для $^{99\text{m}}\text{Tc}$, $^{161}\text{Tb}$, $^{177}\text{Lu}$ и $^{131}\text{I}$.

---

## 38. Справочная ядерно-физическая база радиоактивных распадов (`ICRP Publication 107 / ENSDF`) и каскадных совпадений

> **Статус: в бэклоге.**

### Суть проблемы и текущие ограничения:
* В текущей композиционной модели [`Source`](../core/source/sources.py) энергетические линии дискретных и непрерывных спектров задаются вручную в конфигурации YAML, а [`SourceMetadataConfig`](../core/config/models.py) хранит только строковое имя радионуклида для паспорта исследования.
* Ручное задание спектра подвержено ошибкам при работе со сложными схемами распада тераностических и позитронных изотопов ($^{161}\text{Tb}$, $^{177}\text{Lu}$, $^{123}\text{I}$, $^{111}\text{In}$, $^{131}\text{I}$, $^{68}\text{Ga}$, $^{82}\text{Rb}$, $^{124}\text{I}$), содержащих десятки слабых высокоэнергетических $\gamma$-линий (критичных для септального пробоя), рентгеновские серии электронного захвата и внутренней конверсии, а также коррелированные каскадные кванты (*prompt / true coincidence summing*).

### Принятое архитектурное направление:
* Сформировать в `tables/` компактную HDF5-базу ядерных схем распада клинических радионуклидов на основе стандарта **ICRP Publication 107** / **ENSDF** и реализовать фабрику/компилятор каналов эмиссии с поддержкой каскадной множественности на один акт распада.

### Пошаговый план будущей реализации:
1. Подготовить воспроизводимый скрипт генерации `tables/ICRP107_Radionuclides.h5` (периоды полураспада $T_{1/2}$, выходы и энергии $\gamma$- и $X$-линий, табличные $\beta^\pm$-спектры с кулоновской функцией Ферми и схемы совпадений каскадных переходов).
2. Поддержать декларативное создание `RadiationChannel` из эталонной записи нуклида (с сохранением детерминированного `Roundtrip`-инварианта при экспорте конфигурации).
3. Верифицировать интегральный энергетический выход на распад ($\text{МэВ} / (\text{Бк}\cdot\text{с})$) и спектры эмиссии 25–30 медицинских нуклидов против таблиц **ICRP-107** с относительным допуском `< 0.1%`.

---

## 39. Несмещённые методы понижения дисперсии (`VRT`) и домен статистической верификации весов (`verification/vrt/`)

> **Статус: в бэклоге.**

### Суть проблемы и текущие ограничения:
* Расчётное ядро использует строго аналоговый метод Монте-Карло (статистический вес всех частиц неявно равен $w \equiv 1$). При моделировании клинической ОФЭКТ с параллельными или пинхол-коллиматорами геометрическая эффективность апертуры составляет $\sim 10^{-4}$, вследствие чего $> 99.98\%$ историй поглощаются в кожухе, септах или вылетают мимо детектора.
* В специализированных кодах ядерной медицины (`SIMIND`, `SimSET`) ускорение счёта проекций на $2\text{–}4$ порядка достигается за счёт методов понижения дисперсии (Forced Detection, Angular Forcing, Splitting, Russian Roulette), однако в парадигме **Zero-Compromise Physics** любое введение весов допустимо исключительно при строгой математической несмещённости оценки.

### Принятое архитектурное направление:
* Ввести опциональную поддержку статистического веса частицы `weight: float64` в SoA-структурах транспорта и выходной схеме HDF5 (для прозрачного учёта весов в `DoseMapHandler` и пакете постобработки `NMSpectToolkit`) и сопроводить каждый алгоритм `VRT` выделенным доменом математической верификации `verification/vrt/`.

### Пошаговый план будущей реализации:
1. Добавить поле `weight` в банк частиц и буферы телеметрии (со значением `1.0` в аналоговом режиме) и реализовать базовые несмещённые механизмы `Angular Forcing` / `Forced Detection` на апертуру детектора с контролем нижней границы веса через `Russian Roulette`.
2. Реализовать в `verification/vrt/` строгий верификационный стенд против эталонного аналогового МК:
   * Повоксельная и поспектральная проверка равенства первого момента (среднего отклика во всех энергетических окнах и компонентах ФРТ) по критериям $\chi^2$ и $Z$-score с контролем Холма–Бонферрони;
   * Расчёт несмещённой выборочной дисперсии строго по независимым корням первичных семей (`root_id`), контроль отсутствия вырожденных весов ($w \gg 1$) и замер реального выигрыша добротности $\text{FOM} = 1 / (\sigma^2 \cdot T_{\text{CPU}})$.

---

## 40. Расчётный контур позитронно-эмиссионной томографии (`ПЭТ / TOF-ПЭТ`) и валидация по стандарту `NEMA NU 2-2018`

> **Статус: в бэклоге.**

### Суть проблемы и текущие ограничения:
* Поддержка ПЭТ в текущей версии ограничена структурным каркасом [`PetScanner(CompositeNode)`](../core/geometry/pet_scanners.py), манипулятором GUI и 64-битной маской сработавших детекторов `hit_mask` в [`GenealogyTracker`](../core/data/genealogy_tracker.py).
* Отсутствуют физическая генерация аннигиляционных пар $2 \times 0.511\text{ МэВ}$ с учётом пробега позитрона и угловой неколлинеарности, параметризованная геометрия блочно-кольцевых кристаллов (`LSO`/`LYSO`/`BGO`), конфигурационная схема `PetScannerConfig` и конвейер сортировки совпадений (`CoincidenceSorter`).

### Принятое архитектурное направление:
* Реализовать ПЭТ-моделирование в две согласованные фазы без блокировки на полный транспорт заряженных частиц Класса II: на первом этапе внедрить валидированный параметрический источник аннигиляции (подход `SimSET`) и блочно-кольцевую геометрию кристаллов в `NMSimToolkit` в связке с потоковым сортировщиком совпадений и TOF-обработкой на уровне Digitizer, а после реализации раздела 32.2 дополнить его прямым шаговым трекингом позитронов в гетерогенных средах (*shine-through* на границе ткань/лёгкое).

### Пошаговый план будущей реализации:
1. **Аннигиляционный источник и геометрия колец в `NMSimToolkit`:**
   * Реализовать генерацию парных аннигиляционных квантов `511 кэВ` с изотоп-специфичными профилями пробега позитрона ($^{18}\text{F}$, $^{11}\text{C}$, $^{15}\text{O}$, $^{68}\text{Ga}$, $^{82}\text{Rb}$), гауссовой/двухгауссовой неколлинеарностью ($\text{FWHM} \approx 0.5^\circ$ в воде) и единым `root_id` акта распада (включая каскадные $\gamma$-кванты нечистых $\beta^+$-излучателей);
   * Довести `PetScanner` до полного сквозного `Roundtrip`-контура (`PetScannerConfig` $\leftrightarrow$ `SceneBuilder` $\leftrightarrow$ `PetScanner` $\leftrightarrow$ `SceneExporter`) с иерархией секторов, детекторных блоков и матриц кристаллов `LSO`/`LYSO`/`BGO`.
2. **Тракт совпадений (`CoincidenceSorter`) и TOF в конвейере Digitizer:**
   * Поверх глобального временного потока вспышек реализовать отбор совпадений в окне $2\tau$, окно задержанных совпадений (*Delayed Window*), политики кратных событий (*multiples*), временное размытие `TOF` ($\text{CRT}$) и точную классификацию линий ответа на **Trues**, **Scatters**, **Randoms** и **Prompt-gamma coincidences** по `root_id` и истории рассеяний.
3. **Сквозная валидация по стандарту `NEMA NU 2-2018` (и `NEMA NU 4` для доклинических систем):**
   * Верифицировать все 6 обязательных протоколов **NEMA NU 2-2018** против эталонных моделей **GATE PET**, **SimSET** и паспорта коммерческого ПЭТ/КТ-томографа: пространственное разрешение, абсолютную чувствительность, долю рассеяния (`SF`) и кривую эквивалентной шуму скорости счёта (**NECR** в 70-см фантоме), качество изображения (`IEC Image Quality`), точность коррекции потерь/случайных совпадений и разрешение времени пролёта (`TOF Resolution`).
