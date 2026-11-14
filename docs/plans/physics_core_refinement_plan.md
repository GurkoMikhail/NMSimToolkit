# Оздоровление физического ядра, каскад атомной релаксации и оптимизация конвейера транспорта

> **Статус:** Реализован (Фазы 1–5).
> **Связанные документы:** [`docs/architecture_backlog.md`](../architecture_backlog.md), [`docs/core_architecture.md`](../core_architecture.md), [`docs/plans/composable_sources_and_secondary_radiation_plan.md`](composable_sources_and_secondary_radiation_plan.md).

---

## 1. Контекст и цели плана

По итогам комплексного ревью физического ядра [`core/`](../../core/) на предмет физической строгости (`Zero-Compromise Physics`), быстродействия, чистоты архитектуры и отсутствия раздувания кода (`Anti-Bloat`) зафиксирован согласованный объём доработок:

1. **Закрытие критических физических уязвимостей:**
   * строгий `Fail-Fast` запрет инжекции нефотонных частиц (`ELECTRON`, `POSITRON`, `ALPHA`) в фотонный транспорт до появления конденсированной физики заряженных частиц, а также предупреждение при энергии фотонов выше порога рождения пар $1.022\text{ МэВ}$;
   * замена скалярной эвристики выбора мажорантного материала ВудКока по $Z_{\text{eff}} \cdot \rho$ на точную поточечную огибающую суммарного макроскопического сечения $\mu_{\text{maj}, V}(E_k) = \max_{m \in V} \sum_p \mu_{m, p}(E_k)$;
   * переход от константных скачков Крёнига к табличным парциальным сечениям подоболочек `EPDL / EPICS2017` и полному причинному каскаду атомной релаксации $K \to L \to M \to N$ с автоматической точной отсечкой поддеревьев по `photon_production_cut`;
   * восстановление полной генеалогии деревьев историй по `parent_ID` в [`HistoryAssemblerHandler`](../../core/data/data_handlers.py) (включая предков коллиматорного рентгена и вторичные кванты пиков вылета);
   * ренормализация единичного вектора направления и замена эвристики `_is_uncollided` на явный признак в `KinematicState`.
2. **Универсальность и лаконичность конвейера вторичного излучения:**
   * сохранение единого универсального буфера [`SecondaryActivationBuffer`](../../core/physics/interaction_buffers.py) (под каскады релаксации и будущее рождение пар) с расчётом причинного `emission_time` непосредственно в ядре процесса/каскада, полной отвязкой [`SecondarySource`](../../core/source/secondary_source.py) от `AtomicRelaxationBank`, поддержкой направленной эмиссии (`direction`), $\mathcal{O}(1)$ LIFO-выборкой без сдвига хвоста и жёстким контролем переполнения;
   * удаление неработоспособной сериализации `"secondary_activations"` из атрибутов HDF5 (предотвращение сбоя при превышении лимита `64 КБ` заголовка HDF5) с сохранением `Stateful Resume` на инварианте полного дренирования батча.
3. **Точечное ускорение узких мест без потери читаемости:**
   * сохранение модульной архитектуры [`ParticlePropagator.step`](../../core/transport/propagator.py) и классов [`Process`](../../core/physics/processes.py) при замене питоновской фазы инвалидации и сбора погибших/вылетевших частиц (`P9`) на компактное `@njit`-ядро без временных масок и `Page Faults`;
   * ленивая инициализация баз данных в [`settings/database_setting.py`](../../settings/database_setting.py) (PEP 562 + пути относительно корня пакета), on-demand смешивание материалов в [`AttenuationDataBase`](../../core/materials/attenuation_database.py), устранение двойной интерполяции элементов в `ElementCSR`, холостых границ Вороного внутри свинца коллиматора и узких мест в обработчиках телеметрии (`LUT`, `@njit`-аккумуляция дозы, удержание `h5py.File`).
4. **Архитектурная гигиена и соблюдение инвариантов проекта:**
   * удаление legacy-прокси из [`SimulationManager`](../../core/transport/simulation_managers.py), мёртвого буфера `MaterialInfoDType`, неиспользуемых объектных методов `ParticleBank`, исправление иерархии `ComptonScattering` и выравнивание стандарта размерностей `hepunits`.

---

## 2. Регламент исполнения для `Orchestrator`

* Реализация ведётся **строго последовательно по фазам 1 $\to$ 5** в основном потоке `Orchestrator` (`Carbon` $\leftrightarrow$ `Hydrogen`).
* Работать итеративно и пофайлово: избегать массового чтения файлов впрок; после структурных правок сигнатур и модулей актуализировать граф `index_repository(name="NMSimToolkit")`.
* В конце каждой фазы запускать целевые и регрессионные тесты строго через `.venv\Scripts\pytest.exe`, не переходя к следующей фазе при падениях.
* Строго соблюдать запрет `hasattr`/`getattr`/`setattr`, суффиксов единиц измерения в идентификаторах, `Zero-Allocation` в `@njit`-ядрах и `Roundtrip`-инвариант конфигураций `export(build(config)) == config`.

---

## 3. Пофазовый план реализации

### Фаза 1. Критические физические инварианты, точная мажоранта ВудКока и численная устойчивость

#### Целевые файлы:
* [`core/physics/physics_buffer.py`](../../core/physics/physics_buffer.py), [`core/physics/physics_compiler.py`](../../core/physics/physics_compiler.py), [`core/physics/physics_kernels.py`](../../core/physics/physics_kernels.py)
* [`core/transport/transport_kernels.py`](../../core/transport/transport_kernels.py), [`core/transport/simulation_managers.py`](../../core/transport/simulation_managers.py)
* [`core/source/source_compiler.py`](../../core/source/source_compiler.py), [`core/source/source_kernels.py`](../../core/source/source_kernels.py), [`core/config/models.py`](../../core/config/models.py)
* [`core/materials/materials.py`](../../core/materials/materials.py), [`core/materials/attenuation_functions.py`](../../core/materials/attenuation_functions.py), [`core/geometry/voxel_volumes.py`](../../core/geometry/voxel_volumes.py)
* [`core/particles/kinematic_state.py`](../../core/particles/kinematic_state.py), [`core/particles/particles_kernels.py`](../../core/particles/particles_kernels.py), [`core/physics/processes_kernels.py`](../../core/physics/processes_kernels.py)

#### Атомарные изменения:
1. **Блокировка нефотонного транспорта (`F-01`) и предупреждение о пороге рождения пар (`F-05`):**
   * В `SimulationManager.__init__` и `SimulationManagerConfig` выбрасывать `ValueError` при `electron_production_cut < math.inf` (с явным сообщением, что транспорт заряженных частиц не реализован).
   * В `SourceCompiler.compile` и `RadiationChannelConfig` выбрасывать `ValueError`, если `channel.species != ParticleSpecies.PHOTON`.
   * В `_compute_activation_time` (`processes_kernels.py`) удалить мёртвую релятивистскую ветку электронов, оставив точный фотонный расчёт $t_{\text{act}} = t_{\text{emit}} + l / c$.
   * В `PhysicsCompiler.compile_scene` добавить проверку максимальной энергии спектра всех источников: при $E_{\max} > 2 m_e c^2$ ($\approx 1.022\text{ МэВ}$) выводить `_logger.warning` об отсутствии процесса рождения электрон-позитронных пар в расчётных сечениях.
2. **Точная суммарная мажоранта ВудКока — Вариант Б (`F-02`):**
   * В `PhysicsBuffer` добавить структуру `WoodcockMajorantBank(NamedTuple)` с полями:
     * `volume_to_majorant_row: NDArray[Index]` длины `num_volumes` (`-1` для гомогенных объёмов, `0..W-1` для ВудКоковских объёмов);
     * `log_majorant_lac: NDArray[Float]` формы `(W, num_grid_rows)` — значения $\ln \left(\max_{m \in V} \sum_p \mu_{m, p}(E_k)\right)$ на общей сетке `MaterialBank`;
     * `log_majorant_slope: NDArray[Float]` формы `(W, num_grid_rows - 1)` — предвычисленные наклоны $\Delta \ln \mu_{\text{maj}} / \Delta \ln E$ (равные `0.0` на дублирующихся узлах краёв поглощения).
   * В `PhysicsCompiler` собирать список всех материалов каждого ВудКоковского объёма (`material_list` для `WoodcockVoxelVolume`, `{collimator.material, hole_material}` для `ParametricParallelCollimator`) и вычислять `WoodcockMajorantBank`. В силу выпуклости функции `LogSumExp` кусочно-линейная в $(\ln E, \ln \mu)$ интерполяция строго гарантирует $\mu_{\text{maj}}^{\text{interp}}(E) \ge \sum_p \mu_{m, p}^{\text{interp}}(E)$ между узлами сетки.
   * В `_transport_kernel_impl`: если `cfunc_addr != 0`, вычислять `majorant_lac` одной скалярной интерполяцией и одним вызовом `math.exp(...)` из `WoodcockMajorantBank` (без чтения 3 процессов несуществующего «максимального материала»); если `cfunc_addr == 0` — вычислять `process_lacs` реального материала объёма как прежде.
   * Удалить физически некорректный метод `Material.__lt__` из `core/materials/materials.py`; в `WoodcockVoxelVolume` убрать выбор материала через `max(material_list)` и заменить молчаливый `material.setter: pass` на явный отказ (`AttributeError` / `ValueError`).
3. **Численная строгость кинематики и флага столкновений (`F-07`):**
   * В конце `_rotate_particle` (`particles_kernels.py`) и после матричного умножения в `_sample_cone_direction` (`source_kernels.py`) добавить ренормализацию вектора направления `inv_norm = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)`.
   * Добавить в `KinematicState` поле `is_uncollided: NDArray[Bool]`, инициализировать его `True` при рождении частицы (`_write_primary`, `inject_secondary_sources_kernel`) и сбрасывать в `False` при записи первого реального взаимодействия, удалив эвристику `_is_uncollided` из `transport_kernels.py`.
   * В `AttenuationFunction.__init__` при заданном `energy_range` захватывать граничные внешние узлы сетки (`max(0, searchsorted(..., side='right') - 1)` и `min(N, searchsorted(..., side='left') + 1)`), исключая замену интерполяции плоским клэмпингом.

#### Верификация Фазы 1:
* `.venv\Scripts\pytest.exe tests/physics/ tests/transport/ tests/materials/ tests/source/` (плюс новые unit-тесты на мажоранту смеси материалов с пересекающимися $K$-краями, `Fail-Fast` электронов и $\theta = 0$ в `is_uncollided`).

---

### Фаза 2. Подоболочечные сечения `EPDL`, полный причинный каскад релаксации и универсальный LIFO-буфер вторичных частиц

#### Целевые файлы:
* [`tables/scripts/generate_nist_xcom_mac.py`](../../tables/scripts/generate_nist_xcom_mac.py), `tables/NIST XCOM Elements MAC.h5`, [`docs/core_architecture.md`](../core_architecture.md)
* [`core/materials/attenuation_database.py`](../../core/materials/attenuation_database.py)
* [`core/physics/physics_buffer.py`](../../core/physics/physics_buffer.py), [`core/physics/physics_compiler.py`](../../core/physics/physics_compiler.py), [`core/physics/interaction_buffers.py`](../../core/physics/interaction_buffers.py)
* [`core/physics/processes.py`](../../core/physics/processes.py), [`core/physics/processes_kernels.py`](../../core/physics/processes_kernels.py)
* [`core/source/secondary_source.py`](../../core/source/secondary_source.py), [`core/source/source_kernels.py`](../../core/source/source_kernels.py), [`core/config/simulation_worker.py`](../../core/config/simulation_worker.py)

#### Атомарные изменения:
1. **Табличные парциальные доли подоболочек `EPDL / EPICS2017` и индексы дочерних вакансий (`F-04`):**
   * Доработать `tables/scripts/generate_nist_xcom_mac.py`: извлекать парциальные фотоэлектрические сечения подоболочек `EPDL` (`MF=23`, `MT=534..599` из `EPICS2017`) и сохранять на родной энергетической сетке каждого элемента нормированные доли ионизации подоболочек $w_s(Z, E_k) = \sigma_{\text{PE}, s}(E_k) / \sigma_{\text{PE, tot}}(E_k)$ с односторонними пределами на краях поглощения (остаток $1 - \sum_{s} w_s(E_k)$ автоматически отвечает внешним оболочкам с $E_{\text{bind}} < 1\text{ кэВ}$). Перегенерировать `tables/NIST XCOM Elements MAC.h5` (подняв `schema_version = "2.2"`).
   * В `PhysicsCompiler._build_atomic_relaxation_bank`:
     * упаковывать подоболочечные доли на собственной энергетической сетке каждого активного элемента сцены (`elem_grid_offsets`, `elem_energy_grid`, `elem_log_energy_grid`, `elem_prob_offsets`, `subshell_fraction`), исключая дублирование таблиц подоболочек по составным материалам `MaterialBank`;
     * разрешать сырые EADL-дизайгнаторы вторичных вакансий в прямые глобальные индексы подоболочек `AtomicRelaxationBank` (`line_vacancy_shell`, `auger_vacancy_shell_1`, `auger_vacancy_shell_2` типа `Index`, `-1` при выходе за сетку оболочек), удалив неиспользуемый массив `subshell_designator`.
2. **Полный стековый каскад релаксации `K -> L -> M -> N` с причинным временем (`F-04`, `A-01.1`):**
   * Перенести конфигурационные поля (`enable_atomic_relaxation: bool`, `photon_production_cut: Float`) из `SecondaryActivationBuffer` в `PhysicsBuffer`; удалить паразитную аллокацию `SecondaryActivationBuffer.allocate(0)` в `Process.apply`.
   * Предвыделить в `SecondaryActivationBuffer` рабочий стек фиксированной глубины `CASCADE_STACK_CAPACITY = 32` (`cascade_shells` и `cascade_times`; нулевой длины для `SecondaryActivationBuffer.disabled()`).
   * Алгоритм каскада для ионизированной оболочки `s_0` в момент `t_act`:
     * положить `(s_0, t_act)` на стек;
     * пока стек не пуст, извлечь `(s, t_vac)`:
       1. **Нативная авто-отсечка по порогу:** если `bind_energy[s] <= photon_production_cut`, прибавить `bind_energy[s]` к `local_deposit` за $\mathcal{O}(1)$ без обращения к ГСЧ и перейти к следующей вакансии;
       2. разыграть время распада вакансии `t_decay = t_vac - math.log(1.0 - u) / decay_constant[s]` (при `decay_constant[s] > 0`, иначе `t_vac`);
       3. разыграть радиационный ($s \to s_1 + \gamma$) или безызлучательный Оже/Костер–Крониг ($s \to s_1 + s_2 + e^-$) переход по таблицам Воза;
       4. если испущен фотон с $E_{\text{line}} \ge E_{\text{cut}, \gamma}$, записать его в `SecondaryActivationBuffer` с `emission_time = t_decay` и маркером изотропного направления `(0.0, 0.0, 0.0)`;
       5. положить валидные дочерние вакансии ($s_1 \ge 0$, $s_2 \ge 0$) в стек со стартовым временем **`t_decay`** (обеспечивая строгую причинность $t_{\text{act}} \le t(K) \le t(L) \le t(M)$);
       6. аккумулировать остаток энергии перестройки оболочек и подпороговых продуктов $E_{\text{bind}}(s) - \sum E_{\text{bind, child}} - E_{\text{emitted\_above\_cut}}$ в `local_deposit` для машинно-точного сохранения энергии.
3. **Универсальный LIFO-буфер вторичных частиц и очистка чекпоинтов (`P-03`, `A-01.2`, `A-01.3`, `F-06`):**
   * В `SecondaryActivationBuffer`: заменить `activation_time` на `emission_time`, удалить `target_z`, `shell_idx`, `process_id` и флаги отсечек; линейно инкрементировать `cursor` при записи и проверять отсутствие переполнения в `SimulationManager._check_no_overflow` со строгим `RuntimeError` (дефолтная ёмкость буфера `4 * batch_capacity`).
   * В `SecondarySource` и `inject_secondary_sources_kernel`:
     * полностью убрать зависимость от `AtomicRelaxationBank` и функцию `_sample_secondary_emission_time`;
     * забирать частицы с конца буфера по схеме **LIFO** (`cursor - 1` вниз до `cursor - count`, `cursor -= count` за $\mathcal{O}(1)$), удалив `_compact_activation_buffer_tail`;
     * если вектор `direction` в слоте равен `(0.0, 0.0, 0.0)`, разыгрывать `_sample_isotropic_direction`, иначе записывать нормализованный вектор из буфера;
     * удалить `SecondarySource.export_state` / `restore_state` и ключ `"secondary_activations"` из `simulation_worker.py`.

#### Верификация Фазы 2:
* Перегенерация таблиц (или проверка скрипта генерации) и прогон `.venv\Scripts\pytest.exe tests/physics/ tests/source/ tests/transport/ tests/config/` (включая тесты баланса энергии полного каскада на свинце/иоде, причинности $t(L) \ge t(K)$, авто-отсечки по `photon_production_cut`, направленной вторичной эмиссии и `RuntimeError` при переполнении буфера).

---

### Фаза 3. `@njit`-финализация шага (`P9`), ленивая база материалов и микрооптимизации геометрии/источников

#### Целевые файлы:
* [`core/transport/simulation_managers.py`](../../core/transport/simulation_managers.py), [`core/transport/transport_kernels.py`](../../core/transport/transport_kernels.py)
* [`core/physics/processes.py`](../../core/physics/processes.py), [`core/physics/processes_kernels.py`](../../core/physics/processes_kernels.py), [`core/physics/physics_compiler.py`](../../core/physics/physics_compiler.py)
* [`settings/database_setting.py`](../../settings/database_setting.py), [`settings/__init__.py`](../../settings/__init__.py)
* [`core/materials/material_database.py`](../../core/materials/material_database.py), [`core/materials/materials.py`](../../core/materials/materials.py), [`core/materials/attenuation_database.py`](../../core/materials/attenuation_database.py), [`core/materials/material_bank.py`](../../core/materials/material_bank.py)
* [`core/geometry/geometry_kernels.py`](../../core/geometry/geometry_kernels.py), [`core/source/source_compiler.py`](../../core/source/source_compiler.py), [`core/source/source_kernels.py`](../../core/source/source_kernels.py)

#### Атомарные изменения:
1. **Замена Python-фазы инвалидации `P9` на `@njit`-ядро и очистка `SimulationManager` (`P-01`, `A-02`):**
   * Сохранить модульный конвейер `ParticlePropagator.step`.
   * Сбрасывать `bank.navigation_state.boundary_distance[p_idx] = 0.0` непосредственно внутри `_compton_kernel_impl` и `_coherent_kernel_impl`, удалив вызов `update_navigation_state_rotate_kernel` из `Process.apply`.
   * Реализовать компактное `@njit(cache=True)`-ядро `finalize_step_kernel`, которое за один проход по `active_indices` проверяет `energy < min_energy` и `current_volume < 0`, деактивирует завершившиеся слоты (`is_active[p_idx] = False`), записывает нерассеянные истории в `InitialStateBuffer` и раскладывает события в `EscapedParticlesBuffer` и `DeadParticlesBuffer` без создания временных массивов и замыканий `self.invalidators`.
   * Удалить из `SimulationManager` 6 пар дублирующих legacy-свойств (`t_ref`, `t_last`, `pending_arrival_time`, `emitted_primaries`, `global_timer`, `activation_buffer`), обращаясь напрямую к `self.primary_source` и `self.secondary_source`, и структурировать параметры конструктора.
2. **Ленивая загрузка баз данных и однократная интерполяция элементов (`A-03`, `P-05`, `A-01.3`):**
   * В `settings/database_setting.py` заменить относительные пути `Path('tables/...')` на вычисление относительно корня проекта `Path(__file__).resolve().parents[1] / 'tables'` и внедрить ленивую загрузку синглтонов через модульный `__getattr__` (PEP 562) с сохранением статических типов в `if TYPE_CHECKING:`.
   * В `MaterialDataBase` перенести счётчик идентификаторов в атрибут экземпляра `self._counter = count(1)` и заменить генерацию одноразовых `namedtuple('composition', ...)` словарём/неизменяемым отображением; в `Material` заменить `@property @cache` на `@functools.cached_property`.
   * В `AttenuationDataBase` перевести смешивание составных материалов на ленивое вычисление при первом обращении `attenuation_database[material]`, векторизовать интерполяцию элементов на сетку материала и переиспользовать эти же парциальные вклады в `PhysicsCompiler._build_element_csr` без повторного скалярного расчёта.
   * Удалить мёртвый `MaterialInfoDType` и `mat_info_buffer` из `MaterialBank` и `PhysicsCompiler`.
3. **Устранение холостых границ Вороного в свинце и дублей в `SourceBuffer` (`P-05`, `A-01.3`):**
   * В `_hex_prism_intersect` (`geometry_kernels.py`) при пролёте внутри свинцовых перегородок `DirectParallelCollimator` проходить транзитные ячейки Вороного без отверстий внутри самого цикла пересечения примитива (возвращая расстояние до реального входа в канал отверстия или выхода из габаритного бокса), исключая паразитные остановки транспорта и ре-рейкастинг внутри однородного свинца.
   * В `_select_thinning_channel` (`source_kernels.py`) кэшировать `math.exp(-lam * candidate_t)` для каналов с одинаковым `source_id`; в `SourceCompiler` выделять массивы нулевой длины `line_grid_high` и `line_pdf_ratio`, когда в сцене нет непрерывных спектров (или не дублировать в них дискретные линии).

#### Верификация Фазы 3:
* `.venv\Scripts\pytest.exe tests/transport/ tests/geometry/ tests/materials/ tests/physics/ tests/source/` (плюс проверка импорта модулей из сторонней рабочей директории и идентичности трассировки `DirectParallelCollimator`).

---

### Фаза 4. Полная генеалогия историй в `HistoryAssemblerHandler` и ускорение обработчиков телеметрии

#### Целевые файлы:
* [`core/data/data_handlers.py`](../../core/data/data_handlers.py)
* [`core/data/dose_map_handler.py`](../../core/data/dose_map_handler.py)
* [`core/data/data_manager.py`](../../core/data/data_manager.py), [`core/data/dataset_write_buffer.py`](../../core/data/dataset_write_buffer.py)

#### Атомарные изменения:
1. **Семейная сборка деревьев историй по `parent_ID` без квадратичного копирования (`F-03`, `P-04`):**
   * В `HistoryAssemblerHandler` перейти от независимого учёта `particle_ID` к отслеживанию **причинных деревьев историй (семей)**:
     * регистрировать рождение частиц из `INITIAL_STATES` независимо от флага `save_initial_states` (удерживая срезы начальных состояний и записывая их в HDF5 только при `save_initial_states=True`) и связывать вторичные `particle_ID` с родительскими деревьями через `parent_ID`, поддерживая множество ещё живых частиц в каждом дереве;
     * помечать дерево как `scored`, если **хотя бы один** его участник (корень или любой потомок) совершил взаимодействие в `target_volumes`;
     * сбрасывать дерево в выходной буфер записи **только после гибели всех частиц этого дерева** (`DEAD_PARTICLES`): если дерево помечено `scored`, записывать начальные состояния и взаимодействия всех его участников (сохраняя как историю погибшего в коллиматоре родителя для зарегистрированного рентгена свинца, так и начальное состояние вылетевшего из кристалла кванта иода для зарегистрированного родителя), иначе освобождать память дерева;
     * устранить квадратичную конкатенацию `np.concatenate` всех накопленных живых историй на каждый чанк `DEAD_PARTICLES`.
2. **Векторизация `SensitiveVolumeHandler`, `@njit`-ядро дозы и дескриптор HDF5 (`P-04`):**
   * В `SensitiveVolumeHandler` предвычислять целочисленный массив отображения `volume_to_group_lut: NDArray[np.int32]` размера `len(flat_list)` (`-1` для нецелевых объёмов, `0..G-1` для целевых групп), полностью убрав списковые включения со строками `dtype=object`.
   * В `DoseGridEntry.accumulate` вынести аффинное преобразование координат `inverse_global_matrix` и индексацию/накопление вокселей в компактное `@njit(cache=True)`-ядро без аллокации `(N, 4)` массива и медленного `np.add.at`.
   * В `DataManager` и `DatasetWriteBuffer` кэшировать структуру уже созданных датасетов в памяти писателя (избегая обхода `_inspect_existing_datasets` на каждый сброс) и удерживать открытый `h5py.File` на время активной сессии потока записи, когда файл не разделяется с конкурирующими процессами (`lock is None`), либо выполнять пакетный сброс за одно открытие файла.

#### Верификация Фазы 4:
* `.venv\Scripts\pytest.exe tests/data/ tests/config/` (плюс новые тесты на: (а) рентген свинцового коллиматора от погибшего вне детектора родителя — оба в HDF5 без висячего `parent_ID`; (б) вылетевший вторичный фотон пика вылета от зарегистрированного родителя).

---

### Фаза 5. Чистота архитектуры, выравнивание стандарта `hepunits` и сквозная верификация

#### Целевые файлы:
* [`core/physics/processes.py`](../../core/physics/processes.py)
* [`core/particles/particles.py`](../../core/particles/particles.py), [`core/particles/particles_kernels.py`](../../core/particles/particles_kernels.py)
* [`core/geometry/woodcock_volumes.py`](../../core/geometry/woodcock_volumes.py), [`core/geometry/voxel_volumes.py`](../../core/geometry/voxel_volumes.py), [`core/geometry/parametric_collimators.py`](../../core/geometry/parametric_collimators.py), [`core/geometry/geometry_compiler.py`](../../core/geometry/geometry_compiler.py), [`core/geometry/spect_kinematics.py`](../../core/geometry/spect_kinematics.py)
* [`core/scene/dose_grid_node.py`](../../core/scene/dose_grid_node.py), [`core/other/nonunique_array.py`](../../core/other/nonunique_array.py), [`core/source/sources.py`](../../core/source/sources.py)
* [`core/data/metadata_collector.py`](../../core/data/metadata_collector.py), [`core/data/data_manager.py`](../../core/data/data_manager.py), [`core/config/simulation_worker.py`](../../core/config/simulation_worker.py)
* Связанные слои `gui/` и `core/config/` (при переименовании `DoseGridNode.memory_footprint` и выравнивании радиан в `spect_kinematics.py` с сохранением `Roundtrip`).

#### Атомарные изменения:
1. **Иерархия классов, удаление мёртвого кода и LBYL (`A-04`):**
   * Наследовать `ComptonScattering` напрямую от `Process` (выделив флаг `invalidates_navigation` на уровень базового `Process` или убрав его за ненадобностью после переноса сброса `boundary_distance` внутрь ядер рассеяния в Фазе 3); удалить нерабочий стаб `PairProduction`.
   * Удалить неиспользуемые методы `ParticleBank.inject_particles`, `move`, `rotate` и мёртвые пакетные ядра `move_kernel`, `rotate_kernel`, `update_navigation_state_inject_kernel`, `update_navigation_state_move_kernel`.
   * Удалить мёртвые методы `_parametric_function` из ВудКоковских объёмов и перенести импорт `flattened_scene` в начало `geometry_compiler.py`.
   * В `NonuniqueArray` заменить блоки `try ... except TypeError: pass` на явные проверки типов LBYL.
   * Упростить перегруженный конструктор `DiscreteSpectrum` от лишних полиморфных форматов «сахара» с обновлением вызовов в тестах.
   * В `core/data/metadata_collector.py` убрать прямой импорт Pydantic-схем из `core.config.models` и собирать метаданные по всем источникам сцены (`sources`), а не только `sources[0]`.
2. **Выравнивание единиц `hepunits` и имён идентификаторов (`A-04`):**
   * Перевести расчётные функции `core/geometry/spect_kinematics.py` на канонические радианы (`hepunits.rad == 1.0`), оставив конвертацию градусов строго на границе внешних протоколов/GUI с полным соблюдением `Roundtrip`.
   * Переименовать `DoseGridNode.memory_mb` $\to$ `DoseGridNode.memory_footprint` (без суффикса единиц измерения) во всём проекте.
   * Согласовать единицы времени (`ns`) и углов (`rad`) при записи канонических секций метаданных в `metadata_collector.py`, `simulation_worker.py` и `data_manager.py`.
3. **Финальная переиндексация и полный прогон тестов:**
   * Вызвать `index_repository(name="NMSimToolkit")` в `codebase-memory`.
   * Выполнить полный тестовый набор `.venv\Scripts\pytest.exe`.
