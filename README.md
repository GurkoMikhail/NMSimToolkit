# NMSimToolkit (Nuclear Medicine Simulation Toolkit)

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](tests/)

**NMSimToolkit** — современный программный комплекс и интерактивное 3D-приложение для физико-математического Монте-Карло моделирования систем ядерной медицины и радиационной дозиметрии. Текущая версия сфокусирована на высокоточном моделировании однофотонной эмиссионной компьютерной томографии (**ОФЭКТ/SPECT**) и дозиметрии фотонного излучения (с архитектурным заделом под позитронно-эмиссионную томографию **ПЭТ/PET** и транспорт заряженных частиц).

Расчетное ядро `NMSimToolkit` отвечает за транспорт излучения и запись микроскопических взаимодействий и деревьев генеалогии в HDF5, образуя единый исследовательский стек со смежным пакетом постобработки **`NMSpectToolkit`** (`nmspect`), в котором реализованы приборный тракт Digitizer сцинтиллятора, спектрометрия, коррекция рассеяния `DEW/TEW`, томографическая реконструкция (`FBP`, `MLEM`, `OSEM`) и экспорт в `NeXus` / `DICOM NM`.

---

## Ключевые возможности

* **Высокопроизводительный транспорт фотонов (Data-Oriented Design / SoA):** Моделирование методом Монте-Карло в плоских безаллокационных буферах Numba JIT с дельта-трекингом Вудкока по точной поточечной огибающей сечений (`WoodcockMajorantBank`), аналитическим RayCasting-ом периодических коллиматоров (`PeriodicHexPrism`), пуассоновским потоком распадов Льюиса–Шедлера и побитово идентичным досчетом симуляций (`Stateful Resume`).
* **Физические взаимодействия и каскады атомной релаксации (Zero-Compromise Physics):**
  * Фотоэлектрическое поглощение, некогерентное (комптоновское со связностью $S(x, Z)$) и когерентное (рэлеевское с форм-факторами $F(x, Z)$) рассеяние на базе таблиц `NIST XCOM v3.1` (`1 кэВ – 20 МэВ`) с сохранением точных скачков на $K/L/M/N$-краях поглощения, $\mathcal{O}(1)$ лог-индексом (`MaterialBank`) и выбором элемента-мишени $Z$ по парциальным сечениям (`ElementCSR`).
  * Выбор ионизированной подоболочки по таблицам `ENDF/B-VIII.0 EPDL2017` и полный стек-ориентированный DFS-каскад атомной релаксации `K -> L -> M -> N` по базе `ENDF/B-VIII.0 EADL` с генерацией характеристического рентгеновского излучения (`SecondarySource`) и причинной сборкой семей историй по `parent_ID` (`GenealogyTracker`, `HistoryAssemblerHandler`).
  * *Границы текущей физической модели:* транспорт заряженных частиц ($e^\pm$) и рождение пар выше $1.022\text{ МэВ}$ находятся в разработке (вторичные электроны депонируют энергию локально в приближении электронного равновесия CPE / Кермы; см. [`verification/README.md`](verification/README.md)).
* **Интерактивный 3D-вьюпорт (PyVista / VTK):**
  * Отображение геометрии коллиматоров, кристаллов детектора и воксельных фантомов (с физической палитрой материалов и режимом псевдорентгена DRR).
  * Runtime-трекинг траекторий частиц с цветовой дифференциацией физических процессов в реальном времени.
  * Манипуляторы томографических орбит ОФЭКТ (`GantryNode`, `GammaCameraNode`) и каркаса колец ПЭТ (`PetScanner`), а также UE-Style 3D Gizmo (`TransformGizmo`).
* **3D-визуализация накопления дозы (Volume Rendering):**
  * In-place отображение нескольких сеток воксельного энерговыделения (`DoseGridNode`) без задержек и пересоздания шейдеров GPU.
  * Медицинские палитры псевдоокрашивания (*Hot Iron*, *Rainbow*, *GE Color* и др.) с динамическим отсечением фона.
* **Онлайн-телеметрия и экспресс-спектрометрия в GUI:**
  * Накопление 2D-проекций гамма-камеры в разделяемой памяти (`SharedMemory` IPC).
  * Онлайн-спектр энерговыделений и построение профилей счета в реальном времени (полная постобработка Digitizer и 3D-реконструкция выполняются пакетом `NMSpectToolkit`).
* **Декларативная архитектура и строгий Roundtrip:** Конфигурирование сцен, композиционных источников (`PointDistribution`, `VoxelDistribution`, `DiscreteSpectrum`, `ContinuousSpectrum`) и протоколов сканирования (`StepAndShoot`, `CustomSweep`) через YAML-файлы с привязкой размерных переменных (`Property Binding`), паспортными метаданными (`SourceMetadataConfig`) и соблюдением инварианта `export(build(config)) == config`.

---

## Установка (требуется Python 3.12+)

### Вариант 1: Через `uv` (Рекомендуется)
[uv](https://github.com/astral-sh/uv) обеспечивает быструю установку и гарантирует воспроизводимость зависимостей:
```bash
git clone https://github.com/GurkoMikhail/NMSimToolkit.git
cd NMSimToolkit
uv sync
```

### Вариант 2: Стандартный `pip` и виртуальное окружение `.venv`
```bash
python -m venv .venv
# Активация окружения (Windows PowerShell):
.venv\Scripts\Activate.ps1
# Активация окружения (Linux / macOS):
# source .venv/bin/activate

pip install -e .
```
Либо установка зависимостей по файлу:
```bash
pip install -r requirements.txt
```

---

## Запуск

### 1. Графический интерфейс (GUI)
После установки пакета доступна CLI-команда:
```bash
nmsim-gui
```
Или прямой вызов модуля:
```bash
python -m gui.app
```

### 2. Пакетный расчет через CLI
Для запуска моделирования без графического интерфейса по YAML-конфигурации:
```bash
nmsim-cli examples/nema_1_cam.yaml
# или
python run_simulation.py examples/tb161_nema_protocol.yaml
```

### 3. Клинические сценарии и примеры
В каталоге [`examples/`](examples/README.md) доступны готовые скрипты и YAML-конфигурации экспериментов:
```bash
python examples/brain_main.py             # Томография головного мозга (фантом Хоффмана)
python examples/heart_main.py             # Сцинтиграфия миокарда (99mTc-MIBI, 60 ракурсов)
python examples/heart_32_main.py          # 32-проекционная ОФЭКТ миокарда
python examples/lung_cancer_main.py       # Моделирование патологий легких
python examples/tb161_nema_simulation.py  # Двухкамерный протокол ОФЭКТ 161Tb с фантомом NEMA IEC
```

---

## Структура репозитория

```
NMSimToolkit/
├── core/                # Вычислительное ядро Монте-Карло (DoD/SoA), физика, геометрия, конфигурация, HDF5
├── gui/                 # MVVM-архитектура графического интерфейса (PySide6 / VTK)
│   ├── controllers/     # Медиаторы сессий (OrchestratorSession, SceneViewportController, IPCReceiver)
│   ├── factories/       # Фабрики декларативной сборки составных узлов (GammaCameraNode)
│   ├── models/          # Модели настроек GUI и импорта распределений
│   ├── viewmodels/      # Обобщенные ViewModels графа сцены (NodeViewModel[T]), процедур и обработчиков
│   ├── views/           # Главное окно, секции инспектора свойств, виджеты биндинга и просмотрщик результатов
│   └── viewport_3d/     # 3D-вьюпорт VTK, рендереры треков/дозы/фантомов и кинематические манипуляторы
├── infra/               # Инфраструктурные сервисы и мониторинг (Telegram-уведомления)
├── settings/            # Конфигурация подключения к базам данных материалов и процессов
├── docs/                # Архитектурная документация, описание кинематики, бэклог и архив спецификаций
├── examples/            # Скрипты и YAML-протоколы клинических сценариев моделирования ОФЭКТ
├── phantoms/            # Цифровые анатомические и тестовые фантомы (NEMA IEC, Hoffman)
├── tables/              # HDF5-базы сечений NIST XCOM v3.1, подоболочек EPDL2017, релаксации EADL и генератор
├── verification/        # Автономный фреймворк физической верификации (physics/, collimators/) и профилирования (profiling/)
├── tests/               # Модульные и интеграционные тесты, сгруппированные по доменным пакетам:
│   ├── config/          # Тесты Pydantic-схем, Roundtrip, SweepCompiler и TemplateBinder
│   ├── controllers/     # Тесты сессий оркестратора, воркеров и IPC
│   ├── data/            # Тесты DataManager, обработчиков HDF5, GenealogyTracker и DistributionLoader
│   ├── geometry/        # Тесты геометрии, компилятора сцены, коллиматоров и RayCasting
│   ├── materials/       # Тесты базы материалов, краев поглощения и функций ослабления
│   ├── other/           # Тесты пространственных трансформаций и векторов SoA
│   ├── particles/       # Тесты банков частиц SoA
│   ├── physics/         # Тесты кернелов Комптона, Рэлея, фотоэффекта, релаксации EADL и PhysicsCompiler
│   ├── source/          # Тесты композиционных источников, таблиц Воза и потока Льюиса–Шедлера
│   ├── transport/       # Тесты пропагатора, Woodcock-трекинга и SimulationManager
│   ├── viewmodels/      # Тесты NodeViewModel, процедур и кинематических ограничений
│   ├── viewport_3d/     # Тесты 3D-вьюпорта, гизмо и рендереров
│   └── views/           # Тесты главного окна, секций инспектора и виджетов
├── pyproject.toml       # Метаданные пакета и настройки инструментов (Python 3.12+)
└── run_simulation.py    # Точка входа для пакетного запуска симуляций из CLI
```

---

## Тестирование, верификация и проверка типов

Все команды разработки и проверки выполняются через виртуальное окружение `.venv`:
```powershell
# Полный набор модульных и интеграционных тестов
.venv\Scripts\pytest.exe

# Статистические и физические верификационные тесты (EXP-01..EXP-08)
.venv\Scripts\pytest.exe -m verification

# Публикационные прогоны фреймворка верификации и профилирования
.venv\Scripts\python.exe -m verification.run_verification --domain physics --experiments all
.venv\Scripts\python.exe -m verification.run_verification --domain collimators --experiments all
.venv\Scripts\python.exe -m verification.run_profiling

# Статический анализ типов mypy
.venv\Scripts\mypy.exe --python-version 3.12 --ignore-missing-imports core gui infra settings run_simulation.py examples
```

---

## Документация

Подробные архитектурные спецификации, отчеты верификации и инженерная документация:
* [Оглавление технической документации (`docs/README.md`)](docs/README.md)
* [Архитектура расчетного ядра (`docs/core_architecture.md`)](docs/core_architecture.md)
* [Архитектура графического интерфейса (`docs/gui_architecture.md`)](docs/gui_architecture.md)
* [Кинематическая система и детекторы (`docs/kinematic_system.md`)](docs/kinematic_system.md)
* [Архитектурный бэклог проекта (`docs/architecture_backlog.md`)](docs/architecture_backlog.md)
* [Фреймворк верификации и бенчмаркинга (`verification/README.md`)](verification/README.md)

---

## Лицензия

Проект распространяется под открытой лицензией [MIT License](LICENSE).

