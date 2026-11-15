# Комплексный отчет по профилированию и анализу узких мест NMSimToolkit

**Общее время работы профилировочного стенда:** `599.84 с` | **Время холодного прогрева JIT/cfunc:** `6.16 с` | **Режим:** 100% Zero-Overhead для боевого ядра `core/` (Warm Steady-State + диагностика Cold Compile).

## 0. Контроль теплового режима и стабильности частоты CPU (Thermal Guard)

| Контрольная точка этапа | Время CPU-маяка (мс) | Относительная частота CPU (%) | Пауза охлаждения (с) |
| :--- | :---: | :---: | :---: |
| `01_Baseline_After_JIT_Warmup` | 37.45 | **100.0%** | 0.0 |
| `02_Before_cProfile_Suite` | 39.53 | **94.8%** | 1.5 |
| `03_Before_DataHandlers_Suite` | 35.47 | **105.6%** | 4.5 |
| `04_Before_StepProfiler_Suite` | 35.19 | **106.4%** | 1.5 |
| `05_Before_Telemetry_Suite` | 34.35 | **109.0%** | 1.5 |
| `06_Before_MicroBenchmarks` | 35.02 | **106.9%** | 1.5 |
| `07_Before_Orchestrator_Scaling` | 36.04 | **103.9%** | 1.5 |
| `08_Before_BatchSize_Sweep` | 35.34 | **106.0%** | 1.5 |
| `09_After_Full_Pipeline` | 35.70 | **104.9%** | 0.5 |

## 1. Профилирование конвейера CPython (`cProfile` / `pstats`, Warm Steady-State)

![Распределение времени cProfile по доменам](01_cprofile_domain_breakdown.png)

### 1.1. Сводная декомпозиция времени по доменам (сквозной однопоточный режим)

| Сцена | Коллиматор | Шагов | Историй | Steady-State (с) | Историй/с | JIT Транспорт (%) | JIT Процессы (%) | Источник (%) | Буферы+Escaped (%) | DataHandler CPU (%) | HDF5 I/O (%) | Дамп `.prof` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `W1_PointSource_Parametric` | `parametric` | 6 | 40,000 | 0.297 | **134,896** | 3.7% | 2.6% | 7.5% | 1.7% | 68.0% | 4.2% | `W1_PointSource_Parametric_end_to_end.prof` |
| `W1_PointSource_Direct` | `direct` | 27 | 40,000 | 0.340 | **117,759** | 3.1% | 2.5% | 7.6% | 1.0% | 62.9% | 6.2% | `W1_PointSource_Direct_end_to_end.prof` |
| `W2_NEMA_Tb161_Parametric` | `parametric` | 18 | 25,000 | 0.376 | **66,556** | 9.6% | 9.5% | 4.6% | 0.8% | 49.7% | 8.8% | `W2_NEMA_Tb161_Parametric_end_to_end.prof` |
| `W2_NEMA_Tb161_Direct` | `direct` | 26 | 25,000 | 0.390 | **64,038** | 9.8% | 9.5% | 3.9% | 0.9% | 50.6% | 9.2% | `W2_NEMA_Tb161_Direct_end_to_end.prof` |
| `W3_Heart_Tc99m_Parametric` | `parametric` | 23 | 25,000 | 0.407 | **61,427** | 15.0% | 10.3% | 4.0% | 1.3% | 52.0% | 5.4% | `W3_Heart_Tc99m_Parametric_end_to_end.prof` |
| `W3_Heart_Tc99m_Direct` | `direct` | 24 | 25,000 | 0.478 | **52,314** | 12.0% | 9.3% | 5.8% | 1.2% | 45.2% | 9.1% | `W3_Heart_Tc99m_Direct_end_to_end.prof` |

### 1.2. Штатный двухпоточный режим (`SimulationManager` + `DataManager` в разных потоках)

| Сцена | Коллиматор | Wall-Time (с) | Поток Sim (с) | Поток Data (с) | Ожидание `queue.put` (с) | Ожидание `queue.get` (с) | Активная работа Data (с) | Tail Drain Lag (мс) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W1_PointSource_Parametric` | `parametric` | 0.263 | 0.149 | 0.375 | 0.0001 | 0.0490 | 0.326 | 112.23 |
| `W1_PointSource_Direct` | `direct` | 0.334 | 0.215 | 0.364 | 0.0001 | 0.0662 | 0.298 | 118.38 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | 0.311 | 0.183 | 0.407 | 0.0001 | 0.1064 | 0.300 | 126.17 |
| `W2_NEMA_Tb161_Direct` | `direct` | 0.307 | 0.187 | 0.394 | 0.0001 | 0.1033 | 0.291 | 119.50 |
| `W3_Heart_Tc99m_Parametric` | `parametric` | 0.351 | 0.210 | 0.482 | 0.0001 | 0.1613 | 0.320 | 140.55 |
| `W3_Heart_Tc99m_Direct` | `direct` | 0.376 | 0.210 | 0.475 | 0.0001 | 0.1277 | 0.348 | 165.15 |

### 1.3. Топ-12 функций по собственному времени (`tottime`, без JIT-компиляции) — `W2_NEMA_Tb161_Parametric`

| № | Функция | Файл и строка | Вызовы (`ncalls`) | `tottime` (с) | `cumtime` (с) | Доля (%) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `_get_or_create_tree` | `core/data/data_handlers.py:564` | 80,318 | 0.0581 | 0.0763 | **15.5%** |
| 2 | `_flush_group` | `core/data/dataset_write_buffer.py:326` | 4 | 0.0534 | 0.0655 | **14.2%** |
| 3 | `step` | `core/transport/propagator.py:65` | 18 | 0.0359 | 0.0781 | **9.6%** |
| 4 | `_process_dead_particles` | `core/data/data_handlers.py:752` | 1 | 0.0282 | 0.0470 | **7.5%** |
| 5 | `_register_interactions_chunk` | `core/data/data_handlers.py:657` | 1 | 0.0206 | 0.0708 | **5.5%** |
| 6 | `make_fid` | `h5py/_hl/files.py:212` | 2 | 0.0204 | 0.0204 | **5.4%** |
| 7 | `<method 'get' of 'dict' objects>` | `~:0` | 185,874 | 0.0185 | 0.0194 | **4.9%** |
| 8 | `_process_kernel` | `core/physics/processes_kernels.py:659` | 16 | 0.0176 | 0.0192 | **4.7%** |
| 9 | `replenish_bank` | `core/source/primary_source.py:63` | 1 | 0.0172 | 0.0174 | **4.6%** |
| 10 | `_process_kernel` | `core/physics/processes_kernels.py:624` | 18 | 0.0149 | 0.0167 | **4.0%** |
| 11 | `_register_initial_chunk` | `core/data/data_handlers.py:608` | 1 | 0.0147 | 0.0564 | **3.9%** |
| 12 | `process_chunk` | `core/data/data_handlers.py:536` | 3 | 0.0130 | 0.1871 | **3.5%** |

### 1.3. Топ-12 функций по собственному времени (`tottime`, без JIT-компиляции) — `W2_NEMA_Tb161_Direct`

| № | Функция | Файл и строка | Вызовы (`ncalls`) | `tottime` (с) | `cumtime` (с) | Доля (%) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `_flush_group` | `core/data/dataset_write_buffer.py:326` | 4 | 0.0481 | 0.0605 | **12.3%** |
| 2 | `_get_or_create_tree` | `core/data/data_handlers.py:564` | 80,348 | 0.0388 | 0.0638 | **9.9%** |
| 3 | `step` | `core/transport/propagator.py:65` | 26 | 0.0382 | 0.0853 | **9.8%** |
| 4 | `_process_dead_particles` | `core/data/data_handlers.py:752` | 1 | 0.0306 | 0.0528 | **7.8%** |
| 5 | `_register_interactions_chunk` | `core/data/data_handlers.py:657` | 1 | 0.0247 | 0.0512 | **6.3%** |
| 6 | `<method 'get' of 'dict' objects>` | `~:0` | 185,996 | 0.0232 | 0.0245 | **5.9%** |
| 7 | `make_fid` | `h5py/_hl/files.py:212` | 2 | 0.0231 | 0.0232 | **5.9%** |
| 8 | `_register_initial_chunk` | `core/data/data_handlers.py:608` | 1 | 0.0213 | 0.0791 | **5.4%** |
| 9 | `_process_kernel` | `core/physics/processes_kernels.py:659` | 20 | 0.0173 | 0.0196 | **4.4%** |
| 10 | `_process_kernel` | `core/physics/processes_kernels.py:624` | 21 | 0.0158 | 0.0185 | **4.1%** |
| 11 | `replenish_bank` | `core/source/primary_source.py:63` | 1 | 0.0153 | 0.0154 | **3.9%** |
| 12 | `process_chunk` | `core/data/data_handlers.py:536` | 3 | 0.0147 | 0.1977 | **3.8%** |

## 2. Сравнительный анализ обработчиков данных (`DataHandlers`) и HDF5 I/O (Warm Steady-State)

![Сравнение DataHandlers](02_data_handlers_comparison.png)

| Сцена | Коллиматор | Код обработчика | Транспорт (с) | CPU хэндлера (с) | HDF5 I/O (с) | Доля Data (%) | Оверхед к Baseline (%) | Wall-Time 2 потока (с) | Tail Lag (мс) | Размер HDF5 (МБ) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W1_PointSource_Parametric` | `parametric` | `H0_NullDrain_NoEscaped` | 0.035 | 0.000 | 0.000 | **0.1%** | +0.0% | 0.052 | 13.79 | 0.00 |
| `W1_PointSource_Parametric` | `parametric` | `H0_NullDrain_WithEscaped` | 0.038 | 0.000 | 0.000 | **0.1%** | +8.0% | 0.042 | 2.49 | 0.00 |
| `W1_PointSource_Parametric` | `parametric` | `H1_SensitiveVolume` | 0.037 | 0.000 | 0.043 | **56.3%** | +121.4% | 0.081 | 50.30 | 0.03 |
| `W1_PointSource_Parametric` | `parametric` | `H2_HistoryAssembler_NoInit` | 0.045 | 0.049 | 0.043 | **67.2%** | +293.8% | 0.130 | 54.60 | 0.04 |
| `W1_PointSource_Parametric` | `parametric` | `H3_HistoryAssembler_Full_Gzip` | 0.042 | 0.059 | 0.060 | **74.2%** | +364.1% | 0.187 | 73.76 | 0.05 |
| `W1_PointSource_Parametric` | `parametric` | `H4_HistoryAssembler_Full_NoComp` | 0.037 | 0.027 | 0.025 | **58.8%** | +156.2% | 0.117 | 46.74 | 9.03 |
| `W1_PointSource_Parametric` | `parametric` | `H5_DirectStream` | 0.035 | 0.000 | 0.074 | **68.4%** | +208.6% | 0.087 | 53.50 | 0.68 |
| `W1_PointSource_Parametric` | `parametric` | `H6_DoseMap` | 0.033 | 0.004 | 0.018 | **40.3%** | +61.0% | 0.049 | 13.92 | 0.21 |
| `W1_PointSource_Parametric` | `parametric` | `H7_Combined_History_And_Dose` | 0.042 | 0.032 | 0.095 | **75.2%** | +387.2% | 0.163 | 78.00 | 0.24 |
| `W1_PointSource_Direct` | `direct` | `H0_NullDrain_NoEscaped` | 0.052 | 0.000 | 0.000 | **0.1%** | +0.0% | 0.049 | 1.81 | 0.00 |
| `W1_PointSource_Direct` | `direct` | `H0_NullDrain_WithEscaped` | 0.037 | 0.000 | 0.000 | **0.1%** | -28.1% | 0.052 | 9.68 | 0.00 |
| `W1_PointSource_Direct` | `direct` | `H1_SensitiveVolume` | 0.044 | 0.000 | 0.036 | **46.1%** | +49.7% | 0.076 | 31.77 | 0.03 |
| `W1_PointSource_Direct` | `direct` | `H2_HistoryAssembler_NoInit` | 0.048 | 0.026 | 0.040 | **57.8%** | +119.0% | 0.130 | 52.52 | 0.03 |
| `W1_PointSource_Direct` | `direct` | `H3_HistoryAssembler_Full_Gzip` | 0.040 | 0.030 | 0.056 | **68.3%** | +143.9% | 0.132 | 59.55 | 0.03 |
| `W1_PointSource_Direct` | `direct` | `H4_HistoryAssembler_Full_NoComp` | 0.038 | 0.049 | 0.033 | **68.2%** | +132.5% | 0.097 | 44.03 | 6.03 |
| `W1_PointSource_Direct` | `direct` | `H5_DirectStream` | 0.034 | 0.000 | 0.059 | **63.6%** | +78.6% | 0.086 | 52.05 | 0.68 |
| `W1_PointSource_Direct` | `direct` | `H6_DoseMap` | 0.035 | 0.000 | 0.014 | **29.1%** | -7.7% | 0.048 | 16.55 | 0.21 |
| `W1_PointSource_Direct` | `direct` | `H7_Combined_History_And_Dose` | 0.037 | 0.047 | 0.058 | **74.0%** | +176.2% | 0.140 | 65.16 | 0.23 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `H0_NullDrain_NoEscaped` | 0.085 | 0.000 | 0.000 | **0.0%** | +0.0% | 0.104 | 13.48 | 0.00 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `H0_NullDrain_WithEscaped` | 0.086 | 0.000 | 0.000 | **0.1%** | +1.9% | 0.086 | 1.59 | 0.00 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `H1_SensitiveVolume` | 0.085 | 0.000 | 0.037 | **31.1%** | +41.1% | 0.134 | 33.53 | 0.04 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `H2_HistoryAssembler_NoInit` | 0.095 | 0.042 | 0.051 | **49.4%** | +122.8% | 0.205 | 87.92 | 0.05 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `H3_HistoryAssembler_Full_Gzip` | 0.095 | 0.084 | 0.061 | **60.4%** | +182.7% | 0.215 | 88.98 | 0.06 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `H4_HistoryAssembler_Full_NoComp` | 0.093 | 0.052 | 0.025 | **45.1%** | +100.4% | 0.172 | 57.05 | 12.04 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `H5_DirectStream` | 0.090 | 0.000 | 0.139 | **60.8%** | +171.1% | 0.219 | 131.67 | 2.65 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `H6_DoseMap` | 0.084 | 0.000 | 0.010 | **10.9%** | +10.6% | 0.092 | 9.86 | 0.73 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `H7_Combined_History_And_Dose` | 0.090 | 0.078 | 0.061 | **60.6%** | +170.5% | 0.230 | 103.28 | 0.78 |
| `W2_NEMA_Tb161_Direct` | `direct` | `H0_NullDrain_NoEscaped` | 0.091 | 0.000 | 0.000 | **0.0%** | +0.0% | 0.092 | 2.02 | 0.00 |
| `W2_NEMA_Tb161_Direct` | `direct` | `H0_NullDrain_WithEscaped` | 0.084 | 0.000 | 0.000 | **0.0%** | -7.1% | 0.089 | 1.65 | 0.00 |
| `W2_NEMA_Tb161_Direct` | `direct` | `H1_SensitiveVolume` | 0.088 | 0.000 | 0.039 | **31.3%** | +36.0% | 0.117 | 35.20 | 0.04 |
| `W2_NEMA_Tb161_Direct` | `direct` | `H2_HistoryAssembler_NoInit` | 0.086 | 0.073 | 0.070 | **62.3%** | +151.1% | 0.182 | 80.24 | 0.05 |
| `W2_NEMA_Tb161_Direct` | `direct` | `H3_HistoryAssembler_Full_Gzip` | 0.083 | 0.069 | 0.067 | **62.2%** | +140.4% | 0.194 | 98.76 | 0.06 |
| `W2_NEMA_Tb161_Direct` | `direct` | `H4_HistoryAssembler_Full_NoComp` | 0.083 | 0.070 | 0.050 | **59.1%** | +123.7% | 0.193 | 81.39 | 12.04 |
| `W2_NEMA_Tb161_Direct` | `direct` | `H5_DirectStream` | 0.084 | 0.000 | 0.137 | **61.9%** | +143.0% | 0.226 | 141.42 | 2.65 |
| `W2_NEMA_Tb161_Direct` | `direct` | `H6_DoseMap` | 0.080 | 0.000 | 0.014 | **15.1%** | +2.6% | 0.103 | 23.13 | 0.73 |
| `W2_NEMA_Tb161_Direct` | `direct` | `H7_Combined_History_And_Dose` | 0.087 | 0.046 | 0.062 | **55.5%** | +114.6% | 0.229 | 110.13 | 0.78 |

### 2.1. Зависимость времени обработки от емкости буфера (`buffer_capacity`)

| Сцена | Коллиматор | `buffer_capacity` | Чанков | Транзакций HDF5 | Транспорт (с) | CPU фильтрация (с) | HDF5 I/O (с) | Суммарно (с) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `5,000` | 7 | 3 | 0.099 | 0.116 | 0.085 | 0.299 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `15,000` | 7 | 3 | 0.136 | 0.236 | 0.091 | 0.462 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `50,000` | 5 | 3 | 0.130 | 0.189 | 0.084 | 0.403 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `200,000` | 3 | 3 | 0.103 | 0.156 | 0.093 | 0.351 |
| `W2_NEMA_Tb161_Direct` | `direct` | `5,000` | 7 | 3 | 0.096 | 0.072 | 0.090 | 0.258 |
| `W2_NEMA_Tb161_Direct` | `direct` | `15,000` | 7 | 3 | 0.129 | 0.096 | 0.075 | 0.300 |
| `W2_NEMA_Tb161_Direct` | `direct` | `50,000` | 5 | 3 | 0.108 | 0.131 | 0.074 | 0.313 |
| `W2_NEMA_Tb161_Direct` | `direct` | `200,000` | 3 | 3 | 0.119 | 0.100 | 0.087 | 0.306 |

## 3. Детальная 10-фазная декомпозиция пошагового цикла симуляции (Warm Steady-State)

![10-фазная декомпозиция шага](03_step_phase_breakdown.png)

| Сцена | Коллиматор | Шагов | Историй | Steady-State (с) | Историй/с | P2: Source (%) | P4: Geometry (%) | P5: Woodcock (%) | P8: Processes (%) | P9: Invalid+Esc (%) | P10: Data+HDF5 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W1_PointSource_Parametric` | `parametric` | 29 | 300,000 | 1.018 | **294,711** | 17.2% | 2.0% | 4.9% | 6.1% | 3.7% | 64.8% |
| `W1_PointSource_Direct` | `direct` | 52 | 300,000 | 0.956 | **313,807** | 19.3% | 3.8% | 3.3% | 7.1% | 4.1% | 60.8% |
| `W2_NEMA_Tb161_Parametric` | `parametric` | 37 | 150,000 | 1.146 | **130,895** | 8.5% | 2.1% | 13.1% | 16.8% | 1.5% | 56.1% |
| `W2_NEMA_Tb161_Direct` | `direct` | 75 | 150,000 | 1.099 | **136,471** | 8.4% | 2.6% | 11.0% | 17.3% | 1.7% | 57.0% |
| `W3_Heart_Tc99m_Parametric` | `parametric` | 51 | 150,000 | 1.355 | **110,738** | 10.0% | 3.0% | 20.3% | 16.9% | 1.5% | 46.6% |
| `W3_Heart_Tc99m_Direct` | `direct` | 50 | 150,000 | 1.289 | **116,374** | 8.2% | 3.8% | 19.2% | 16.7% | 1.6% | 48.6% |

### 3.1. Внутренняя декомпозиция инжекции источника и физических процессов (Warm Steady-State)

| Сцена | Коллиматор | `inject_poisson_sources_kernel` (мс) | `finalize_step_kernel` (мс) | Фотоэффект (мс) | Комптон (мс) | Рэлей (мс) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `W1_PointSource_Parametric` | `parametric` | 175.07 | 31.53 | 52.81 | 5.90 | 3.79 |
| `W1_PointSource_Direct` | `direct` | 183.94 | 31.92 | 56.47 | 6.51 | 4.65 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | 96.73 | 7.96 | 79.98 | 94.61 | 17.47 |
| `W2_NEMA_Tb161_Direct` | `direct` | 92.15 | 8.40 | 79.38 | 92.28 | 18.11 |
| `W3_Heart_Tc99m_Parametric` | `parametric` | 134.43 | 10.26 | 49.52 | 165.29 | 13.43 |
| `W3_Heart_Tc99m_Direct` | `direct` | 105.28 | 10.07 | 46.92 | 155.77 | 12.51 |

### 3.2. Сравнение `Cold Propagator Overhead` vs `Warm Steady-State`

| Сцена | Коллиматор | Историй | Cold JIT пропагатора (с) | Полное время Cold (с) | Чистое время Warm (с) | Speedup (Warm/Cold) | Скорость Cold (ист./с) | Скорость Warm (ист./с) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W1_PointSource_Parametric` | `parametric` | 300,000 | 2.547 | 3.565 | **1.018** | **3.5x** | 84,148 | **294,711** |
| `W1_PointSource_Direct` | `direct` | 300,000 | 2.547 | 3.503 | **0.956** | **3.7x** | 85,636 | **313,807** |
| `W2_NEMA_Tb161_Parametric` | `parametric` | 150,000 | 2.547 | 3.693 | **1.146** | **3.2x** | 40,616 | **130,895** |
| `W2_NEMA_Tb161_Direct` | `direct` | 150,000 | 2.547 | 3.646 | **1.099** | **3.3x** | 41,137 | **136,471** |
| `W3_Heart_Tc99m_Parametric` | `parametric` | 150,000 | 2.547 | 3.902 | **1.355** | **2.9x** | 38,444 | **110,738** |
| `W3_Heart_Tc99m_Direct` | `direct` | 150,000 | 2.547 | 3.836 | **1.289** | **3.0x** | 39,102 | **116,374** |

### 3.3. Разделение стационарной фазы полного банка (`Full-Bank Phase`) и фазы опустошения (`Tail Depletion Phase`)

| Сцена | Коллиматор | Емкость банка | Историй | Шагов `Full-Bank` | Шагов `Depletion` | Транспорт `Full-Bank` (мс) | Транспорт `Depletion` (мс) | Треков/с `Full-Bank` | Треков/с `Depletion` | Замедление на хвосте (`x`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W1_PointSource_Parametric` | `parametric` | `25,000` | 300,000 | 24 | 5 | 350.92 | 7.13 | **3,395,273** | 1,438,274 | **2.36x** |
| `W1_PointSource_Direct` | `direct` | `25,000` | 300,000 | 28 | 24 | 356.63 | 16.36 | **4,045,747** | 1,670,742 | **2.42x** |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `25,000` | 150,000 | 18 | 19 | 448.17 | 52.84 | **1,270,129** | 1,160,430 | **1.09x** |
| `W2_NEMA_Tb161_Direct` | `direct` | `25,000` | 150,000 | 19 | 56 | 422.12 | 48.48 | **1,433,715** | 1,189,934 | **1.20x** |
| `W3_Heart_Tc99m_Parametric` | `parametric` | `25,000` | 150,000 | 27 | 24 | 656.60 | 65.64 | **1,290,122** | 1,174,488 | **1.10x** |
| `W3_Heart_Tc99m_Direct` | `direct` | `25,000` | 150,000 | 29 | 21 | 603.50 | 58.01 | **1,454,697** | 1,242,945 | **1.17x** |

### 3.4. Пофазные дельты Page Faults (`psutil.Process().memory_info()`) на стационарной фазе (`Full-Bank Phase`) и в `inject_poisson_sources_kernel`

| Сцена | Коллиматор | `Full` P2 Source PF (`Steady`) | `Full` P4 Geom PF (`Steady`) | `Full` P5 Woodcock PF (`Steady`) | `Full` P8 Phys PF (`Steady`) | `Full` P9 Comp PF (`Steady`) | `Full` P10 Data PF | `src.kernel` PF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W1_PointSource_Parametric` | `parametric` | **3** (`0`) | 0 (`0`) | 38 (`0`) | 119 (`117`) | 6,376 (`6,331`) | 29,257 | 3 |
| `W1_PointSource_Direct` | `direct` | **810** (`0`) | 0 (`0`) | 0 (`0`) | 663 (`659`) | 7,880 (`7,767`) | 11,442 | 810 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | **0** (`0`) | 0 (`0`) | 0 (`0`) | 1,471 (`1,424`) | 7,175 (`7,139`) | 13,500 | 0 |
| `W2_NEMA_Tb161_Direct` | `direct` | **758** (`0`) | 0 (`0`) | 0 (`0`) | 2,226 (`1,617`) | 9,878 (`9,312`) | 8,695 | 758 |
| `W3_Heart_Tc99m_Parametric` | `parametric` | **0** (`0`) | 0 (`0`) | 0 (`0`) | 280 (`276`) | 8,464 (`8,377`) | 5,761 | 0 |
| `W3_Heart_Tc99m_Direct` | `direct` | **0** (`0`) | 0 (`0`) | 0 (`0`) | 1 (`1`) | 8,070 (`8,057`) | 5,595 | 0 |

## 4. Алгоритмическая телеметрия ядер переноса (Geometry & Woodcock)

![Телеметрия счетчиков переноса](04_transport_telemetry_comparison.png)

| Сцена | Коллиматор | Историй | Лучей/ист. | Примитивов/луч | `_box_intersect` | `_hex_prism_intersect` | Шагов Вудкока/ист. | Холостых Вудкока (%) | Запросов LAC/ист. | `@cfunc`/ист. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W1_PointSource_Parametric` | `parametric` | 12,000 | 2.03 | 2.09 | 50,969 | 0 | 1.60 | **83.9%** | 2.84 | 1.57 |
| `W1_PointSource_Direct` | `direct` | 12,000 | 2.43 | 2.98 | 79,151 | 7,495 | 0.26 | **0.0%** | 1.65 | 0.00 |
| `W2_NEMA_Tb161_Parametric` | `parametric` | 12,000 | 3.38 | 3.91 | 158,278 | 0 | 7.99 | **72.4%** | 11.02 | 7.98 |
| `W2_NEMA_Tb161_Direct` | `direct` | 12,000 | 3.54 | 4.17 | 173,227 | 3,772 | 4.76 | **53.5%** | 7.78 | 4.58 |
| `W3_Heart_Tc99m_Parametric` | `parametric` | 12,000 | 5.02 | 3.81 | 229,633 | 0 | 13.54 | **78.4%** | 17.92 | 13.51 |
| `W3_Heart_Tc99m_Direct` | `direct` | 12,000 | 5.34 | 4.15 | 259,700 | 6,297 | 12.10 | **75.6%** | 16.57 | 11.85 |

## 5. Изолированные микробенчмарки горячих узлов (`M1..M7`)

![Микробенчмарки горячих узлов](05_micro_benchmarks_speedup.png)

| ID | Узел конвейера | Текущая реализация / База | Альтернатива / Сравнение | Текущее (нс/оп) | Альтернатива (нс/оп) | Отношение (`Speedup / Ratio`) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `M1a_LogIndexSingle` | Интерполяция LAC в MaterialBank (~54 узлов, одиночный запрос, 5 млн зап.) | `np.searchsorted O(log K) (~54 узлов)` | `2-ур. лог-индекс O(1) (512 корзин)` | 69.4 | 35.0 | **1.98x** |
| `M1b_LogIndexWoodcockPair` | Пара запросов Вудкока (мажоранта + воксель, общий log(E), ~54 узлов, 5 млн шагов) | `2x np.searchsorted + 2x log(E)` | `1x log(E) + 2x _locate_row (MaterialBank)` | 148.5 | 59.0 | **2.52x** |
| `M2_EmissionTableInit` | Инициализация таблицы эмиссии 3D-фантома 128x128x92 | `3D np.meshgrid + stack` | `Разреженный flatnonzero + unravel` | 21.1 | 4.7 | **4.45x** |
| `M3_VoxelPositionSampling` | Генерация 500 тыс. позиций частиц в воксельном фантоме | `rng.choice(origins, p=prob)` | `Vose's Alias O(1) + Direct SoA` | 160.2 | 20.3 | **7.89x** |
| `M4_SensitiveVolumeMapping` | Маппинг идентификаторов объемов в SensitiveVolumeHandler (200 тыс. событий) | `Python for-loop + dtype=object` | `Векторизованный целочисленный LUT` | 92.8 | 2.2 | **41.86x** |
| `M5_HistoryAssemblerFiltering` | Фильтрация историй по particle_ID в HistoryAssemblerHandler (450 тыс. взаимод.) | `intersect1d + 4x np.isin` | `Прямая булева индексация O(1)` | 65.6 | 2.2 | **29.93x** |
| `M6_GeometryPrimitives` | Аналитическое пересечение примитивов (5 млн лучей) | `_hex_prism_intersect (Voronoi 6-slab)` | `_box_intersect (AABB 3-slab)` | 23.2 | 3.1 | **7.42x** |
| `M7_TransportVsProcessKernel` | 1 шаг Raycast+Woodcock против 1 шага ComptonScattering (100 тыс. частиц) | `cast_path + _transport_kernel` | `_compton_kernel + rotate` | 306.6 | 442.7 | **0.69x** |

## 6. Масштабируемость параллельного `Orchestrator` и конкуренция за HDF5

![Масштабируемость Orchestrator](06_orchestrator_scaling.png)

| Коллиматор | `pool_size` | Задач | Режим файлов HDF5 | Время `Wall-Time` (с) | Задач/с | Ускорение (`Speedup`) | Параллельная эффективность (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `parametric` | 1 | 4 | `per_task_file` | 16.884 | 0.24 | **1.00x** | 100.0% |
| `parametric` | 2 | 4 | `per_task_file` | 11.530 | 0.35 | **1.46x** | 73.2% |
| `parametric` | 4 | 4 | `per_task_file` | 7.920 | 0.51 | **2.13x** | 53.3% |
| `parametric` | 4 | 4 | `shared_single_file` | 7.918 | 0.51 | **2.13x** | 53.3% |
| `direct` | 1 | 4 | `per_task_file` | 16.368 | 0.24 | **1.00x** | 100.0% |
| `direct` | 2 | 4 | `per_task_file` | 11.207 | 0.36 | **1.46x** | 73.0% |
| `direct` | 4 | 4 | `per_task_file` | 7.926 | 0.50 | **2.07x** | 51.6% |
| `direct` | 4 | 4 | `shared_single_file` | 8.079 | 0.50 | **2.03x** | 50.7% |

## 7. Исследование размера батча частиц (`ParticleBank` capacity / Batch Size Sweep, 6,000,000 историй)

![Масштабируемость от размера батча частиц](07_batch_size_scaling.png)

### 7.1. Сравнение стационарной фазы полного банка (`Full-Bank Sustained Phase`) и фазы опустошения (`Tail Depletion Phase`)

| Сцена | Коллиматор | `batch_size` | Историй | Шагов (`Full / Depl`) | Время `Full-Bank` (с) | Время `Depletion` (с) | Доля хвоста (%) | Скорость `Full-Bank` (ист./с) | Скорость сквозная (ист./с) | Треков/с (`Full / Depl`) | Замедление на хвосте (`x`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W1_PointSource_Parametric` | `parametric` | `2,500` | 6,000,000 | 4882 / 5 | 9.115 | 0.002 | 0.0% | **658,045** | 656,987 | 2,380,403 / 1,545,748 | **1.54x** |
| `W1_PointSource_Parametric` | `parametric` | `5,000` | 6,000,000 | 2440 / 5 | 7.919 | 0.006 | 0.1% | **757,035** | 756,280 | 2,826,119 / 1,927,285 | **1.47x** |
| `W1_PointSource_Parametric` | `parametric` | `15,000` | 6,000,000 | 813 / 5 | 7.570 | 0.008 | 0.1% | **791,259** | 791,375 | 3,106,285 / 2,101,539 | **1.48x** |
| `W1_PointSource_Parametric` | `parametric` | `30,000` | 6,000,000 | 406 / 9 | 7.154 | 0.016 | 0.2% | **835,831** | 836,555 | 3,312,100 / 2,289,813 | **1.45x** |
| `W1_PointSource_Parametric` | `parametric` | `60,000` | 6,000,000 | 202 / 8 | 7.048 | 0.047 | 0.7% | **842,976** | 845,457 | 3,403,696 / 2,911,387 | **1.17x** |
| `W1_PointSource_Parametric` | `parametric` | `120,000` | 6,000,000 | 101 / 13 | 7.032 | 0.045 | 0.6% | **842,739** | 847,716 | 3,389,941 / 2,242,020 | **1.51x** |
| `W1_PointSource_Parametric` | `parametric` | `250,000` | 6,000,000 | 48 / 9 | 7.071 | 0.114 | 1.6% | **827,348** | 834,884 | 3,429,117 / 2,558,461 | **1.34x** |
| `W1_PointSource_Parametric` | `parametric` | `500,000` | 6,000,000 | 24 / 9 | 7.062 | 0.116 | 1.6% | **826,253** | 835,848 | 3,460,013 / 2,212,328 | **1.56x** |
| `W1_PointSource_Direct` | `direct` | `2,500` | 6,000,000 | 5814 / 19 | 8.986 | 0.004 | 0.0% | **667,562** | 666,154 | 2,813,465 / 674,310 | **4.17x** |
| `W1_PointSource_Direct` | `direct` | `5,000` | 6,000,000 | 2907 / 15 | 8.041 | 0.007 | 0.1% | **745,673** | 744,719 | 3,329,179 / 1,364,986 | **2.44x** |
| `W1_PointSource_Direct` | `direct` | `15,000` | 6,000,000 | 968 / 20 | 7.233 | 0.013 | 0.2% | **827,943** | 827,594 | 3,896,400 / 1,982,358 | **1.97x** |
| `W1_PointSource_Direct` | `direct` | `30,000` | 6,000,000 | 483 / 22 | 6.816 | 0.029 | 0.4% | **876,658** | 876,297 | 4,219,070 / 1,959,081 | **2.15x** |
| `W1_PointSource_Direct` | `direct` | `60,000` | 6,000,000 | 241 / 32 | 6.971 | 0.040 | 0.6% | **854,249** | 855,619 | 4,179,542 / 2,466,871 | **1.69x** |
| `W1_PointSource_Direct` | `direct` | `120,000` | 6,000,000 | 120 / 22 | 6.726 | 0.067 | 1.0% | **880,138** | 883,109 | 4,302,567 / 2,345,916 | **1.83x** |
| `W1_PointSource_Direct` | `direct` | `250,000` | 6,000,000 | 57 / 27 | 6.973 | 0.139 | 2.0% | **837,061** | 843,591 | 4,195,317 / 2,256,601 | **1.86x** |
| `W1_PointSource_Direct` | `direct` | `500,000` | 6,000,000 | 28 / 26 | 6.685 | 0.248 | 3.6% | **851,203** | 865,354 | 4,409,262 / 2,283,264 | **1.93x** |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `2,500` | 6,000,000 | 8179 / 15 | 22.833 | 0.009 | 0.0% | **262,691** | 262,339 | 1,104,152 / 647,321 | **1.71x** |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `5,000` | 6,000,000 | 4088 / 16 | 21.315 | 0.015 | 0.1% | **281,270** | 281,059 | 1,178,929 / 970,978 | **1.21x** |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `15,000` | 6,000,000 | 1361 / 16 | 20.109 | 0.028 | 0.1% | **297,778** | 297,830 | 1,264,074 / 1,214,901 | **1.04x** |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `30,000` | 6,000,000 | 679 / 19 | 19.215 | 0.073 | 0.4% | **310,732** | 310,986 | 1,314,470 / 1,236,872 | **1.06x** |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `60,000` | 6,000,000 | 338 / 19 | 19.144 | 0.121 | 0.6% | **310,473** | 311,379 | 1,316,934 / 1,411,378 | **0.93x** |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `120,000` | 6,000,000 | 168 / 19 | 18.797 | 0.217 | 1.1% | **313,760** | 315,509 | 1,337,613 / 1,370,165 | **0.98x** |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `250,000` | 6,000,000 | 79 / 19 | 18.243 | 0.521 | 2.8% | **315,446** | 319,748 | 1,358,845 / 1,455,026 | **0.93x** |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `500,000` | 6,000,000 | 39 / 19 | 18.073 | 0.791 | 4.2% | **312,188** | 318,059 | 1,363,467 / 1,197,392 | **1.14x** |
| `W2_NEMA_Tb161_Direct` | `direct` | `2,500` | 6,000,000 | 8524 / 24 | 23.035 | 0.009 | 0.0% | **260,365** | 260,005 | 1,151,657 / 857,981 | **1.34x** |
| `W2_NEMA_Tb161_Direct` | `direct` | `5,000` | 6,000,000 | 4262 / 48 | 19.516 | 0.015 | 0.1% | **307,200** | 306,945 | 1,369,693 / 934,951 | **1.46x** |
| `W2_NEMA_Tb161_Direct` | `direct` | `15,000` | 6,000,000 | 1419 / 58 | 18.376 | 0.034 | 0.2% | **325,752** | 325,769 | 1,465,200 / 1,242,814 | **1.18x** |
| `W2_NEMA_Tb161_Direct` | `direct` | `30,000` | 6,000,000 | 708 / 49 | 17.973 | 0.053 | 0.3% | **332,425** | 332,757 | 1,485,754 / 1,420,378 | **1.05x** |
| `W2_NEMA_Tb161_Direct` | `direct` | `60,000` | 6,000,000 | 353 / 60 | 17.799 | 0.098 | 0.5% | **334,333** | 335,189 | 1,502,612 / 1,497,934 | **1.00x** |
| `W2_NEMA_Tb161_Direct` | `direct` | `120,000` | 6,000,000 | 175 / 54 | 17.440 | 0.218 | 1.2% | **337,910** | 339,739 | 1,520,592 / 1,492,907 | **1.02x** |
| `W2_NEMA_Tb161_Direct` | `direct` | `250,000` | 6,000,000 | 83 / 75 | 17.405 | 0.376 | 2.1% | **333,082** | 337,412 | 1,515,782 / 1,578,109 | **0.96x** |
| `W2_NEMA_Tb161_Direct` | `direct` | `500,000` | 6,000,000 | 40 / 72 | 19.155 | 1.208 | 5.9% | **289,425** | 294,625 | 1,335,846 / 1,158,182 | **1.15x** |

### 7.2. Пофазная структура времени в стационарном режиме полного банка (`Full-Bank Sustained Phase`)

| Сцена | Коллиматор | `batch_size` | Скорость `Full-Bank` (ист./с) | `Full` Source (%) | `Full` Geometry (%) | `Full` Woodcock (%) | `Full` Processes (%) | `Full` Compaction+Esc (%) | Заполнение банка общ. / в `Depletion` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W1_PointSource_Parametric` | `parametric` | `2,500` | **658,045** | 43.7% | 5.0% | 14.5% | 23.4% | 13.4% | 99.9% / 22.6% |
| `W1_PointSource_Parametric` | `parametric` | `5,000` | **757,035** | 45.5% | 5.6% | 14.4% | 20.8% | 13.7% | 99.9% / 29.9% |
| `W1_PointSource_Parametric` | `parametric` | `15,000` | **791,259** | 48.1% | 5.8% | 13.8% | 18.7% | 13.5% | 99.5% / 17.0% |
| `W1_PointSource_Parametric` | `parametric` | `30,000` | **835,831** | 48.6% | 6.0% | 14.1% | 17.5% | 13.8% | 98.1% / 10.1% |
| `W1_PointSource_Parametric` | `parametric` | `60,000` | **842,976** | 49.5% | 6.0% | 13.8% | 17.0% | 13.7% | 96.9% / 18.4% |
| `W1_PointSource_Parametric` | `parametric` | `120,000` | **842,739** | 49.2% | 5.9% | 14.0% | 16.9% | 14.0% | 89.2% / 5.6% |
| `W1_PointSource_Parametric` | `parametric` | `250,000` | **827,348** | 50.5% | 5.6% | 13.8% | 16.3% | 13.8% | 85.7% / 9.2% |
| `W1_PointSource_Parametric` | `parametric` | `500,000` | **826,253** | 50.9% | 5.3% | 13.7% | 16.1% | 14.0% | 74.0% / 4.6% |
| `W1_PointSource_Direct` | `direct` | `2,500` | **667,562** | 42.5% | 8.4% | 10.0% | 25.4% | 13.7% | 99.7% / 6.2% |
| `W1_PointSource_Direct` | `direct` | `5,000` | **745,673** | 45.7% | 9.2% | 9.2% | 21.9% | 14.1% | 99.5% / 10.7% |
| `W1_PointSource_Direct` | `direct` | `15,000` | **827,943** | 48.5% | 9.9% | 8.3% | 19.0% | 14.3% | 98.1% / 7.4% |
| `W1_PointSource_Direct` | `direct` | `30,000` | **876,658** | 49.6% | 10.2% | 8.0% | 17.9% | 14.3% | 96.0% / 7.3% |
| `W1_PointSource_Direct` | `direct` | `60,000` | **854,249** | 50.4% | 10.0% | 8.0% | 17.3% | 14.2% | 88.8% / 4.4% |
| `W1_PointSource_Direct` | `direct` | `120,000` | **880,138** | 50.2% | 10.2% | 7.8% | 17.1% | 14.6% | 85.4% / 5.4% |
| `W1_PointSource_Direct` | `direct` | `250,000` | **837,061** | 51.3% | 10.1% | 8.0% | 16.1% | 14.5% | 69.2% / 4.3% |
| `W1_PointSource_Direct` | `direct` | `500,000` | **851,203** | 52.5% | 9.8% | 7.8% | 15.5% | 14.3% | 53.9% / 4.2% |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `2,500` | **262,691** | 18.9% | 4.6% | 28.0% | 40.4% | 8.1% | 99.8% / 14.3% |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `5,000` | **281,270** | 18.7% | 4.8% | 28.8% | 39.8% | 7.9% | 99.7% / 16.8% |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `15,000` | **297,778** | 19.7% | 5.0% | 28.6% | 38.9% | 7.9% | 99.0% / 13.8% |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `30,000` | **310,732** | 19.4% | 5.0% | 29.0% | 38.8% | 7.9% | 97.7% / 14.6% |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `60,000` | **310,473** | 19.6% | 5.0% | 28.5% | 38.7% | 8.2% | 95.4% / 13.9% |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `120,000` | **313,760** | 19.8% | 5.1% | 27.9% | 39.2% | 8.1% | 91.1% / 12.4% |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `250,000` | **315,446** | 20.3% | 5.1% | 27.2% | 39.0% | 8.3% | 83.5% / 14.7% |
| `W2_NEMA_Tb161_Parametric` | `parametric` | `500,000` | **312,188** | 20.9% | 5.2% | 27.1% | 38.8% | 8.1% | 70.5% / 9.9% |
| `W2_NEMA_Tb161_Direct` | `direct` | `2,500` | **260,365** | 19.7% | 5.7% | 23.5% | 42.5% | 8.7% | 99.8% / 11.9% |
| `W2_NEMA_Tb161_Direct` | `direct` | `5,000` | **307,200** | 20.3% | 6.1% | 23.3% | 42.1% | 8.2% | 98.9% / 5.4% |
| `W2_NEMA_Tb161_Direct` | `direct` | `15,000` | **325,752** | 20.9% | 6.2% | 23.3% | 41.2% | 8.4% | 96.3% / 4.6% |
| `W2_NEMA_Tb161_Direct` | `direct` | `30,000` | **332,425** | 20.5% | 6.2% | 23.8% | 41.1% | 8.5% | 93.8% / 4.9% |
| `W2_NEMA_Tb161_Direct` | `direct` | `60,000` | **334,333** | 20.8% | 6.2% | 24.0% | 40.7% | 8.3% | 86.0% / 3.9% |
| `W2_NEMA_Tb161_Direct` | `direct` | `120,000` | **337,910** | 20.8% | 6.3% | 23.1% | 41.0% | 8.7% | 77.5% / 4.7% |
| `W2_NEMA_Tb161_Direct` | `direct` | `250,000` | **333,082** | 21.3% | 6.3% | 22.3% | 41.3% | 8.8% | 54.0% / 3.0% |
| `W2_NEMA_Tb161_Direct` | `direct` | `500,000` | **289,425** | 21.8% | 6.0% | 22.2% | 41.5% | 8.4% | 38.1% / 3.7% |

---

## 8. Главные аналитические выводы и приоритизированная матрица оптимизаций

### 8.1. Эффект архитектурных и физических оптимизаций ядра (`Warm Steady-State`)

* **Холодный старт (`Cold Compile`) и параллельный `Orchestrator`:** компиляция замыканий `ParticlePropagator` (включая ядра атомной релаксации `EPDL2017`/`EADL` и `finalize_step_kernel`) составляет **`2.55 с`**, а пакет из 4 задач в `Orchestrator` (Раздел 6) ускоряется с **`16.37–16.88 с`** (`pool_size = 1`) до **`7.92–7.93 с`** (`pool_size = 4`, **`2.07x–2.13x`**). Запись всех воркеров в единый `shared_single_file` (**`7.92–8.08 с`**) практически не уступает `per_task_file` благодаря пакетной агрегации чанков в `DatasetWriteBuffer`.
* **Компактная сетка NIST XCOM с краями поглощения, `WoodcockMajorantBank` и $\mathcal{O}(1)$ лог-индекс (`M1a`, `M1b`):** двухуровневый логарифмический индекс `energy_bin_map` ($512$ корзин) ускоряет одиночный запрос сечения в **`1.98x` раза** (`35.0 нс` против `69.4 нс`), а спаренный запрос Вудкока (`1x log(E) + 2x _locate_row`) — в **`2.52x` раза** (`59.0 нс` против `148.5 нс`).
* **Zero-Allocation инжекция композиционных источников (`inject_poisson_sources_kernel`, `M2`, `M3`) и финализация шага (`finalize_step_kernel`):** выборка по таблицам алиасов Воза (`Vose's Alias` $\mathcal{O}(1)$, **`20.3 нс/оп`, ускорение `7.89x`**) удерживает **`Steady Page Faults = 0`** на фазах `P2 Source`, `P4 Geometry` и `P5 Woodcock` во всех 6 сценах `W1–W3` (Раздел 3.4), а доля фазы `P9` (`finalize_step_kernel`) сократилась до **`1.5%–4.1%`** полного времени цикла.
* **Векторизованные и `@njit`-обработчики данных (`DataHandlers`, Раздел 2):** в `DoseMapHandler` (`H6_DoseMap`) переход на `@njit`-аккумуляцию свёл CPU-время хэндлера к `< 1–4 мс` (общий оверхед с записью HDF5 всего **`+2.6%..+10.6%`** на `W2_NEMA_Tb161`), а целочисленный LUT в `SensitiveVolumeHandler` (`M4`) даёт ускорение **`41.86x`**.

### 8.2. Двухфазная динамика банка частиц (`Full-Bank Sustained Phase` vs `Tail Depletion Phase`) на выборке 6,000,000 историй

* **Инвариантность генерации источника к размеру батча в воксельных фантомах (Раздел 7):** благодаря $\mathcal{O}(1)$ выборке по таблицам Воза и кэшированию экспонент распада между каналами в `_select_thinning_channel`, во всем диапазоне `batch_size` от `2,500` до `500,000` доля `Full Source (%)` на 21-линейном спектре $^{161}\text{Tb}$ в `W2_NEMA_Tb161` остается стабильной (**`18.7%–21.8%`**).
* **Оптимальный диапазон `batch_size` (`60,000 – 120,000`):** максимизирует сквозную производительность как для точечного источника `W1_PointSource` (**`847.7–883.1 тыс. ист./с`** и **`3.39–4.30 млн треков/с`** при `batch_size = 120,000`), так и для воксельного фантома `W2_NEMA_Tb161` с полным каскадом атомной релаксации (**`315.5 тыс. ист./с`** в `Parametric` и **`339.7 тыс. ист./с`** в `Direct`, до **`1.52 млн треков/с`** при `batch_size = 120,000`), удерживая долю хвостовой фазы `Tail Depletion Phase` в пределах `0.6%–1.2%`.

### 8.3. Приоритизированная матрица оптимизаций (Roadmap)

| Статус / Приоритет | Узел / Модуль | Описание | Реализация / Следующий шаг | Эффект (`Speedup`) |
| :---: | :--- | :--- | :--- | :---: |
| **Выполнено** | `core/materials/`, `core/physics/` (`M1a`, `M1b`) | Компактная сетка NIST XCOM с дуплетами краев поглощения, 2-уровневый лог-индекс `energy_bin_map`, `WoodcockMajorantBank` и DFS-каскад `EPDL2017`/`EADL` | Внедрено в `AttenuationDatabase`, `MaterialBank`, `PhysicsCompiler`, `processes_kernels.py` | **`1.98x–2.52x`** на запросах LAC |
| **Выполнено** | `core/source/`, `core/transport/` (`M2`, `M3`) | Композиционные источники `SpatialDistribution`, таблицы Воза, `SecondarySource` LIFO и единое ядро `finalize_step_kernel` | Внедрено в `sources.py`, `source_kernels.py`, `secondary_source.py`, `transport_kernels.py` | **`7.89x`** выборка вокселя, **`0` Steady PF** в `P2/P4/P5` |
| **Выполнено** | `core/data/` (`M4`, `M5`) | Векторизованный LUT `SensitiveVolumeHandler`, `@njit`-ядро `DoseMapHandler`, `DatasetWriteBuffer` и семейная генеалогия `HistoryAssemblerHandler` | Внедрено в `data_handlers.py`, `dose_map_handler.py`, `dataset_write_buffer.py` | **`41.9x`** и **`29.9x`** на фильтрации чанков |
| **P1 (Next)** | [`core/data/data_handlers.py`](../../../core/data/data_handlers.py), [`docs/architecture_backlog.md` (п. 35)](../../../docs/architecture_backlog.md) | Поштучная сборка семейных деревьев `_FamilyTree` через Python `dict` (`_pid_to_tree`) в `HistoryAssemblerHandler` занимает `~15%–20%` сквозного однопоточного времени (Раздел 1.3) | Заменить объектный граф `_FamilyTree` и `_pid_to_tree` на плоский Data-Oriented реестр Union-Find корней семей в `@njit` | Сокращение CPU-фазы `HistoryAssemblerHandler` до **`< 5–8 мс`** (**`8x–15x`**) |
| **P2 (Next)** | [`core/source/source_kernels.py`](../../../core/source/source_kernels.py) | В `W1_PointSource` прореживание Льюиса–Шедлера при $\lambda = 0$ и матричное преобразование локального нуля занимают `~49%–50%` шага `Full-Bank` (Раздел 7.2) | Выделить быстрый путь в `inject_poisson_sources_kernel` для стационарного одноканального источника ($\lambda = 0$, `PointDistribution`) | Сокращение `P2_Source` на `PointSource` в **`2.0x–2.5x` раза** |
| **P3 (Next)** | [`core/physics/processes_kernels.py`](../../../core/physics/processes_kernels.py), [`core/transport/transport_kernels.py`](../../../core/transport/transport_kernels.py) | Компиляция замыканий `ParticlePropagator` при холодном старте процесса (`2.55 с`) | Кэширование фабрик `@njit`-замыканий по `process_id` и `tuple(process_ids)` | **`2.55 с -> < 5 мс`** на холодный старт воркера |
