# Инференс: GPU-окружение, проверка данных, API, замер скорости, закрытая выборка

Задачи Артёма в Jira: NAUC-11 (окружение и данные), NAUC-12 (API и скорость), NAUC-20 (1000 закрытых вариантов).

## 1. Окружение `.venv-cuda`

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_cuda.ps1            # сборка PyTorch выбирается по драйверу
powershell -ExecutionPolicy Bypass -File scripts\setup_cuda.ps1 -Cuda cu126
```

Какую сборку PyTorch брать, решает драйвер (`nvidia-smi`):

| Машина | Драйвер | Сборка |
| --- | --- | --- |
| RTX 4060, драйвер 551.61 (CUDA 12.4) | < 570 | `cu126` — `cu128` на этом драйвере не запустится |
| RTX 5060 Laptop (Blackwell, sm_120), драйвер 610.74 (CUDA 13.3) | ≥ 570 | только `cu128` и новее |

Проверено на RTX 5060 Laptop: Python 3.13, torch 2.11.0+cu128, `torch.cuda.is_available() == True`.

## 2. Проверка загрузки .s2p (`src/checkdata.py`)

```powershell
.venv-cuda\Scripts\python -m src.checkdata --raw путь\к\s2p --cache data\cache    # реальный набор
.venv-cuda\Scripts\python -m src.checkdata --fake 300                            # без реальных данных
```

Собирает кэш через `src.data.build_cache` и сверяет его с повторным чтением файлов функцией организатора
`case01_reference.read_sample`. Проверяется:

- все файлы читаются, ошибки собираются по всем файлам;
- 17 параметров берутся **по именам** из строки `! Parameters = {…}`, порядок полей в заголовке не важен;
- порядок портов: в кэш идут S11 = `s[:,0,0]`, S21 = `s[:,1,0]`, S22 = `s[:,1,1]`. В режиме `--fake` S12 намеренно
  отличается от S21 на 1e-8, чтобы ловить перепутанные индексы;
- сетка: 2001 точка, совпадает с сеткой приложения и одинакова во всех файлах; файлы в Hz и GHz читаются одинаково;
- в кэше нет NaN/Inf, все наборы геометрии разные, все размеры в пределах база ±0,05 мм;
- `splits.json` воспроизводится из seed.

Отчёт пишется в `data/cache/check_report.json`.

## 3. Обучение 5 фолдов на GPU одной командой

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train_cm_5folds.ps1                          # реальные данные, 150 эпох
powershell -ExecutionPolicy Bypass -File scripts\train_cm_5folds.ps1 -Name cm60 -Epochs 60
powershell -ExecutionPolicy Bypass -File scripts\train_cm_5folds.ps1 -Synthetic 2000 -Epochs 20 -Name syn_cm   # проверка конвейера
```

Скрипт обучает `cm_residual` на всех фолдах, потом запускает `evaluate --ensemble` и `src.bench`.
Лог: `logs\<Name>.log`, итог — `runs\<Name>\`, `reports\<Name>\`.

Все фолды идут **в одном процессе**. `train.py` записывает `oof_preds.npy`, `test_preds.npy` и `summary.json`
по фолдам текущего запуска. Если запускать фолды отдельными процессами с одним `--name`, эти файлы перезапишет
последний фолд, и ансамбль в `evaluate.py` посчитается неверно.

## 4. Сервис прогноза (`src/service.py`)

```powershell
$env:NAUC_RUNS = "runs\cm"                 # или $env:NAUC_ENSEMBLE = "reports\cm\ensemble.json"
$env:NAUC_DEVICE = "cuda"                  # auto | cpu | cuda
.venv-cuda\Scripts\python -m uvicorn src.service:app --host 127.0.0.1 --port 8000
```

Документация Swagger доступна на `http://127.0.0.1:8000/docs`.

| Метод | Путь | Что делает |
| --- | --- | --- |
| GET | `/health` | модель загружена, устройство, число моделей, коммит |
| GET | `/info` | имена и порядок 17 параметров, база, допуск, сетка частот, формат ответа |
| POST | `/predict` | JSON с S11, S21, S12, S22 на 2001 точке (`format: "ri"` — Re/Im, `"db"` — дБ и фаза) |
| POST | `/predict/s2p` | Touchstone .s2p для 1 варианта или .zip для нескольких |

Вход: 1…1000 вариантов (`NAUC_MAX_BATCH`), размеры в мм. Каждый размер должен быть в пределах база ±0,05 мм,
иначе сервис вернёт 422 с именами параметров вне диапазона.

```powershell
# по порядку PARAMETER_NAMES
curl.exe -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" `
  -d '{\"x_mm\": [[15.1984,16.8424,17.1034,17.2674,17.1291,17.5979,8.82,5.60,5.20,5.08,4.93,4.62,4.80,4.44,6.58,3.66,3.97]], \"include_freq\": false}'
```

```python
import httpx
names = httpx.get('http://127.0.0.1:8000/info').json()['parameter_names']
params = dict(zip(names, [15.1984, 16.8424, 17.1034, 17.2674, 17.1291, 17.5979,
                          8.82, 5.60, 5.20, 5.08, 4.93, 4.62, 4.80, 4.44, 6.58, 3.66, 3.97]))
r = httpx.post('http://127.0.0.1:8000/predict', json={'params': [params], 'format': 'db'}).json()
s21_db = r['results'][0]['S21']['db']               # 2001 значение
open('pred.s2p', 'wb').write(httpx.post('http://127.0.0.1:8000/predict/s2p', json={'params': [params]}).content)
```

Ответ `/predict`: `n`, `elapsed_ms` (время прогноза без HTTP), `device`, `parameter_names`, `x_mm`, `f_hz` (Гц),
`results[i].S11|S21|S12|S22.{re,im}`. S12 = S21. Файл `.s2p` записан в формате набора (`# GHz S RI R 50.0`)
и читается `case01_reference.read_sample`.

## 5. Замер скорости (`src/bench.py`)

```powershell
.venv-cuda\Scripts\python -m src.bench --run runs\cm --devices cpu cuda --batch 1000 --out reports\cm\bench.json
```

Методика (раздел 4.3 приложения):
- замеряется путь от 17 размеров в мм до готового complex S (N, 2001, 2, 2): нормировка, все фолды предиктора
  и сборка S;
- один вариант — медиана и p95 по 200 повторам после 20 прогревочных;
- пакет из 1000 — медиана по 5 повторам после прогрева;
- на GPU перед остановкой таймера вызывается `torch.cuda.synchronize()`;
- загрузка модели в замер не входит и указана отдельно (`model_load_seconds`);
- сравнение — с 5 минутами на один электродинамический расчёт (i9-14900KF, данные куратора). 1000 вариантов в
  симуляторе ≈ 83 часа.

Результаты пишутся в `bench.json` и `bench.md` (таблица для слайда).

**Замер на ноутбуке Артёма** (09.12): `cm_residual`, ансамбль 5 фолдов, все 5 моделей в каждом вызове.
Модель обучена на синтетике (2000 вариантов, 20 эпох). Время прогноза от весов не зависит — только от архитектуры;
на реальных весах с тем же `--width/--depth/--residual-rank` оно будет таким же. Ноутбук: Intel Core i7-14650HX
(16 потоков torch), RTX 5060 Laptop 8 ГБ, torch 2.11.0+cu128, Python 3.13.

| Устройство | Загрузка модели, с | 1 вариант, мс (медиана / p95) | Пакет 1000, с | мс/вариант в пакете | Ускорение, 1 вариант | Ускорение, пакет |
|---|---|---|---|---|---|---|
| CPU i7-14650HX | 0,08 | 23,8 / 34,2 | 11,9 | 11,9 | ×12 600 | ×25 200 |
| GPU RTX 5060 Laptop | 0,20 | 14,6 / 18,3 | 0,92 | 0,92 | ×20 600 | ×327 000 |

1000 вариантов: ~83 часа в симуляторе против ~1 с на GPU. Пик памяти GPU на пакете 1000 — 1,3 ГБ (пакеты по 256
внутри `Predictor`). Через HTTP (`/predict`, 1 вариант, GPU) — ~31 мс вместе с сериализацией 2001×4 комплексных
значений в JSON.

Обещание «< 1 мс» из README к этой модели **не относится**. Один фолд `cm_residual` (без ансамбля): 1 вариант —
3,0 мс на GPU и 3,9 мс на CPU, пакет 1000 — 0,30 с на GPU и 2,65 с на CPU. Время уходит на обращение 2001
комплексной матрицы 12×12. Ансамбль из 5 фолдов — ~15 мс. Если на слайде нужна цифра < 1 мс, её даёт только
пакетный режим: 0,3 мс на вариант для одного фолда, 0,9 мс для ансамбля.

## 6. Закрытая выборка организатора (`src/closed_set.py`)

```powershell
.venv-cuda\Scripts\python -m src.closed_set --ensemble reports\cm\ensemble.json `
    --geometry closed_geometry.csv --freq closed_freq.txt --expected-n 1000 --out submission --write-s2p
```

**Вход геометрии.** Принимаются:
- CSV/TSV/TXT — если в заголовке есть имена параметров, столбцы берутся по именам, а лишние столбцы
  (например, `id`) игнорируются;
- `.npy` и `.json`;
- папка `.s2p` — геометрия берётся из строки `Parameters`.

**Сетка частот.** `.npy`, `.csv` или `.txt`; единицы определяются автоматически (значения < 1e6 считаются ГГц)
или задаются `--freq-unit`.

**Проверки перед выдачей.** Если не прошла хотя бы одна, `preds.npy` не создаётся и код выхода равен 1.
- геометрия (N, 17), без NaN/Inf, число вариантов = `--expected-n`, id уникальны;
- **порядок параметров:** среднее каждого столбца лежит в пределах базы ±0,05 мм. Базы параметров различаются
  на миллиметры, поэтому перепутанные столбцы ловятся сразу;
- все размеры в пределах база ±0,05 мм. Флаг `--allow-out-of-range` разрешает экстраполяцию;
- сетка частот совпадает с сеткой приложения (допуск 1 Гц) и с сеткой в чекпоинтах;
- все N вариантов посчитаны. Варианты с NaN/Inf пересчитываются на CPU; если не помогло — ответ не выдаётся;
- ответ имеет форму (N, 2001, 2, 2) complex128, без NaN/Inf, S12 = S21. Повторный прогноз совпадает,
  `preds.npy` перечитывается после записи, `.s2p` читаются `read_sample`.

Пассивность и |S| < 1,5 проверяются только как предупреждения: конечный, но неточный ответ лучше несданного.

**Выход** (`submission\`):
- `preds.npy` — (N, 2001, 2, 2) complex128. `s[n,k,0,0]` = S11, `s[n,k,1,0]` = S21, `s[n,k,0,1]` = S12 = S21,
  `s[n,k,1,1]` = S22. Порядок вариантов совпадает с порядком входа;
- `preds.npz` — `s`, `f_hz` (Гц), `x_mm`, `ids`;
- `s2p\<id>.s2p` — с флагом `--write-s2p`;
- `report.json` — все проверки, `n_ok`/`n_input`, время, устройство, версии, коммит и тег, SHA-256 ответа
  и каждого чекпоинта.

**Репетиция на своём внутреннем тесте** (столбцы перемешаны, есть `id`, частоты в ГГц — как может прийти
от организатора):

```powershell
.venv-cuda\Scripts\python -m src.closed_set make-dry-run --cache data\cache --out dryrun
.venv-cuda\Scripts\python -m src.closed_set --ensemble reports\cm\ensemble.json --geometry dryrun\geometry.csv `
    --freq dryrun\freq_ghz.txt --truth dryrun\truth.npz --out dryrun\submission
```

**Фиксация версии перед сдачей** (Д2, 14:00):

```powershell
git commit -am "Финальная модель для закрытой проверки"
git tag -a closed-v1 -m "Код и веса для закрытой выборки; SHA-256 весов в submission\report.json"
git push origin closed-v1
```

Архив весов `runs\cm\` (`config.json`, `fold*/model.pt`) прикладывается к GitHub Release с тегом `closed-v1`
(см. docs/MODEL.md, раздел 7). Если код не помечен тегом или в рабочей копии есть незакоммиченные изменения,
`report.json` это фиксирует, а скрипт выводит предупреждение.

## 7. Тесты

```powershell
.venv-cuda\Scripts\python -m pytest tests -q
```

14 тестов на маленькой модели (SVD + Ridge на синтетике, несколько секунд):
- API: ответы совпадают с `Predictor`, параметры по именам в любом порядке, ошибки 422, .s2p и .zip;
- закрытая выборка: форматы входа дают одинаковую геометрию, весь сценарий от CSV до `preds.npy` и `.s2p`,
  отказ при размерах вне диапазона, перевёрнутой сетке, перепутанных столбцах и неверном N;
- `checkdata` на сгенерированных .s2p.
