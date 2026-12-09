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

## 4. API «Лаборатории фильтра» (`src/service.py`)

Реализует контракт из [docs/INTERFACE.md](INTERFACE.md), раздел «API».

```powershell
$env:NAUC_ENSEMBLE = "reports\cm\ensemble.json"   # или $env:NAUC_RUNS = "runs\cm"
$env:NAUC_DEVICE = "cuda"                          # auto | cpu | cuda
$env:NAUC_CACHE = "data\cache"                     # нужен только экрану «Сверка» (/api/samples)
.venv-cuda\Scripts\python -m uvicorn src.service:app --host 127.0.0.1 --port 8000
```

Swagger: `http://127.0.0.1:8000/docs`. Размеры — в мм в порядке `PARAMETER_NAMES`, комплексные значения — пары `[re, im]`.

| Метод | Путь | Запрос | Ответ | Статус |
| --- | --- | --- | --- | --- |
| GET | `/api/meta` | — | `params` (name, base, min, max), `f_hz`, `model`, `device`, `gpu`, `metrics` (тест из `summary.json`) | готово |
| POST | `/api/predict` | `{"x": [17] или [[17]…], "spread": true}` | `s11`, `s21`, `s22` (N×2001×2), `spread_db` (N×3×2001), `ms`, `out_of_range` (N), `out_of_range_params` | готово |
| POST | `/api/predict.s2p` | `{"x": [17]}` | файл .s2p (формат набора, читается `read_sample`) | готово |
| GET | `/api/samples/{i}`, `/best`, `/median`, `/worst` | — | `x`, `s_true`, `s_pred`, `r2`, `magnitude_mae`, `sq_err`, `rank`, `sample_id`, `file` | готово, нужен `NAUC_CACHE` |
| POST | `/api/compare` | multipart: `file` = .s2p, опционально `x` (JSON) | `s_true`, `s_pred`, `error` (\|Δ\|S\|\|), `error_db`, метрики | готово |
| POST | `/api/sensitivity` | `{"x": [17]}` | `matrix` 17×2001: ∂\|S21\|дБ/∂размер, дБ/мм | готово (центральная разность, шаг 2 мкм) |
| POST | `/api/coupling` | `{"x": [17]}` | `M` 12×12, `R1`, `R2`, `f0_ghz`, `fbw` | готово для `cm_residual` |
| POST | `/api/tolerance` | `{"x0", "delta_mm", "n", "mask"}` | — | 501: ждёт модельную часть NAUC-23 (Миша) |
| POST | `/api/inverse` | `{"target", "mode", "starts"}` | — | 501: ждёт модельную часть NAUC-23 (Миша) |
| GET | `/health` | — | статус, устройство, число моделей, коммит | готово |

Решения, которые стоит знать фронтенду (Егор, NAUC-13):
- **Вне ±0,05 мм** прогноз выдаётся, но вариант помечается в `out_of_range`, а нарушающие размеры перечислены
  в `out_of_range_params`. Так требует экран «Конструктор» (предупреждение, а не блокировка). Ошибку 422 вызывают
  только неверная форма, NaN/Inf и пакет больше 1000. Закрытая выборка проверяет диапазон жёстко.
- **`spread_db`** — СКО \|S\| в дБ по моделям ансамбля (фолдам), порядок S11, S21, S22. Полоса на графике:
  `|S|дБ ± spread_db`.
- **`r2` в `/api/samples` и `/api/compare`** считается по 2001 частоте одного варианта. Официальный R² определён
  только по выборке, для одного варианта `case01_reference` возвращает `None`. R² всего теста отдаётся
  в `test_metrics`.
- **`/api/coupling`** возвращает матрицу одной модели ансамбля (с наибольшим весом). У разных фолдов могут
  отличаться знаки перекрёстных связей, поэтому их матрицы не усредняются.

```powershell
curl.exe -s -X POST http://127.0.0.1:8000/api/predict -H "Content-Type: application/json" `
  -d '{\"x\": [15.1984,16.8424,17.1034,17.2674,17.1291,17.5979,8.82,5.60,5.20,5.08,4.93,4.62,4.80,4.44,6.58,3.66,3.97], \"spread\": true}'
```

```python
import httpx, numpy as np
api = 'http://127.0.0.1:8000/api'
meta = httpx.get(f'{api}/meta').json()
x = [p['base'] for p in meta['params']]
r = httpx.post(f'{api}/predict', json={'x': x, 'spread': True}).json()
s21 = np.array(r['s21'])[0]                          # (2001, 2): re, im
s21_db = 20 * np.log10(np.hypot(s21[:, 0], s21[:, 1]))
open('pred.s2p', 'wb').write(httpx.post(f'{api}/predict.s2p', json={'x': x}).content)
worst = httpx.get(f'{api}/samples/worst').json()
```

Проверено на GPU с моделью `cm_residual` (5 фолдов, синтетика): `/api/predict` со `spread` — 20 мс прогноз,
44 мс с HTTP и JSON; `/api/sensitivity` — 45 мс (34 прогноза); `/api/coupling` даёт M 12×12, f0 = 12,730 ГГц.

## 5. Замер скорости (`src/bench.py`)

```powershell
.venv-cuda\Scripts\python -m src.bench --run runs\cm --devices cpu cuda --batch 1000 --out reports\cm\speed.json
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

Результаты пишутся в `reports\\<run>\\speed.json` и `speed.md` (таблица для слайда и отчёта, чек-лист 3.6).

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
    --geometry closed_geometry.csv --freq closed_freq.txt --expected-n 1000 --out submission --write-s2p `
    --splits data\cache\splits.json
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
- `splits.json` — с флагом `--splits`: состав train/val/test и seed, в комплект сдачи (чек-лист 1.6, 4.5);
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

Тесты на маленькой модели (SVD + Ridge на синтетике, ~10 с):
- API по контракту: `meta`, `predict` (совпадает с `Predictor`, `spread`, `out_of_range`, 422), `.s2p` читается
  `read_sample`, `samples` best ≤ median ≤ worst, `compare` с загрузкой файла, `sensitivity`, 501 для заглушек;
- независимый валидатор ответа — отдельная задача NAUC-34 (Антон), здесь его нет намеренно;
- закрытая выборка: форматы входа дают одинаковую геометрию, весь сценарий от CSV до `preds.npy` и `.s2p`,
  отказ при размерах вне диапазона, перевёрнутой сетке, перепутанных столбцах и неверном N;
- `checkdata` на сгенерированных .s2p.
