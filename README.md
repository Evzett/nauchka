# Суррогатная модель S-параметров СВЧ-фильтра 12-го порядка

Кейс 1 ИФ СО РАН. По 17 геометрическим параметрам (мм) модель выдаёт комплексные S11, S21 (= S12), S22
на сетке 2001 точка 12.627912–12.832914 ГГц. Цель: заменить 5-минутный электродинамический расчёт
прогнозом за миллисекунды: ~15 мс на 1 вариант (ансамбль 5 фолдов, GPU) и < 1 мс на вариант в пакете из 1000
(замер — [docs/INFERENCE.md](docs/INFERENCE.md), раздел 5).

План проекта и задачи по участникам — [PLAN.md](PLAN.md).

## Контекст

Хакатон 9–10 декабря 2026, кейс 1 от Института физики им. Л. В. Киренского СО РАН. Электродинамический
расчёт одного варианта волноводного фильтра 12-го порядка занимает около 5 минут (i9-14900KF). При
подборе допусков и оптимизации геометрии нужны тысячи таких расчётов. Суррогатная модель выдаёт тот же
отклик за миллисекунды, что открывает анализ допусков методом Монте-Карло и обратную задачу (подбор
размеров под нужную АЧХ).

Что требует кейс:
- **Данные:** 6000 вариантов .s2p, 17 параметров геометрии — 6 длин полостей `cavity_l1–l6` и
  11 высот диафрагм `iris_h*`, каждый ±0.05 мм от базы.
- **Метрики организатора:** R² и `magnitude_mae` по S11, S21, S22 (S12 = S21 исключён).
- **Закрытая проверка:** 1000 вариантов, метрики считает организатор. Любой NaN или Inf в ответе
  обнуляет результат.
- **Отчёт:** метрики, лучший и худший вариант, замеры времени, воспроизводимость.

### Команда и задачи

Задачи ведутся в Jira, проект **NAUC** (nauchka).

| Кто | Роль | Задачи |
| --- | --- | --- |
| Настя | ML-лид, тимлид | модель на матрице связей, ансамбль, переобучение на реальных данных |
| Миша | ML | сравнение MLP с моделью на матрице связей, анализ допусков и обратная задача (stretch) |
| Артём | инференс | API прогноза, прогноз для 1000 закрытых вариантов |
| Серёжа | бизнес-аналитик | чек-лист сдачи по приложению кейса |
| Антон | аналитика | итоговый отчёт, экономия времени против симулятора |
| Егор | фронтенд, QA | интерактивное демо (ползунки → графики), сверка метрик с `case01_reference` |

### Статус на 09.12, утро

**Реальных .s2p пока нет:** в архиве приложения только статья, `case01_reference.py` и описание.
Все цифры ниже получены на синтетике по матрице связей из статьи. Данные запрошены у организаторов.

Модель на матрице связей с низкоранговой невязкой (`cm_residual`, 60 эпох, rank 32, CPU):

| Прогон | Фолд | Val R² | Тест R² | Тест magnitude_mae |
| --- | --- | --- | --- | --- |
| `exp_cm` | 0 | — | 0.99697 | — |
| `exp_cm5` | 0 | 0.99985 | не посчитан | — |
| `exp_cm5_f1` | 1 | — | **0.99986** | 0.00061 |
| `exp_cm5_f2` | 2 | идёт обучение | | |

Фолды 3–4 и ансамбль запланированы на GPU (RTX 4060, torch 2.14.1+cu126; драйвер 551.61
поддерживает только CUDA 12). Логи обучения лежат в `logs/`. Данные (`data/`) и чекпоинты (`runs/`)
в git не хранятся: они слишком большие, передаются отдельно.

## Быстрый старт

```bash
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # см. requirements.txt
pip install -r requirements.txt

python -m src.train --self-check                         # весь конвейер на синтетике, ~1–3 мин
```

`--self-check` не требует реальных данных. Он проверяет эталонные функции кейса, float64-нормировку,
сплит, совпадение метрик с `case01_reference`, все 4 архитектуры, обучение на 5 фолдах, ансамбль,
сохранение и загрузку моделей, `predict.py` и замер времени.

## Работа с реальным набором

```bash
# 1. Один раз: 6000 .s2p -> data/cache/{X.npy, Y.npy, f.npy, meta.json, splits.json}
python -m src.data build-cache --raw путь/к/s2p --cache data/cache
python -m src.data inspect --cache data/cache            # S11 vs S22: стоит ли пробовать --target symasym

# 2. Обучение (один и тот же splits.json для всех моделей: 10 % тест + 5 фолдов, seed 42)
python -m src.train --model svd_ridge  --folds all --name ridge_poly --features poly --K 256
python -m src.train --model svd_resmlp --folds 0   --name svd_k128 --K 128 --features poly
python -m src.train --model deeponet   --folds 0   --name don_s32 --ff-sigma 32 --p 128
python -m src.train --model cnn1d      --folds 0   --name cnn --lam-df 10
python -m src.train --model neuro_tf   --folds 0   --name ntf --n-poles 24
python -m src.train --model cm_residual --folds 0  --name cm --features raw          # физика + невязка
python -m src.train --model svd_gp     --folds all --name gp --K 128                  # SVD + Kriging

# 3. Сравнение, графики, ансамбль (нужны прогоны с --folds all)
python -m src.evaluate --runs runs/svd_k128 runs/don_s32 runs/ridge_poly --ensemble --out reports

# 4. Прогноз для закрытой проверки и замер времени
python -m src.predict --ensemble reports/ensemble.json --input geometry.csv --out preds.npz
python -m src.predict --run runs/svd_k128 --benchmark
```

## Инференс, API и закрытая проверка

Подробности — в [docs/INFERENCE.md](docs/INFERENCE.md).

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_cuda.ps1          # .venv-cuda, сборка torch по драйверу
.venv-cuda\Scripts\python -m src.checkdata --raw путь\к\s2p              # проверка .s2p -> data\cache
powershell -ExecutionPolicy Bypass -File scripts\train_cm_5folds.ps1     # 5 фолдов на GPU + ансамбль + замер
$env:NAUC_RUNS="weights\cm_t1500"; .venv-cuda\Scripts\python -m uvicorn src.service:app --port 8000   # API по docs/INTERFACE.md: /api/...
.venv-cuda\Scripts\python -m src.bench --run weights\cm_t1500                     # скорость: CPU и GPU, 1 вариант и 1000
.venv-cuda\Scripts\python -m src.closed_set --run weights\cm_t1500 --geometry closed.csv --freq f.txt --expected-n 1000 --splits weights\cm_t1500\splits.json --out submission
.venv-cuda\Scripts\python -m pytest tests -q
```

## Структура

```text
case01_reference.py     функции организатора: чтение, проверки, метрики (не менять)
src/data.py             .s2p -> кэш, x_norm = (x - BASE)/0.05 во float64, признаки raw|poly|full,
                        цели phys|symasym, 5-fold + тест, синтетика (матрица связей 12-го порядка)
src/losses.py           MSE(Re,Im) + λ1·MAE(|S|) + λ2·MSE(Δ_f S) + λ3·Passivity; быстрые r2/MAE
src/models/
  svd_resmlp.py         Model 1: POD по train-фолду + ResMLP -> коэффициенты мод; SVD + Ridge
  deeponet.py           Model 2: Fourier-DeepONet (branch ResMLP, trunk с Fourier Features)
  cnn1d.py              Model 3: 1D-ResCNN декодер (стартовая версия)
  neuro_tf.py           Model 4: полюсы/вычеты + residual (стартовая версия)
  coupling_matrix.py    Model 6: дифференцируемая матрица связей 12-го порядка (топология кейса,
                        перекрёстные связи 4-9, 5-8, 2-11, 3-10) + фазы портов + низкоранговая невязка;
                        базовая матрица извлекается по номинальному варианту train-фолда
src/train.py            AdamW + warmup + Cosine, EMA, лучший EMA-чекпоинт по val r2, OOF/test прогнозы
src/evaluate.py         таблица метрик, лучший/худший вариант, ошибка по частоте и параметрам, ансамбль
src/predict.py          CLI прогноза, запись .s2p, бенчмарк времени
src/checkdata.py        проверка .s2p -> кэш: имена параметров, порядок портов, сетка, сверка с read_sample
src/service.py          FastAPI по контракту docs/INTERFACE.md: /api/meta, predict, predict.s2p, samples, compare, …
src/bench.py            время прогноза CPU/GPU: 1 вариант и пакет 1000, сравнение с 5 мин ЭМ-расчёта
src/closed_set.py       прогноз для закрытой выборки с проверками перед выдачей, report.json, репетиция
scripts/                setup_cuda.ps1 (окружение), train_cm_5folds.ps1 (5 фолдов на GPU одной командой)
tests/                  pytest: API, закрытая выборка, checkdata
src/selfcheck.py        --self-check
runs/<name>/            config.json, fold{k}/model.pt, metrics.json, oof_preds.npy, test_preds.npy
```

**Контракт моделей:** `model(x_feat: float32 (B, D)) -> (B, 2001, 6)`, каналы
`ReS11, ImS11, ReS21, ImS21, ReS22, ImS22`. S12 = S21 добавляется только при сборке ответа.

## Почему «матрица связей + невязка» — главный кандидат на максимум точности

Фильтр — 12 связанных резонаторов, поэтому его отклик точно описывается матрицей связей M (30 чисел)
и фазами подводящих линий. Сеть предсказывает M(x), а S(f) на всех 2001 частотах считается
аналитически: резонансы, нули передачи, взаимность и пассивность получаются из физики, а не учатся
по точкам. То, чего в модели матрицы связей нет (дисперсия связей, высшие типы волн), доучивает
небольшая невязка ΔS(x, f).

Стартовая матрица — синтезированная матрица связей ЭТОГО фильтра из статьи в приложении к кейсу
(Беляев и др., Письма в ЖТФ, 2024, т. 50, вып. 15): f0 = 12.73 ГГц, полоса 36 МГц по −1 дБ, Q0 = 6000,
перекрёстные связи 4–9 и 3–10 емкостные, 5–8 и 2–11 индуктивные. Синтетика в `src/data.py` построена
на той же матрице и воспроизводит статью: потери 6.8 дБ, отражение −9.7 дБ, подавление 48 дБ на ±38 МГц.
±0.05 мм длины полости ≈ ±18 МГц ≈ полполосы, поэтому отклик сильно нелинеен по геометрии.

Что уже измерено (CPU, синтетика, не реальные данные):

| Опыт | Модель | Тест R² | magnitude_mae |
| --- | --- | --- | --- |
| 6000 вариантов, 1 фолд, 250 эпох | SVD-ResMLP (K=128, poly) | 0.9933 | 0.0077 |
| `--self-check`, 320 вариантов, малые модели | SVD-ResMLP | 0.78 | 0.040 |
| то же | матрица связей + невязка (30 эпох) | 0.73 | — |
| то же | Fourier-DeepONet | 0.72 | 0.048 |

SVD-ResMLP на 6000 вариантах переобучается после ~150-й эпохи: train MSE падает в 20 раз, val стоит.
Следующий шаг — регуляризация (`--dropout`, `--wd`), признаки `full`, ансамбль фолдов.
Модель на матрице связей требует GPU для полноценного обучения. Извлечение базовой матрицы идёт в 3 этапа
(модули → фазы портов → комплексное уточнение), в логе `init_info.prefit_r2_on_sample` должен быть > 0.99.

## Метрики в `evaluate.py`

Официальные (`case01_reference`): `r2`, `magnitude_mae`. Дополнительные: `rmse_complex`,
`per_sample_sq_err` mean/p95/max, `max_abs_err`, ошибки в дБ в полосе пропускания для |S21| и |S11|
(и худшая по |S11| — возвратные потери), `stopband_S21_db_mae` (подавление от −20 до −60 дБ),
фаза S21 в полосе (°), групповая задержка S21 в полосе (нс), `passivity_violation_rate` и
`passivity_max_excess`. Время и ускорение относительно ЭМ-расчёта (5 мин) — `predict --benchmark`.

## Принципы, которые нельзя ломать

- **Нормировка во float64.** `src.data.normalize_x` вычитает базу во float64 и только потом переводит
  в float32. Во float32 отклонения ±0.05 мм на фоне 17 мм теряют около 3 значащих цифр.
- **Всё, что зависит от данных, считается только по train-фолду:** POD-базис, `y_mean`, коэффициенты
  масштаба. Тест (10 %) не участвует ни в обучении, ни в подборе гиперпараметров и весов ансамбля.
- **Итоговые метрики считаются только через `case01_reference.response_metrics`** (float64). Метрики
  в логах эпох совпадают с ними по формуле, это проверяет `--self-check`.
- **Время:** `prep_seconds` в `summary.json` — чтение кэша и перенос на GPU; разбор .s2p отдельно,
  поле `prep_seconds` в `data/cache/meta.json`. Обучение — `train_seconds` по фолдам. Прогноз —
  `predict --benchmark`: медиана по 200 повторам с `cuda.synchronize`, загрузка модели не входит.

## Что докручивать (по участникам)

| Кто | Файл | Что пробовать |
| --- | --- | --- |
| 1 Data & Core | data.py, train.py, predict.py | build-cache на реальных данных, проверка воспроизводимости с нуля, `--patience`, bf16 при нехватке времени |
| 2 SVD-ResMLP | svd_resmlp.py | K = 64/128/256 (`pod_r2_train_projection` в логе = потолок базиса), `--features poly/full`, width/depth, Ridge alpha |
| 3 DeepONet | deeponet.py | `--ff-sigma` 8…128, `--ff-kind sinusoidal --ff-max 256`, `--ff-learnable`, p, `--target symasym` |
| 4 1D-ResCNN | cnn1d.py | каналы, ядра, blocks_per_stage, `--lam-df` 1…100 против «замыливания» пиков |
| 5 Neuro-TF | neuro_tf.py | n_poles, sigma0, сначала без residual (`--residual-rank 0`), `--lam-pass` |
| 6 Eval & Ensemble | evaluate.py | таблица всех прогонов, ансамбль 2–3 разнородных моделей, разбор худших вариантов |
| ML-лид | coupling_matrix.py, svd_resmlp.py (GP) | `cm_residual` на реальных данных: prefit, `--cm-scale`, `--residual-rank`; `svd_gp` как разнородный член ансамбля |

**S11 vs S22.** Даже у симметричного фильтра S11 и S22 могут сильно различаться по фазе, если
референсные плоскости портов не симметричны (разные подводящие линии). `python -m src.data inspect`
покажет это на реальных данных. Если `rel_norm_S11_minus_S22` большой, `--target symasym` не поможет.
