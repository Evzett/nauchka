# Суррогатная модель S-параметров СВЧ-фильтра 12-го порядка

Кейс 1 ИФ СО РАН. По 17 геометрическим параметрам (мм) модель выдаёт комплексные S11, S21 (= S12), S22
на сетке 2001 точка 12.627912–12.832914 ГГц. Цель: заменить 5-минутный электродинамический расчёт
инференсом меньше 1 мс.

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
