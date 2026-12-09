# Веса финальной модели: матрица связей + нейросеть (`cm_residual`)

Обучение: реальные данные кейса, 4500 вариантов на 5 фолдов, 150 эпох на фолд, RTX 4060.
Тест — 1500 вариантов, которые не участвовали в обучении и выборе эпохи (`splits.json`, seed 42).

| Фолд | Тест R² | Тест magnitude_mae | SHA-256 model.pt |
| --- | --- | --- | --- |
| 0 | 0.99885 | 0.00189 | `6d76a400…18132c10` |
| 1–4 | обучаются, будут добавлены | | |

Метрики — `case01_reference.response_metrics`. Проверено после копирования: прогноз из этой папки на CPU
даёт те же R² 0.99885 / mae 0.00189.

## Как использовать

```bash
python -m src.predict --run weights/cm_t1500 --input geometry.csv --out preds.npz
```

```python
from src.predict import Predictor
p = Predictor.from_runs(['weights/cm_t1500'], device='cpu')   # усреднение по всем фолдам в папке
S = p.predict(x_mm)                                           # (N, 17) мм → (N, 2001, 2, 2) complex128
```

Нужен код этого же репозитория. Исходные данные (`data/cache`) для прогноза не нужны.
`model.pt` загружается через pickle (`torch.load(weights_only=False)`) — открывать только из этого репозитория.
