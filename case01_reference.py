"""Вспомогательные функции к кейсу 1: суррогатная модель СВЧ-фильтра.

Скрипт читает геометрические параметры и S-параметры, проверяет данные и
вычисляет метрики из приложения. Суррогатную модель обучают самостоятельно.

Зависимости: Python 3, NumPy, scikit-rf.
    python -m pip install numpy scikit-rf

Запуск из каталога со скриптом:
    python case01_reference.py --self-check
    python case01_reference.py --check-s2p filter.s2p

Использование в Python:
    import case01_reference as ref
    x, f_hz, s = ref.read_sample("filter.s2p")
    scores = ref.response_metrics(s_true, s_pred)
    errors = ref.per_sample_squared_error(s_true, s_pred)

x имеет форму (17,), f_hz — (2001,), s — (2001, 2, 2).
Для метрик s_true и s_pred имеют форму (N, F, 2, 2). В этом кейсе F = 2001.
Оба массива должны содержать одни и те же варианты в одном порядке и на
одной частотной сетке. Прогноз передают в исходном масштабе, без нормировки.
Проверяемые варианты с некорректными прогнозами автоматически не исключаются.

При обучении S-параметры служат целевыми значениями. На закрытой проверке
программа прогнозирования получает только геометрию и частотную сетку.
Команда --check-s2p проверяет чтение исходного файла, а не качество прогноза.
--self-check выполняет проверки на искусственно сформированных данных;
исходный электродинамический набор для этих проверок не требуется.
"""

from pathlib import Path
import argparse
import json
import re
import tempfile

import numpy as np


PARAMETER_NAMES = (
    'cavity_l1', 'cavity_l2', 'cavity_l3', 'cavity_l4', 'cavity_l5', 'cavity_l6',
    'iris_h01', 'iris_h12', 'iris_h23', 'iris_h34', 'iris_h45', 'iris_h49',
    'iris_h56', 'iris_h58', 'iris_h67', 'iris_h211', 'iris_h310',
)
BASE_VALUES_MM = np.array([
    15.1984, 16.8424, 17.1034, 17.2674, 17.1291, 17.5979,
    8.82, 5.60, 5.20, 5.08, 4.93, 4.62, 4.80, 4.44, 6.58, 3.66, 3.97,
], dtype=np.float64)
MAX_DEVIATION_MM = 0.05
N_FREQUENCIES = 2001
F_MIN_HZ = 12.627912e9
F_MAX_HZ = 12.832914e9


def _real_array(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in 'fiu':
        raise ValueError(f'{name}: ожидаются вещественные числовые значения')
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f'{name}: обнаружены NaN или Inf')
    return array


def validate_geometry(x, *, check_bounds=True):
    """Проверить вектор (17,) или массив (N, 17), вернуть float64 в мм.

    check_bounds проверяет диапазоны из раздела 2: базовое значение ±0,05 мм.
    Допуск 1e-9 мм устраняет ошибки округления на границах диапазона.
    """
    x = _real_array(x, 'Геометрические параметры')
    if x.ndim not in (1, 2) or x.shape[-1] != 17 or x.size == 0:
        raise ValueError('Ожидается вектор (17,) или непустой массив (N, 17)')
    if check_bounds:
        outside = np.abs(x-BASE_VALUES_MM) > MAX_DEVIATION_MM+1e-9
        if np.any(outside):
            affected = outside if outside.ndim == 1 else outside.any(axis=0)
            names = ', '.join(name for name, bad in zip(PARAMETER_NAMES, affected) if bad)
            raise ValueError('Размеры вне диапазона базовое значение ±0,05 мм: ' + names)
    return x


def read_geometry(path, *, check_bounds=True):
    """Прочитать 17 размеров по именам, в порядке таблицы раздела 2.

    Порядок полей в Parameters не влияет на результат; посторонние поля
    не становятся входными признаками и не требуют числового значения.
    """
    text = Path(path).read_text(encoding='utf-8-sig')
    match = re.search(r'^\s*!\s*Parameters\s*=\s*\{([^}]*)\}', text, re.M)
    if match is None:
        raise ValueError('Не найдена строка Parameters с геометрическими параметрами')
    fields = {}
    for item in match.group(1).split(';'):
        if not item.strip():
            continue
        if '=' not in item:
            raise ValueError('Некорректная запись в Parameters: ' + item.strip())
        name, value = (part.strip() for part in item.split('=', 1))
        if name in PARAMETER_NAMES:
            if name in fields:
                raise ValueError('Повторное определение параметра: ' + name)
            fields[name] = float(value)
    missing = [name for name in PARAMETER_NAMES if name not in fields]
    if missing:
        raise ValueError('Отсутствуют геометрические параметры: ' + ', '.join(missing))
    return validate_geometry([fields[name] for name in PARAMETER_NAMES], check_bounds=check_bounds)


def reference_grid():
    """Частотная сетка из приложения, в герцах: 2001 точка, шаг 102501 Гц."""
    return np.linspace(F_MIN_HZ, F_MAX_HZ, N_FREQUENCIES)


def validate_frequency_grid(f_hz, reference_f_hz=None, *, atol_hz=1.0):
    """Проверить сетку в герцах; по умолчанию сравнить с сеткой приложения.

    При проверке нескольких файлов можно передать сетку первого файла
    как reference_f_hz. Сравнение учитывает только абсолютный допуск в Гц;
    он нужен для округления текстовой записи частот, а не для интерполяции.
    Возвращается массив float64. Данные не пересчитываются на другую сетку.
    """
    f = _real_array(f_hz, 'Частоты')
    expected = reference_grid() if reference_f_hz is None else _real_array(reference_f_hz, 'Опорная сетка')
    if f.shape != (N_FREQUENCIES,) or expected.shape != f.shape:
        raise ValueError('Частотная сетка должна содержать 2001 точку')
    if np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ValueError('Частоты должны быть положительными и строго возрастать')
    if np.any(expected <= 0) or np.any(np.diff(expected) <= 0):
        raise ValueError('Опорная сетка должна быть положительной и строго возрастающей')
    tolerance = _real_array(atol_hz, 'Допуск частоты')
    if tolerance.ndim != 0 or tolerance < 0:
        raise ValueError('Допуск частоты должен быть неотрицательным числом')
    if not np.allclose(f, expected, rtol=0, atol=float(tolerance)):
        raise ValueError('Частотная сетка не совпадает с опорной; проверьте единицы и порядок точек')
    return f


def read_s2p(path):
    """Вернуть частоты в Гц и комплексные S-параметры формы (F, 2, 2).

    scikit-rf сам учитывает GHz/Hz из заголовка. Умножать ntw.f на 1e9 не нужно.
    s[:, 0, 0] = S11; s[:, 1, 0] = S21; s[:, 0, 1] = S12; s[:, 1, 1] = S22.
    Проверка сетки кейса выполняется в read_sample/validate_frequency_grid.
    """
    import skrf as rf
    ntw = rf.Network(str(path))
    if ntw.nports != 2:
        raise ValueError('Ожидается файл с S-параметрами двухпортового устройства')
    if not np.allclose(ntw.z0, 50, rtol=0, atol=1e-9):
        raise ValueError('В наборе кейса используется опорное сопротивление 50 Ом')
    f = np.asarray(ntw.f, dtype=np.float64).copy()
    s = np.asarray(ntw.s, dtype=np.complex128).copy()
    if f.ndim != 1 or f.size == 0 or s.shape != (len(f), 2, 2):
        raise ValueError('Некорректная размерность частот или S-параметров')
    if not np.isfinite(f).all() or not np.isfinite(s).all():
        raise ValueError('В частотах или S-параметрах обнаружены NaN/Inf')
    return f, s


def read_sample(path, reference_f_hz=None, *, check_bounds=True):
    """Прочитать и проверить один пример: x (17,), f_hz (2001,), s (2001, 2, 2)."""
    x = read_geometry(path, check_bounds=check_bounds)
    f, s = read_s2p(path)
    validate_frequency_grid(f, reference_f_hz)
    return x, f, s


def assemble_sparams(s11, s21, s22):
    """Собрать массив (..., 2, 2) из трёх прогнозов, положив S12 = S21.

    Входы должны иметь одинаковую форму, например (F,) или (N, F).
    """
    arrays = [np.asarray(value, dtype=np.complex128) for value in (s11, s21, s22)]
    if any(value.shape != arrays[0].shape or value.size == 0 for value in arrays):
        raise ValueError('S11, S21 и S22 должны иметь одинаковую непустую форму')
    if any(not np.isfinite(value).all() for value in arrays):
        raise ValueError('В прогнозе обнаружены NaN/Inf')
    s = np.empty(arrays[0].shape+(2, 2), dtype=np.complex128)
    s[..., 0, 0], s[..., 1, 0], s[..., 0, 1], s[..., 1, 1] = arrays[0], arrays[1], arrays[1], arrays[2]
    return s


def _selected_responses(s_true, s_pred):
    t = np.asarray(s_true, dtype=np.complex128)
    p = np.asarray(s_pred, dtype=np.complex128)
    if t.shape != p.shape or t.ndim != 4 or t.shape[-2:] != (2, 2) or 0 in t.shape:
        raise ValueError('Ожидаются одинаковые непустые массивы (N, F, 2, 2)')
    if not np.isfinite(t).all() or not np.isfinite(p).all():
        raise ValueError('В S-параметрах обнаружены NaN/Inf; пропускать такие прогнозы нельзя')
    # Только S11, S21, S22: передача не учитывается дважды.
    return t[..., [0, 1, 1], [0, 0, 1]], p[..., [0, 1, 1], [0, 0, 1]]


def response_metrics(s_true, s_pred):
    """R² по комплексным значениям и magnitude MAE в линейном масштабе.

    Среднее для R² вычисляют по N отдельно для каждой частоты и коэффициента.
    Суммы ошибок объединяют до деления; частные R² не усредняют.
    При нулевом знаменателе (в том числе N = 1) r2 равен None; MAE вычисляется.
    Вычисления выполняются с двойной точностью. Отдельная ошибка фазы
    не рассчитывается: расхождение фаз уже влияет на комплексную ошибку R².
    """
    t, p = _selected_responses(s_true, s_pred)
    numerator = np.sum(np.abs(p-t)**2)
    denominator = np.sum(np.abs(t-t.mean(axis=0))**2)
    constant = np.all(t == t[:1])
    r2 = None if constant or denominator == 0 else float(1-numerator/denominator)
    magnitude_mae = float(np.mean(np.abs(np.abs(p)-np.abs(t))))
    return {'r2': r2, 'magnitude_mae': magnitude_mae}


def per_sample_squared_error(s_true, s_pred):
    """Сумма |S_pred-S_true|² по S11, S21, S22 и всем частотам каждого примера.

    Возвращает вектор (N,). argmin/argmax выбирают лучший/худший прогноз
    для графиков. Это вспомогательный критерий выбора, а не новая метрика.
    """
    t, p = _selected_responses(s_true, s_pred)
    return np.sum(np.abs(p-t)**2, axis=(1, 2))


def self_check():
    """Проверки чтения и метрик на искусственных данных, без обученной модели."""
    def check(condition, message):
        if not condition:
            raise AssertionError(message)

    t = np.zeros((2, 1, 2, 2), dtype=np.complex128)
    t[1] = 2
    check(response_metrics(t, t) == {'r2': 1., 'magnitude_mae': 0.}, 'Точный прогноз')
    check(response_metrics(t, np.ones_like(t)) == {'r2': 0., 'magnitude_mae': 1.}, 'Средний прогноз')
    check(response_metrics(t, -t) == {'r2': -7., 'magnitude_mae': 0.}, 'Ошибка фазы')
    for n in (1, 3):
        constant = np.full((n, 2, 2, 2), .1+.2j)
        check(response_metrics(constant, constant)['r2'] is None, 'Нулевая дисперсия')
    p = t.copy()
    p[..., 0, 1] = 123j
    check(response_metrics(t, p) == {'r2': 1., 'magnitude_mae': 0.}, 'Исключение S12')
    p = t.copy()
    p[1, 0, 0, 0] += 1j
    check(np.array_equal(per_sample_squared_error(t, p), [0, 1]), 'Выбор примеров')
    bad = t.copy()
    bad[0, 0, 0, 0] = np.nan
    try:
        response_metrics(t, bad)
    except ValueError:
        pass
    else:
        raise AssertionError('Некорректный прогноз не был отклонён')

    f = reference_grid()
    x = BASE_VALUES_MM+np.linspace(-.04, .04, 17)
    wave = np.linspace(0, 1, len(f))
    s = assemble_sparams(.1+.02j*wave, .7*np.exp(-1j*wave), -.1+.03j*wave)
    check(np.array_equal(s[:, 0, 1], s[:, 1, 0]), 'Сборка взаимных S-параметров')
    s[:, 0, 1] += 1e-8j  # Проверка независимого чтения S12 и S21.
    columns = s[:, [0, 1, 0, 1], [0, 0, 1, 1]]
    header = '; '.join(f'{name}={value:.17g}' for name, value in reversed(list(zip(PARAMETER_NAMES, x))))
    with tempfile.TemporaryDirectory() as directory:
        for unit, scale in (('Hz', 1.), ('GHz', 1e9)):
            path = Path(directory)/f'example_{unit}.s2p'
            data = np.empty((len(f), 9))
            data[:, 0] = f/scale
            data[:, 1::2], data[:, 2::2] = columns.real, columns.imag
            with path.open('w', encoding='utf-8-sig') as out:
                out.write('! Parameters = {'+header+'; sample_id=artificial}\n')
                out.write(f'# {unit} S RI R 50\n')
                np.savetxt(out, data, fmt='%.17g')
            actual_x, actual_f, actual_s = read_sample(path)
            np.testing.assert_array_equal(actual_x, x)
            np.testing.assert_allclose(actual_f, f, rtol=0, atol=1e-3)
            np.testing.assert_array_equal(actual_s, s)
    print('Проверены чтение 17 параметров, порядок S-параметров, Hz/GHz, '
          'частотная сетка, взаимность при сборке прогноза и метрики на искусственных данных.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--self-check', action='store_true', help='проверки на искусственных данных')
    parser.add_argument('--check-s2p', type=Path, metavar='FILE', help='прочитать и проверить один файл набора')
    args = parser.parse_args()
    try:
        if args.self_check:
            self_check()
        if args.check_s2p:
            x, f, s = read_sample(args.check_s2p)
            print(json.dumps({
                'parameters_mm': dict(zip(PARAMETER_NAMES, x.tolist())),
                'frequency_count': len(f),
                'frequency_start_hz': float(f[0]),
                'frequency_end_hz': float(f[-1]),
                's_shape': list(s.shape),
                'max_reciprocity_difference': float(np.max(np.abs(s[:, 0, 1]-s[:, 1, 0]))),
            }, ensure_ascii=False, indent=2))
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(2, f'Ошибка: {exc}\n')
    if not args.self_check and args.check_s2p is None:
        parser.print_help()
