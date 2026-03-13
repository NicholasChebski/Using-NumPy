import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from exceptions import InputError, LogicalError


# ============================================================
# 1. СОЗДАНИЕ И ОБРАБОТКА МАССИВОВ
# ============================================================

def create_vector() -> np.ndarray:
    """
    Создать массив от 0 до 9.

    Returns:
        numpy.ndarray: Массив чисел от 0 до 9 включительно
    """
    return np.arange(10)


def create_matrix() -> np.ndarray:
    """
    Создать матрицу 5x5 со случайными числами [0,1].

    Returns:
        numpy.ndarray: Матрица 5x5 со случайными значениями от 0 до 1
    """
    return np.random.rand(5, 5)


def reshape_vector(vec: np.ndarray) -> np.ndarray:
    """
    Преобразовать (10,) -> (2,5)

    Args:
        vec (numpy.ndarray): Входной массив формы (10,)

    Returns:
        numpy.ndarray: Преобразованный массив формы (2, 5)

    Raises:
        Вектор не имеет тип numpy.ndarray -> InputError
        Вектор не является одномерным массивом -> InputError
        Вектор не содержит ровно 10 элементов -> InputError
    """
    if not type(vec) == np.ndarray:
        raise InputError('Вектор должен быть массивом numpy.ndarray')

    if not vec.ndim == 1:
        raise InputError('Вектор должен быть одномерным массивом')

    if not vec.size == 10:
        raise InputError('Вектор должен содержать ровно 10 элементов')

    return vec.reshape(2, 5)


def transpose_matrix(mat: np.ndarray) -> np.ndarray:
    """
    Транспонирование матрицы.

    Args:
        mat (numpy.ndarray): Входная матрица

    Returns:
        numpy.ndarray: Транспонированная матрица

    Raises:
        Матрица не имеет тип numpy.ndarray -> InputError
        Матрица не является двухмерным массивом -> InputError
    """
    if not type(mat) == np.ndarray:
        raise InputError('Матрица должна быть массивом numpy.ndarray')

    if not mat.ndim == 2:
        raise InputError('Матрица должна быть двухмерным массивом')

    return mat.T



# ============================================================
# 2. ВЕКТОРНЫЕ ОПЕРАЦИИ
# ============================================================

def vector_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Сложение векторов одинаковой длины.
    (Векторизация без циклов)

    Args:
        a (numpy.ndarray): Первый вектор
        b (numpy.ndarray): Второй вектор

    Returns:
        numpy.ndarray: Результат поэлементного сложения

    Raises:
        Хотя бы один из векторов не имеет тип numpy.ndarray -> InputError
        Хотя бы один из векторов не является одномерным массивом -> InputError
        Векторы имеют разную длину -> LogicalError
    """
    if not (type(a) == np.ndarray and type(b) == np.ndarray):
        raise InputError('Оба вектора должны иметь тип numpy.ndarray')

    if not (a.ndim == 1 and b.ndim == 1):
        raise InputError('Оба вектора должны быть одномерными массивами')

    if not a.shape == b.shape:
        raise LogicalError("Векторы должны иметь одинаковую длину")

    return a + b


def scalar_multiply(vec: np.ndarray, scalar: int | float) -> np.ndarray:
    """
    Умножение вектора на число.

    Args:
        vec (numpy.ndarray): Входной вектор
        scalar (float/int): Число для умножения

    Returns:
        numpy.ndarray: Результат умножения вектора на скаляр

    Raises:
        Вектор не имеет тип numpy.ndarray -> InputError
        Вектор не является одномерным массивом -> InputError
        Скаляр не является числом -> InputError
    """
    if not type(vec) == np.ndarray:
        raise InputError('Вектор должен иметь тип numpy.ndarray')

    if not vec.ndim == 1:
        raise InputError('Вектор должен быть одномерным массивом')

    if not (type(scalar) == int or type(scalar) == float):
        raise InputError('Скаляр должен быть числом')

    return vec * scalar


def elementwise_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Поэлементное умножение.

    Args:
        a (numpy.ndarray): Первый вектор/матрица
        b (numpy.ndarray): Второй вектор/матрица

    Returns:
        numpy.ndarray: Результат поэлементного умножения

    Raises:
        Хотя бы один из векторов/матриц не имеет тип numpy.ndarray -> InputError
        Массивы имеют разную форму -> InputError
    """
    if not (type(a) == np.ndarray and type(b) == np.ndarray):
        raise InputError('Оба аргумента должны иметь тип numpy.ndarray')

    if not a.shape == b.shape:
        raise InputError('Для поэлементного умножения массивы должны иметь одинаковую форму')

    return a * b


def dot_product(a: np.ndarray, b: np.ndarray) -> float | np.ndarray:
    """
    Скалярное произведение.

    Args:
        a (numpy.ndarray): Первый вектор
        b (numpy.ndarray): Второй вектор

    Returns:
        float | np.ndarray: Скалярное произведение векторов

    Raises:
        Хотя бы один из векторов не имеет тип numpy.ndarray -> InputError
        Хотя бы один из векторов не является одномерным массивом -> InputError
        Векторы имеют разную длину -> InputError
    """
    if not (type(a) == np.ndarray and type(b) == np.ndarray):
        raise InputError('Оба вектора должны иметь тип numpy.ndarray')

    if not (a.ndim == 1 and b.ndim == 1):
        raise InputError('Оба вектора должны быть одномерными массивами')

    if not a.shape == b.shape:
        raise InputError('Для скалярного произведения векторы должны иметь одинаковую длину')

    return np.dot(a, b)



# ============================================================
# 3. МАТРИЧНЫЕ ОПЕРАЦИИ
# ============================================================

def matrix_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Умножение матриц.

    Args:
        a (numpy.ndarray): Первая матрица
        b (numpy.ndarray): Вторая матрица

    Returns:
        numpy.ndarray: Результат умножения матриц

    Raises:
        Хотя бы одна из матриц не имеет тип numpy.ndarray -> InputError
        Хотя бы одна из матриц не является двумерным массивом -> InputError
        Число столбцов первой матрицы не совпадает с числом строк второй -> InputError
    """
    if not (type(a) == np.ndarray and type(b) == np.ndarray):
        raise InputError('Обе матрицы должны иметь тип numpy.ndarray')

    if not (a.ndim == 2 and b.ndim == 2):
        raise InputError('Обе матрицы должны быть двумерными массивами')

    if not a.shape[1] == b.shape[0]:
        raise InputError('Число столбцов первой матрицы должно совпадать с числом строк второй')

    return a @ b


def matrix_determinant(a: np.ndarray) -> float:
    """
    Определитель матрицы.

    Args:
        a (numpy.ndarray): Квадратная матрица

    Returns:
        float: Определитель матрицы

    Raises:
        Матрица не имеет тип numpy.ndarray -> InputError
        Матрица не является двумерным массивом -> InputError
        Матрица не является квадратной -> InputError
    """
    if not type(a) == np.ndarray:
        raise InputError('Матрица должна иметь тип numpy.ndarray')

    if not a.ndim == 2:
        raise InputError('Матрица должна быть двумерным массивом')

    if not a.shape[0] == a.shape[1]:
        raise InputError('Определитель можно вычислить только для квадратной матрицы')

    return np.linalg.det(a)


def matrix_inverse(a: np.ndarray) -> np.ndarray:
    """
    Обратная матрица.

    Args:
        a (numpy.ndarray): Квадратная матрица

    Returns:
        numpy.ndarray: Обратная матрица

    Raises:
        Матрица не имеет тип numpy.ndarray -> InputError
        Матрица не является двумерным массивом -> InputError
        Матрица не является квадратной -> InputError
        Матрица является вырожденной -> LogicalError
    """
    if not type(a) == np.ndarray:
        raise InputError('Матрица должна иметь тип numpy.ndarray')

    if not a.ndim == 2:
        raise InputError('Матрица должна быть двумерным массивом')

    if not a.shape[0] == a.shape[1]:
        raise InputError('Обратную матрицу можно найти только для квадратной матрицы')

    if not np.linalg.det(a):
        raise LogicalError('Невозможно найти обратную матрицу для вырожденной матрицы')

    return np.linalg.inv(a)


def solve_linear_system(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Решить систему Ax = b

    Args:
        a (numpy.ndarray): Матрица коэффициентов A
        b (numpy.ndarray): Вектор свободных членов b

    Returns:
        numpy.ndarray: Решение системы x

    Raises:
        Матрица A или вектор b не имеют тип numpy.ndarray -> InputError
        Матрица A не является двумерным массивом -> InputError
        Вектор b не является одномерным массивом -> InputError
        Матрица A не является квадратной -> InputError
        Размер вектора b не совпадает с числом строк матрицы A -> InputError
    """
    if not (type(a) == np.ndarray and type(b) == np.ndarray):
        raise InputError('Матрица A и вектор b должны иметь тип numpy.ndarray')

    if not a.ndim == 2:
        raise InputError('Матрица A должна быть двумерным массивом')

    if not b.ndim == 1:
        raise InputError('Вектор b должен быть одномерным массивом')

    if not a.shape[0] == a.shape[1]:
        raise InputError('Матрица A должна быть квадратной')

    if not a.shape[0] == b.shape[0]:
        raise InputError('Размер вектора b должен совпадать с числом строк матрицы A')

    return np.linalg.solve(a, b)



# ============================================================
# 4. СТАТИСТИЧЕСКИЙ АНАЛИЗ
# ============================================================

def load_dataset(path: str = "data/students_scores.csv") -> np.ndarray:
    """
    Загрузить CSV и вернуть NumPy массив.

    Args:
        path (str): Путь к CSV файлу

    Returns:
        numpy.ndarray: Загруженные данные в виде массива

    Raises:
        Путь к файлу не является строкой -> InputError
        Файл по указанному пути не найден -> InputError
        CSV-файл пуст -> InputError
    """
    if not type(path) == str:
        raise InputError('Путь к файлу должен быть строкой')

    if not os.path.exists(path):
        raise InputError(f'Файл по пути "{path}" не найден')

    data = pd.read_csv(path)

    if data.empty:
        raise InputError('CSV-файл пуст')

    return data.to_numpy()


def statistical_analysis(data: np.ndarray) -> dict:
    """
    Представьте, что данные — это результаты экзамена по математике.
    Нужно оценить:
    - средний балл
    - медиану
    - стандартное отклонение
    - минимум
    - максимум
    - 25 и 75 перцентили

    Args:
        data (numpy.ndarray): Одномерный массив данных

    Returns:
        dict: Словарь со статистическими показателями

    Raises:
        Данные не имеют тип numpy.ndarray -> InputError
        Массив данных пуст -> InputError
        Данные не являются одномерным массивом -> InputError
    """
    if not type(data) == np.ndarray:
        raise InputError('Данные должны иметь тип numpy.ndarray')

    if not data.size:
        raise InputError('Массив данных не должен быть пустым')

    if not data.ndim == 1:
        raise InputError('Для статистического анализа нужен одномерный массив')

    return {
        "mean": np.mean(data),
        "median": np.median(data),
        "std": np.std(data),
        "min": np.min(data),
        "max": np.max(data),
        "percentile_25": np.percentile(data, 25),
        "percentile_75": np.percentile(data, 75),
    }


def normalize_data(data: np.ndarray) -> np.ndarray:
    """
    Min-Max нормализация.

    Формула: (x - min) / (max - min)

    Args:
        data (numpy.ndarray): Входной массив данных

    Returns:
        numpy.ndarray: Нормализованный массив данных в диапазоне [0, 1]

    Raises:
        Данные не имеют тип numpy.ndarray -> InputError
        Массив данных пуст -> InputError
        Все значения массива одинаковы -> LogicalError
    """
    if not type(data) == np.ndarray:
        raise InputError('Данные должны иметь тип numpy.ndarray')

    if not data.size:
        raise InputError('Массив данных не должен быть пустым')

    data_min = np.min(data)
    data_max = np.max(data)

    if data_min == data_max:
        raise LogicalError('Нельзя нормализовать массив, в котором все значения одинаковы')

    return (data - data_min) / (data_max - data_min)


# ============================================================
# 5. ВИЗУАЛИЗАЦИЯ
# ============================================================

def plot_histogram(data: np.ndarray) -> None:
    """
    Построить гистограмму распределения оценок по математике.

    Args:
        data (numpy.ndarray): Данные для гистограммы

    Raises:
        Данные не имеют тип numpy.ndarray -> InputError
        Массив данных пуст -> InputError
        Данные не являются одномерным массивом -> InputError
    """
    if not type(data) == np.ndarray:
        raise InputError('Данные должны иметь тип numpy.ndarray')

    if not data.size:
        raise InputError('Массив данных не должен быть пустым')

    if not data.ndim == 1:
        raise InputError('Для построения гистограммы нужен одномерный массив')

    plt.figure()
    plt.hist(data)
    plt.title("Гистограмма распределения оценок по математике")
    plt.xlabel("Оценки")
    plt.ylabel("Частота")
    plt.savefig("plots/histogram.png")
    plt.close()


def plot_heatmap(matrix: np.ndarray) -> None:
    """
    Построить тепловую карту корреляции предметов.

    Args:
        matrix (numpy.ndarray): Матрица корреляции

    Raises:
        Матрица не имеет тип numpy.ndarray -> InputError
        Матрица пуста -> InputError
        Матрица не является двумерным массивом -> InputError
    """
    if not type(matrix) == np.ndarray:
        raise InputError('Матрица должна иметь тип numpy.ndarray')

    if not matrix.size:
        raise InputError('Матрица не должна быть пустой')

    if not matrix.ndim == 2:
        raise InputError('Для построения тепловой карты нужна двумерная матрица')

    plt.figure()
    sns.heatmap(matrix, annot=True)
    plt.title("Тепловая карта корреляции предметов")
    plt.savefig("plots/heatmap.png")
    plt.close()


def plot_line(x: np.ndarray, y: np.ndarray) -> None:
    """
    Построить график зависимости: студент -> оценка по математике.

    Args:
        x (numpy.ndarray): Номера студентов
        y (numpy.ndarray): Оценки студентов

    Raises:
        Хотя бы один из массивов не имеет тип numpy.ndarray -> InputError
        Хотя бы один из массивов пуст -> InputError
        Хотя бы один из массивов не является одномерным -> InputError
        Массивы имеют разную длину -> InputError
    """
    if not (type(x) == np.ndarray and type(y) == np.ndarray):
        raise InputError('Оба массива должны иметь тип numpy.ndarray')

    if not (x.size and y.size):
        raise InputError('Массивы x и y не должны быть пустыми')

    if not (x.ndim == 1 and y.ndim == 1):
        raise InputError('Массивы x и y должны быть одномерными')

    if not x.shape == y.shape:
        raise InputError('Массивы x и y должны иметь одинаковую длину')

    plt.figure()
    plt.plot(x, y)
    plt.title("График зависимости: студент -> оценка по математике")
    plt.xlabel("Студент")
    plt.ylabel("Оценки по математике")
    plt.savefig("plots/line_plot.png")
    plt.close()
