"""
Конфигурация для анализа датасета
"""
import os

# ==================== ПУТИ ====================
HOME_DIR = os.path.expanduser('~')

# Путь к финальному датасету
FINAL_DATASET_ROOT = os.path.join(HOME_DIR, 'FINAL_DATASET')

# Выходные директории для анализа
ANALYSIS_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ANALYSIS_ROOT, 'outputs')
PLOTS_DIR = os.path.join(OUTPUT_DIR, 'plots')
STATS_DIR = os.path.join(OUTPUT_DIR, 'stats')
SAMPLES_DIR = os.path.join(OUTPUT_DIR, 'samples')

# Файл с информацией о выборке
SAMPLE_INFO_PATH = os.path.join(OUTPUT_DIR, 'sample_dataset.csv')

# ==================== ПАРАМЕТРЫ ВЫБОРКИ ====================
# Общий размер выборки
# Скорректировано под реальный размер датасета (~16k файлов)
SAMPLE_SIZE = 15000  # Выборка из 15k+ файлов

# Стратегия выборки
SAMPLING_STRATEGY = {
    # Минимум файлов на класс для включения в анализ
    'min_files_per_class': 2,

    # Максимум файлов на класс (для балансировки)
    'max_files_per_class': 300,  # Увеличено для большей выборки

    # Доля редких видов в выборке
    'rare_species_ratio': 0.2,  # 20% выборки - редкие виды

    # Пропорциональное семплирование по датасетам
    'proportional_by_dataset': True,

    # Включить все категории (0-4)
    'include_all_categories': True,
}

# ==================== ПАРАМЕТРЫ АУДИО АНАЛИЗА ====================
# Целевая частота дискретизации (winning solutions standard)
TARGET_SAMPLE_RATE = 32000

# Параметры для Mel-спектрограммы
MEL_SPEC_PARAMS = {
    'n_mels': 128,          # Количество mel-фильтров
    'n_fft': 2048,          # Размер FFT окна
    'hop_length': 512,      # Шаг между окнами
    'fmin': 500,            # Минимальная частота (Hz) - убираем низкочастотный шум
    'fmax': 16000,          # Максимальная частота (Hz) - птицы редко выше
    'window': 'hann',       # Тип окна
}

# Параметры для анализа
ANALYSIS_PARAMS = {
    # Длина аудио для визуализации (секунды)
    'clip_duration': 5.0,

    # Порог энергии для детекции тишины (dB)
    'silence_threshold': -60,

    # Длина окна для энергетического анализа (секунды)
    'energy_window': 0.05,

    # Порог SNR для маркировки "низкокачественных" (dB)
    'low_snr_threshold': 10,

    # Порог клиппинга (доля сэмплов)
    'clipping_threshold': 0.01,  # 1% сэмплов

    # Top-N видов для детальной визуализации
    'top_n_species': 20,
}

# ==================== ВИЗУАЛИЗАЦИЯ ====================
VISUALIZATION_PARAMS = {
    # DPI для сохранения графиков
    'dpi': 150,

    # Размер фигур по умолчанию
    'figsize': (12, 8),

    # Количество примеров для audio sample grid
    'n_examples_per_category': 6,

    # Цветовая схема
    'colormap': 'viridis',

    # Стиль matplotlib
    'style': 'seaborn-v0_8-darkgrid',
}

# ==================== ПАРАЛЛЕЛИЗАЦИЯ ====================
# Количество процессов для параллельной обработки
# None = автоматически (CPU count)
N_JOBS = 8  # Увеличено для обработки 30k+ файлов

# Размер батча для обработки
BATCH_SIZE = 100  # Увеличено для более быстрой обработки

# ==================== ОПЦИИ ====================
# Сохранять промежуточные результаты
SAVE_INTERMEDIATE = True

# Verbose режим
VERBOSE = True

# Создать HTML отчет
GENERATE_HTML_REPORT = True

# Seed для воспроизводимости
RANDOM_SEED = 42
