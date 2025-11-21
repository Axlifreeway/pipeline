"""
Конфигурация для пайплайна обработки датасетов
"""
import os

# ==================== РЕЖИМ РАБОТЫ ====================

# ТЕСТОВЫЙ РЕЖИМ - обрабатывать только часть данных для быстрой проверки
TEST_MODE = True  # Измените на False для обработки всех данных

# Лимиты файлов в тестовом режиме (для каждого датасета)
# Общий лимит: 30,000 файлов (скорректировано под реальные данные)
#
# Реальное количество файлов в датасетах:
# BirdCLEF: train=146,774, soundscapes=9,746, unlabeled=8,444, other=916
# FSD50K: dev=1,189, eval=540
# DCASE: training=167, validation=10
# Xeno-Canto: 145,119
TEST_LIMITS = {
    'birdclef': 10000,              # Из 146,774 файлов
    'birdclef_soundscapes': 1000,   # Из 9,746 файлов
    'birdclef_unlabeled': 1000,     # Из 8,444 файлов
    'birdclef_other': 900,          # Из 916 файлов (почти все)

    'fsd50k_dev': 1189,             # Все доступные (1,189)
    'fsd50k_eval': 540,             # Все доступные (540)

    'dcase_birds': 100,             # Из ~167 файлов Training Set
    'dcase_other': 50,              # Из ~167 файлов Training Set

    'xenocanto': 15221,             # Из 145,119 файлов
    # ИТОГО: 10000+1000+1000+900+1189+540+100+50+15221 = 30,000
}

# ==================== ПУТИ ====================

HOME_DIR = os.path.expanduser('~')

# Главная папка для всех исходных датасетов
SOURCE_DATA_ROOT = HOME_DIR

# Главная папка, куда будет собран итоговый датасет
FINAL_DATASET_ROOT = os.path.join(HOME_DIR, 'FINAL_DATASET')

# ==================== ПУТИ К ДАТАСЕТАМ ====================

# BirdCLEF - уже объединенные данные с 2021-2025 годов
BIRDCLEF_CONFIG = {
    'base_path': os.path.join(SOURCE_DATA_ROOT, 'BirdCLEF_Merged'),
    'train_audio': 'merged_train_audio',
    'metadata_csv': os.path.join('merged_metadata', 'merged_train_metadata.csv'),
    'taxonomy_csv': os.path.join('merged_metadata', 'merged_taxonomy.csv'),  # опционально

    # Soundscapes с временными метками (типа 4)
    'labeled_soundscapes': {
        'audio': os.path.join('merged_labeled_soundscapes', 'audio'),
        'labels': os.path.join('merged_labeled_soundscapes', 'labels'),
    },

    # Unlabeled soundscapes (тип 1)
    'unlabeled_soundscapes': 'merged_unlabeled_soundscapes',

    # Other classes 2025 (не-птицы, тип 0)
    'other_classes': {
        'audio': os.path.join('other_classes_2025', 'audio'),
        'metadata': os.path.join('other_classes_2025', 'metadata.csv'),
    }
}

# FSD50K
FSD50K_CONFIG = {
    'base_path': os.path.join(SOURCE_DATA_ROOT, 'FSD50K_birds', 'FSD50K_birds'),
    'ground_truth_dir': 'ground_truth',
    'dev_audio': 'dev_audio',
    'eval_audio': 'eval_audio',
    'dev_csv': os.path.join('ground_truth', 'dev.csv'),
    'eval_csv': os.path.join('ground_truth', 'eval.csv'),
}

# DCASE 2024 Task 5
DCASE_CONFIG = {
    'base_path': os.path.join(SOURCE_DATA_ROOT, 'DCASE2024Task5_birds', 'DCASE2024Task5_birds'),
    'dev_set_path': 'Development_Set',
    'training_set': os.path.join('Development_Set', 'Training_Set'),
    'validation_set': os.path.join('Development_Set', 'Validation_Set'),
    'training_classes_csv': 'DCASE2024_task5_training_set_classes.csv',
    'validation_classes_csv': 'DCASE2024_task5_validation_set_classes.csv',

    # Папки с птицами и другими животными
    'bird_folders': {'BV', 'JD', 'WMW', 'PB', 'PB24'},
    'other_folders': {'HT', 'MT', 'HB', 'ME', 'RD', 'PW'},
}

# Xeno-Canto
XENOCANTO_CONFIG = {
    'base_path': os.path.join(SOURCE_DATA_ROOT, 'xeno_canto_downloads'),
    'audio_dir': 'audio',
    'metadata_csv': 'downloaded_metadata.csv',
    'taxonomy_csv': 'downloaded_taxonomy.csv',  # опционально
}

# ==================== ПАРАМЕТРЫ ОБРАБОТКИ ====================

# Целевая частота дискретизации (для ресемплинга в DCASE)
TARGET_SAMPLE_RATE = 32000

# FIX: Убираем магические числа - добавляем константу
# Размер окна для soundscape segments (секунды)
SOUNDSCAPE_WINDOW_SEC = 5

# FSD50K - метки для определения птиц
FSD50K_BIRD_LABELS = {
    'Bird',
    'Bird_vocalization_and_bird_call_and_bird_song',
    'Chirp_and_tweet'
}

# ==================== ВЕРБОЗНОСТЬ ====================

# Показывать подробный вывод
VERBOSE = True

# Показывать прогресс-бары
SHOW_PROGRESS = True

# ==================== ВАЛИДАЦИЯ ====================

# Проверять существование аудио файлов при верификации
VERIFY_AUDIO_EXISTS = True

# Останавливать процесс при критических ошибках
STOP_ON_ERROR = False
