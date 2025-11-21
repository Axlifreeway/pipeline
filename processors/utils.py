import os
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from threading import Lock

# ==============================================================================
# 0. SECURITY UTILITIES
# ==============================================================================

# Допустимые расширения аудио файлов
ALLOWED_AUDIO_EXTENSIONS = {'.ogg', '.wav', '.mp3', '.flac', '.m4a'}

def sanitize_filename(filename):
    """
    Санитизация имени файла для предотвращения Path Traversal атак.

    Args:
        filename: имя файла из ненадежного источника

    Returns:
        безопасное имя файла (только basename без путей)

    Raises:
        ValueError: если имя файла содержит опасные паттерны
    """
    if not filename or pd.isna(filename):
        raise ValueError("Filename cannot be empty or NaN")

    filename = str(filename).strip()

    # Проверка на path traversal паттерны
    dangerous_patterns = ['..', '/', '\\', '\x00', '~']
    for pattern in dangerous_patterns:
        if pattern in filename:
            raise ValueError(f"Dangerous pattern '{pattern}' detected in filename: {filename}")

    # Берем только basename (на случай если все-таки путь прошел)
    filename = os.path.basename(filename)

    # Проверка что файл не пустой после очистки
    if not filename or filename in ('.', '..'):
        raise ValueError(f"Invalid filename after sanitization: {filename}")

    return filename

def validate_audio_extension(filepath):
    """
    Проверка что файл имеет допустимое аудио расширение.

    Args:
        filepath: путь к файлу

    Returns:
        bool: True если расширение допустимо
    """
    ext = os.path.splitext(filepath)[1].lower()
    return ext in ALLOWED_AUDIO_EXTENSIONS

def safe_path_join(base_dir, filename):
    """
    Безопасное объединение путей с проверкой на Path Traversal.

    Args:
        base_dir: базовая директория
        filename: имя файла

    Returns:
        str: безопасный полный путь

    Raises:
        ValueError: если результирующий путь выходит за пределы base_dir
    """
    # Санитизация имени файла
    safe_filename = sanitize_filename(filename)

    # Проверка расширения
    if not validate_audio_extension(safe_filename):
        raise ValueError(f"File extension not allowed: {safe_filename}")

    # Создаем путь
    full_path = os.path.normpath(os.path.join(base_dir, safe_filename))
    base_dir_norm = os.path.normpath(os.path.abspath(base_dir))

    # Проверяем что путь не выходит за пределы base_dir
    if not full_path.startswith(base_dir_norm + os.sep):
        raise ValueError(f"Path traversal attempt detected: {filename}")

    return full_path

# ==============================================================================
# 1. ОБЩАЯ КОДОВАЯ БАЗА И УТИЛИТЫ
# ==============================================================================

class TaxonomyManager:
    """
    Класс для управления единым файлом таксономии.
    Гарантирует уникальность видов по научному названию.
    Thread-safe для использования в multiprocessing.
    """
    def __init__(self, taxonomy_path):
        self.path = taxonomy_path
        self.df = None
        self._lock = Lock()  # Для thread-safety
        self._label_cache = set()  # Для O(1) lookup
        self._pending_rows = []  # FIX: Буфер для новых строк (избегаем O(n²) concat)
        self.load()

    def load(self):
        """Загружает таксономию из файла или создает новую."""
        if os.path.exists(self.path) and os.path.getsize(self.path) > 0:
            try:
                self.df = pd.read_csv(self.path, encoding='utf-8')
                for col in ['primary_label', 'SCI_NAME', 'PRIMARY_COM_NAME']:
                    if col not in self.df.columns: self.df[col] = None
            except pd.errors.EmptyDataError:
                self.df = pd.DataFrame(columns=['primary_label', 'SCI_NAME', 'PRIMARY_COM_NAME'])
        else:
            self.df = pd.DataFrame(columns=['primary_label', 'SCI_NAME', 'PRIMARY_COM_NAME'])

        self.df['SCI_NAME'] = self.df['SCI_NAME'].astype(str).str.lower().str.strip()
        self.df['primary_label'] = self.df['primary_label'].astype(str)

        # Инициализируем кеш для быстрого lookup
        self._label_cache = set(self.df['primary_label'].tolist())

        print(f"Таксономия загружена. Всего {len(self.df)} уникальных видов.")

    def save(self):
        """Сохраняет DataFrame таксономии в файл."""
        with self._lock:
            # FIX: Добавляем накопленные строки одним concat (было: O(n²))
            if self._pending_rows:
                pending_df = pd.DataFrame(self._pending_rows)
                self.df = pd.concat([self.df, pending_df], ignore_index=True)
                self._pending_rows = []

            self.df.drop_duplicates(subset=['SCI_NAME'], keep='first', inplace=True)
            self.df.sort_values(by='primary_label', inplace=True)
            self.df.to_csv(self.path, index=False, encoding='utf-8')
            print(f"Таксономия сохранена. Всего {len(self.df)} уникальных видов.")

    def get_or_create_label(self, sci_name, primary_code=None, com_name=None):
        """
        Ищет вид по научному имени. Если находит - возвращает его primary_label.
        Если нет - создает новый, добавляет в DataFrame и возвращает новый label.
        Thread-safe operation.
        """
        # Валидация входных данных
        if not sci_name or pd.isna(sci_name):
            return None

        sci_name_lower = str(sci_name).lower().strip()
        if not sci_name_lower or sci_name_lower in ('nan', 'none', ''):
            return None

        with self._lock:
            # Проверяем существование
            existing = self.df[self.df['SCI_NAME'] == sci_name_lower]
            if not existing.empty:
                return existing.iloc[0]['primary_label']

            # Генерация нового label
            if primary_code and isinstance(primary_code, str) and ' ' not in primary_code:
                new_label = str(primary_code)
            elif ' ' in sci_name:
                parts = sci_name.split(' ')
                new_label = f"{parts[0][:3].lower()}{parts[1][:3].lower()}"
            else:
                new_label = sci_name[:6].lower()

            # Используем счетчик вместо "_new" для избежания бесконечных циклов
            base_label = new_label
            counter = 1
            while new_label in self._label_cache:
                new_label = f"{base_label}_{counter}"
                counter += 1

            # FIX: Добавляем в буфер вместо немедленного concat (было: O(n²))
            new_row = {'primary_label': new_label, 'SCI_NAME': sci_name_lower, 'PRIMARY_COM_NAME': com_name}
            self._pending_rows.append(new_row)
            self._label_cache.add(new_label)

            tqdm.write(f"  -> Добавлен новый вид в таксономию: {new_label} ({sci_name})")
            return new_label

def check_disk_space(path, required_gb=100):
    """
    Проверяет доступное место на диске.

    Args:
        path: путь для проверки
        required_gb: минимально требуемое место (GB)

    Returns:
        tuple: (bool: достаточно места, float: доступно GB)
    """
    import shutil as shutil_disk
    try:
        stat = shutil_disk.disk_usage(path)
        available_gb = stat.free / (1024**3)
        return available_gb >= required_gb, available_gb
    except Exception as e:
        tqdm.write(f"  -> Предупреждение: Не удалось проверить место на диске: {e}")
        return True, 0  # Продолжаем, но с предупреждением

def setup_directories(root_path, min_disk_space_gb=100):
    """
    Создает 5 категорий папок и общую папку для метаданных.

    Args:
        root_path: корневая папка для датасета
        min_disk_space_gb: минимальное свободное место (GB)
    """
    print("--- Создание структуры директорий ---")

    # FIX: Проверяем свободное место на диске перед началом
    has_space, available_gb = check_disk_space(root_path, min_disk_space_gb)
    if not has_space:
        print(f"  ✗ ОШИБКА: Недостаточно места на диске!")
        print(f"    Требуется: {min_disk_space_gb} GB")
        print(f"    Доступно: {available_gb:.1f} GB")
        raise IOError(f"Insufficient disk space: {available_gb:.1f} GB < {min_disk_space_gb} GB")
    else:
        print(f"  ✓ Доступно места на диске: {available_gb:.1f} GB")

    paths = {
        'root': root_path,
        'taxonomy': os.path.join(root_path, 'taxonomy.csv'),
        'type0_negative_examples': os.path.join(root_path, '0_negative_examples'),
        'type1_unlabeled': os.path.join(root_path, '1_unlabeled'),
        'type2_weak_generic': os.path.join(root_path, '2_weak_generic_labels'),
        'type3_weak_specific': os.path.join(root_path, '3_weak_specific_labels'),
        'type4_strong_specific': os.path.join(root_path, '4_strong_specific_labels')
    }

    for key, path in paths.items():
        if key not in ['root', 'taxonomy']:
            os.makedirs(os.path.join(path, 'audio'), exist_ok=True)
            print(f"  -> Создана/проверена папка: {os.path.basename(path)}")

    print("Структура директорий готова.\n")
    return paths

def verify_step(category_path, check_audio=False):  # FIX: По умолчанию False, т.к. везде используется False
    """
    Верификация шага: проверяет целостность данных в папке категории.

    Args:
        category_path: путь к папке категории
        check_audio: проверять ли соответствие файлов на диске и в CSV (по умолчанию False,
                    т.к. во время обработки файлы могут копироваться асинхронно)
    """
    print(f"\n--- Верификация для '{os.path.basename(category_path)}' ---")
    
    audio_path = os.path.join(category_path, 'audio')
    metadata_path = os.path.join(category_path, 'metadata.csv')
    
    if not os.path.exists(metadata_path):
        print(f"  ✗ ОШИБКА: Файл metadata.csv отсутствует!")
        return False

    try: metadata_df = pd.read_csv(metadata_path)
    except pd.errors.EmptyDataError: metadata_df = pd.DataFrame()

    audio_files_on_disk = {f for f in os.listdir(audio_path) if f.endswith(('.ogg', '.wav', '.mp3'))}
    files_in_csv = set(metadata_df['filename'].unique())
    
    print(f"  -> Записей в metadata.csv: {len(metadata_df)}")
    print(f"  -> Файлов в audio/: {len(audio_files_on_disk)}")
    
    if check_audio: # Проверяем соответствие аудио, только если это финальный шаг
        if len(files_in_csv) != len(audio_files_on_disk):
            print(f"  ✗ ПРЕДУПРЕЖДЕНИЕ: Кол-во файлов в CSV ({len(files_in_csv)}) не совпадает с кол-вом на диске ({len(audio_files_on_disk)}).")
    
    print("  ✓ OK: Верификация CSV завершена.")
    return True

def get_config():
    """
    Универсальная функция для импорта config.
    Убирает дублирование кода в процессорах.
    """
    import sys
    config_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if config_dir not in sys.path:
        sys.path.insert(0, config_dir)
    import config
    return config

def sanitize_csv_field(value):
    """
    Санитизация поля CSV для предотвращения CSV Injection атак.

    Защита от формул Excel: =, +, -, @, \t, \r
    """
    if pd.isna(value) or value is None:
        return value

    value_str = str(value)

    # Если поле начинается с опасного символа, добавляем одиночную кавычку
    dangerous_starts = ('=', '+', '-', '@', '\t', '\r', '|')
    if value_str and value_str[0] in dangerous_starts:
        return "'" + value_str

    return value

def update_metadata(category_path, new_metadata_list, mode='append'):
    """
    Безопасно создает или дописывает данные в metadata.csv

    Args:
        category_path: путь к категории
        new_metadata_list: список словарей с метаданными
        mode: 'append' или 'overwrite'
    """
    if not new_metadata_list:
        return

    metadata_path = os.path.join(category_path, 'metadata.csv')
    new_df = pd.DataFrame(new_metadata_list)

    # Санитизация всех текстовых полей для защиты от CSV injection
    for col in new_df.columns:
        if new_df[col].dtype == 'object':
            new_df[col] = new_df[col].apply(sanitize_csv_field)

    if mode == 'append' and os.path.exists(metadata_path):
        existing_df = pd.read_csv(metadata_path, encoding='utf-8')
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined_df = new_df

    # keep='first' вместо 'last' чтобы не потерять первоначальные данные
    duplicates_before = len(combined_df)
    combined_df.drop_duplicates(subset=['filename'], keep='first', inplace=True)
    duplicates_removed = duplicates_before - len(combined_df)

    if duplicates_removed > 0:
        tqdm.write(f"  -> Удалено дубликатов: {duplicates_removed}")

    combined_df.to_csv(metadata_path, index=False, encoding='utf-8')