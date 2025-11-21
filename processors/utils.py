import os
import pandas as pd
from tqdm import tqdm

# ==============================================================================
# 1. ОБЩАЯ КОДОВАЯ БАЗА И УТИЛИТЫ
# ==============================================================================

class TaxonomyManager:
    """
    Класс для управления единым файлом таксономии.
    Гарантирует уникальность видов по научному названию.
    """
    def __init__(self, taxonomy_path):
        self.path = taxonomy_path
        self.df = None
        self.load()

    def load(self):
        """Загружает таксономию из файла или создает новую."""
        if os.path.exists(self.path) and os.path.getsize(self.path) > 0:
            try:
                self.df = pd.read_csv(self.path)
                for col in ['primary_label', 'SCI_NAME', 'PRIMARY_COM_NAME']:
                    if col not in self.df.columns: self.df[col] = None
            except pd.errors.EmptyDataError:
                self.df = pd.DataFrame(columns=['primary_label', 'SCI_NAME', 'PRIMARY_COM_NAME'])
        else:
            self.df = pd.DataFrame(columns=['primary_label', 'SCI_NAME', 'PRIMARY_COM_NAME'])
        
        self.df['SCI_NAME'] = self.df['SCI_NAME'].astype(str).str.lower().str.strip()
        self.df['primary_label'] = self.df['primary_label'].astype(str)
        print(f"Таксономия загружена. Всего {len(self.df)} уникальных видов.")

    def save(self):
        """Сохраняет DataFrame таксономии в файл."""
        self.df.drop_duplicates(subset=['SCI_NAME'], keep='first', inplace=True)
        self.df.sort_values(by='primary_label', inplace=True)
        self.df.to_csv(self.path, index=False)
        print(f"Таксономия сохранена. Всего {len(self.df)} уникальных видов.")

    def get_or_create_label(self, sci_name, primary_code=None, com_name=None):
        """
        Ищет вид по научному имени. Если находит - возвращает его primary_label.
        Если нет - создает новый, добавляет в DataFrame и возвращает новый label.
        """
        sci_name_lower = str(sci_name).lower().strip()
        if not sci_name_lower or sci_name_lower == 'nan':
            return None

        existing = self.df[self.df['SCI_NAME'] == sci_name_lower]
        if not existing.empty:
            return existing.iloc[0]['primary_label']

        new_label = str(primary_code) if primary_code and isinstance(primary_code, str) and ' ' not in primary_code else \
                    f"{sci_name.split(' ')[0][:3].lower()}{sci_name.split(' ')[1][:3].lower()}" if ' ' in sci_name else sci_name[:6].lower()
        
        while new_label in self.df['primary_label'].values:
            new_label += "_new"

        new_row = {'primary_label': new_label, 'SCI_NAME': sci_name_lower, 'PRIMARY_COM_NAME': com_name}
        self.df = pd.concat([self.df, pd.DataFrame([new_row])], ignore_index=True)
        tqdm.write(f"  -> Добавлен новый вид в таксономию: {new_label} ({sci_name})")
        return new_label

def setup_directories(root_path):
    """Создает 5 категорий папок и общую папку для метаданных."""
    print("--- Создание структуры директорий ---")
    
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

def verify_step(category_path, check_audio=True): # Добавили флаг check_audio
    """Верификация шага: проверяет целостность данных в папке категории."""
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

def update_metadata(category_path, new_metadata_list):
    """Безопасно создает или дописывает данные в metadata.csv"""
    metadata_path = os.path.join(category_path, 'metadata.csv')
    new_df = pd.DataFrame(new_metadata_list)
    
    if os.path.exists(metadata_path):
        existing_df = pd.read_csv(metadata_path)
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined_df = new_df
        
    combined_df.drop_duplicates(subset=['filename'], keep='last', inplace=True)
    combined_df.to_csv(metadata_path, index=False)