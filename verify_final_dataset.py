import os
import pandas as pd

# --- НАСТРОЙКИ ---
# Путь к вашему итоговому, полностью собранному датасету
# FIX: Убираем hardcoded Windows path
HOME_DIR = os.path.expanduser('~')
FINAL_DATASET_ROOT = os.path.join(HOME_DIR, 'FINAL_DATASET')
# ------------------

def verify_category(category_path):
    """
    Выполняет детальную проверку целостности для одной папки-категории.
    """
    category_name = os.path.basename(category_path)
    print(f"\n--- Верификация категории: '{category_name}' ---")
    
    # 1. Проверка наличия папки audio и файла metadata.csv
    audio_path = os.path.join(category_path, 'audio')
    metadata_path = os.path.join(category_path, 'metadata.csv')
    
    if not os.path.exists(audio_path) or not os.path.exists(metadata_path):
        print(f"  ✗ ОШИБКА: Отсутствует папка 'audio' или файл 'metadata.csv'.")
        return False, 0, 0

    # 2. Загрузка данных
    try:
        metadata_df = pd.read_csv(metadata_path, encoding='utf-8')
        # Убираем возможные пустые строки, если файл был создан, но не заполнен
        if metadata_df.empty:
            print("  - Файл metadata.csv пуст.")

    except pd.errors.EmptyDataError:
        metadata_df = pd.DataFrame(columns=['filename'])
        print("  - Файл metadata.csv пуст.")
        
    audio_files_on_disk = {f for f in os.listdir(audio_path) if f.endswith(('.ogg', '.wav', '.mp3'))}
    files_in_csv = set(metadata_df['filename'].unique())
    
    num_meta_rows = len(metadata_df)
    num_audio_files = len(audio_files_on_disk)

    print(f"  -> Записей в metadata.csv: {num_meta_rows}")
    print(f"  -> Файлов в audio/: {num_audio_files}")
    
    # 3. Проверка соответствия
    is_ok = True
    
    # Записи в CSV без файлов
    missing_files = files_in_csv - audio_files_on_disk
    if missing_files:
        print(f"  ✗ ОШИБКА: {len(missing_files)} файлов указаны в CSV, но отсутствуют на диске.")
        is_ok = False
        
    # Файлы на диске без записей в CSV
    orphan_files = audio_files_on_disk - files_in_csv
    if orphan_files:
        print(f"  ✗ ОШИБКА: {len(orphan_files)} 'файлов-сирот' на диске не описаны в CSV.")
        is_ok = False
        
    if is_ok:
        print("  ✓ OK: Целостность аудио и метаданных подтверждена.")
        
    return is_ok, num_meta_rows, num_audio_files

def verify_final_dataset():
    """Главная функция для полной верификации итогового датасета."""
    print("="*60)
    print("НАЧАЛО ПОЛНОЙ ВЕРИФИКАЦИИ ИТОГОВОГО ДАТАСЕТА")
    print("="*60)

    # 1. Проверка структуры
    print("\n[1] Проверка общей структуры директорий...")
    taxonomy_path = os.path.join(FINAL_DATASET_ROOT, 'taxonomy.csv')
    category_names = [
        '0_negative_examples', '1_unlabeled', '2_weak_generic_labels',
        '3_weak_specific_labels', '4_strong_specific_labels'
    ]
    
    if not os.path.exists(taxonomy_path):
        print(f"  ✗ ОШИБКА: Главный файл таксономии не найден: {taxonomy_path}")
        return

    print("  ✓ OK: Файл таксономии на месте.")
    
    category_paths = {}
    for name in category_names:
        path = os.path.join(FINAL_DATASET_ROOT, name)
        if not os.path.exists(path):
            print(f"  ✗ ОШИБКА: Папка категории не найдена: {path}")
            return
        category_paths[name] = path
    
    print("  ✓ OK: Все 5 папок категорий на месте.")

    # 2. Поочередная верификация каждой категории
    all_ok = True
    total_files = 0
    total_events = 0 # Для сильных меток одна запись - одно событие
    
    for name, path in category_paths.items():
        is_category_ok, num_rows, num_files = verify_category(path)
        all_ok = all_ok and is_category_ok
        total_files += num_files
        total_events += num_rows

    # 3. Верификация таксономии
    print("\n--- Верификация файла таксономии ---")
    taxonomy_df = pd.read_csv(taxonomy_path, encoding='utf-8')
    
    # 3.1. Проверка на дубликаты
    label_dupes = taxonomy_df[taxonomy_df['primary_label'].duplicated()]
    sci_name_dupes = taxonomy_df[taxonomy_df['SCI_NAME'].astype(str).str.lower().duplicated() & taxonomy_df['SCI_NAME'].notna()]
    
    if not label_dupes.empty:
        print(f"  ✗ ОШИБКА: Найдены дубликаты 'primary_label' в таксономии: {label_dupes['primary_label'].tolist()}")
        all_ok = False
    else:
        print("  ✓ OK: Дубликатов 'primary_label' не найдено.")
        
    if not sci_name_dupes.empty:
        print(f"  ✗ ОШИБКА: Найдены дубликаты 'SCI_NAME' в таксономии: {sci_name_dupes['SCI_NAME'].tolist()}")
        all_ok = False
    else:
        print("  ✓ OK: Дубликатов 'SCI_NAME' не найдено.")

    # 3.2. Проверка согласованности с метаданными
    print("\n--- Проверка согласованности меток с таксономией ---")
    all_labels_in_metadata = set()
    # Собираем метки только из тех категорий, где они есть (3 и 4)
    for cat_name in ['3_weak_specific_labels', '4_strong_specific_labels']:
        meta_path = os.path.join(category_paths[cat_name], 'metadata.csv')
        if os.path.exists(meta_path):
            try:
                df = pd.read_csv(meta_path, encoding='utf-8')
                if 'primary_label' in df.columns:
                    all_labels_in_metadata.update(df['primary_label'].dropna().astype(str).unique())
            except pd.errors.EmptyDataError:
                continue

    labels_in_taxonomy = set(taxonomy_df['primary_label'].dropna().astype(str).unique())
    missing_from_taxonomy = all_labels_in_metadata - labels_in_taxonomy

    if not missing_from_taxonomy:
        print("  ✓ OK: Все метки из метаданных присутствуют в таксономии.")
    else:
        print(f"  ✗ ОШИБКА: {len(missing_from_taxonomy)} меток используются в метаданных, но отсутствуют в таксономии!")
        print(f"    Примеры: {list(missing_from_taxonomy)[:10]}")
        all_ok = False

    # --- Финальный отчет ---
    print("\n" + "="*60)
    print("РЕЗУЛЬТАТЫ ВЕРИФИКАЦИИ")
    print("="*60)
    if all_ok:
        print("  🎉🎉🎉 ПОЗДРАВЛЯЕМ! Все проверки пройдены успешно! 🎉🎉🎉")
    else:
        print("  ⚠️ ВНИМАНИЕ! Обнаружены ошибки или несоответствия. Просмотрите лог выше.")
        
    print("\n--- Итоговая статистика ---")
    print(f"  -> Общее количество аудиофайлов: {total_files}")
    print(f"  -> Общее количество событий/записей в метаданных: {total_events}")
    print(f"  -> Общее количество уникальных видов в таксономии: {len(taxonomy_df)}")
    print("="*60)

if __name__ == '__main__':
    verify_final_dataset()