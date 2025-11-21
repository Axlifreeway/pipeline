import os
import shutil
import pandas as pd
from tqdm import tqdm

from .utils import update_metadata, verify_step

def process_fsd50k(source_root, dest_paths, taxonomy_manager, config=None):
    """
    Обрабатывает полный датасет FSD50K, разделяя его на "птиц" (тип 2)
    и "не-птиц" (тип 0 - негативные примеры).
    """
    print("\n" + "="*60)
    print("НАЧАЛО ОБРАБОТКИ ДАННЫХ FSD50K")
    print("="*60)

    # Импортируем конфигурацию
    if config is None:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import config

    fsd50k_config = config.FSD50K_CONFIG
    fsd50k_path = fsd50k_config['base_path']

    if not os.path.exists(fsd50k_path):
        print(f"  -> Папка FSD50K не найдена: {fsd50k_path}. Пропускаю шаг.")
        return False

    target_bird_labels = config.FSD50K_BIRD_LABELS

    type0_meta = []
    type2_meta = []

    # Обрабатываем оба сплита: dev и eval
    for split in ['dev', 'eval']:
        print(f"\n--- Анализ FSD50K {split} set ---")

        metadata_path = os.path.join(fsd50k_path, fsd50k_config['ground_truth_dir'], f'{split}.csv')
        audio_path = os.path.join(fsd50k_path, f'{split}_audio')

        if not os.path.exists(metadata_path) or not os.path.exists(audio_path):
            print(f"  -> Предупреждение: Не найдены файлы для FSD50K {split} set. Пропускаю.")
            continue

        df = pd.read_csv(metadata_path)

        # В тестовом режиме берем только часть
        if config.TEST_MODE:
            limit = config.TEST_LIMITS.get(f'fsd50k_{split}', 200)
            print(f"  -> ТЕСТОВЫЙ РЕЖИМ: Обрабатываем {limit} из {len(df)} файлов")
            df = df.head(limit)
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Обработка {split} set"):
            original_fname = row['fname']
            labels = set(row['labels'].split(','))
            
            source_file = os.path.join(audio_path, f"{original_fname}.wav")
            if not os.path.exists(source_file):
                continue

            # Определяем, относится ли запись к птицам
            is_bird = any(bird_label in labels for bird_label in target_bird_labels)

            if is_bird:
                # Это категория 2
                dest_folder = os.path.join(dest_paths['type2_weak_generic'], 'audio')
                new_filename = f"fsd_{split}_{original_fname}.wav"
                
                # Добавляем в таксономию, если есть новые общие классы
                for label in labels:
                    if "Bird" in label:
                        taxonomy_manager.get_or_create_label(sci_name=label, com_name=label)
                
                type2_meta.append({
                    'filename': new_filename,
                    'original_fname': original_fname,
                    'labels': row['labels'],
                    'source_dataset': f'FSD50K_{split}'
                })
            else:
                # Это категория 0
                dest_folder = os.path.join(dest_paths['type0_negative_examples'], 'audio')
                new_filename = f"fsd_{split}_{original_fname}.wav"
                type0_meta.append({
                    'filename': new_filename,
                    'original_fname': original_fname,
                    'labels': row['labels'],
                    'source_dataset': f'FSD50K_{split}'
                })
            
            # Копируем файл
            shutil.copy2(source_file, os.path.join(dest_folder, new_filename))

    # --- Финализация и верификация ---
    print("\n--- Сохранение метаданных и верификация для FSD50K ---")
    
    # Дописываем данные в существующие файлы метаданных (или создаем новые)
    if type0_meta:
        update_metadata(dest_paths['type0_negative_examples'], type0_meta)
        verify_step(dest_paths['type0_negative_examples'], check_audio=False) # Проверяем только CSV
        
    if type2_meta:
        update_metadata(dest_paths['type2_weak_generic'], type2_meta)
        verify_step(dest_paths['type2_weak_generic'], check_audio=False)

    print("\nОбработка FSD50K завершена.")
    return True

