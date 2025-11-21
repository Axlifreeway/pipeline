import os
import shutil
import pandas as pd
from tqdm import tqdm

from .utils import update_metadata, verify_step, safe_path_join, sanitize_filename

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

        df = pd.read_csv(metadata_path, encoding='utf-8')

        # В тестовом режиме берем только часть
        if config.TEST_MODE:
            limit = config.TEST_LIMITS.get(f'fsd50k_{split}', 200)
            print(f"  -> ТЕСТОВЫЙ РЕЖИМ: Обрабатываем {limit} из {len(df)} файлов")
            df = df.head(limit)

        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Обработка {split} set"):
            try:
                original_fname = sanitize_filename(str(row['fname']) + '.wav')
                labels = set(str(row['labels']).split(','))

                source_file = safe_path_join(audio_path, original_fname)
                if not os.path.exists(source_file):
                    continue

                # Определяем, относится ли запись к птицам
                is_bird = any(bird_label in labels for bird_label in target_bird_labels)

                # Безопасное имя без расширения
                fname_no_ext = os.path.splitext(original_fname)[0]
                new_filename = f"fsd_{split}_{fname_no_ext}.wav"

                if is_bird:
                    # Это категория 2
                    dest_folder = os.path.join(dest_paths['type2_weak_generic'], 'audio')

                    # FIX: Собираем primary_labels из таксономии (было: labels терялись)
                    primary_labels = []
                    for label in labels:
                        if "Bird" in label:
                            primary_label = taxonomy_manager.get_or_create_label(sci_name=label, com_name=label)
                            if primary_label:
                                primary_labels.append(primary_label)

                    type2_meta.append({
                        'filename': new_filename,
                        'original_fname': fname_no_ext,
                        'labels': row['labels'],
                        'primary_labels': ','.join(primary_labels) if primary_labels else None,
                        'source_dataset': f'FSD50K_{split}'
                    })
                else:
                    # Это категория 0
                    dest_folder = os.path.join(dest_paths['type0_negative_examples'], 'audio')
                    type0_meta.append({
                        'filename': new_filename,
                        'original_fname': fname_no_ext,
                        'labels': row['labels'],
                        'source_dataset': f'FSD50K_{split}'
                    })

                # Копируем файл
                dest_file = os.path.join(dest_folder, new_filename)
                shutil.copy2(source_file, dest_file)
            except (ValueError, OSError) as e:
                tqdm.write(f"  -> Ошибка обработки {row.get('fname', 'unknown')}: {e}")
                continue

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

