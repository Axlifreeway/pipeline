import os
import shutil
import pandas as pd
from tqdm import tqdm

from .utils import update_metadata, verify_step, safe_path_join, sanitize_filename

# ==============================================================================
# 2. ОБРАБОТЧИК ДЛЯ BIRDCLEF (ОБЪЕДИНЕННАЯ ВЕРСИЯ 2021-2025)
# ==============================================================================

def process_birdclef(source_root, dest_paths, taxonomy_manager, config=None):
    """
    Обрабатывает объединенный датасет BirdCLEF (2021-2025) и распределяет файлы по категориям.

    Структура:
    - BirdCLEF_Merged/merged_train_audio/ - основные аудио (тип 3)
    - BirdCLEF_Merged/merged_labeled_soundscapes/ - soundscapes с метками (тип 4)
    - BirdCLEF_Merged/merged_unlabeled_soundscapes/ - без разметки (тип 1)
    - BirdCLEF_Merged/other_classes_2025/ - не-птицы (тип 0)
    """
    print("\n" + "="*60)
    print("НАЧАЛО ОБРАБОТКИ ДАННЫХ BIRDCLEF MERGED (2021-2025)")
    print("="*60)

    # Импортируем конфигурацию
    if config is None:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import config

    birdclef_config = config.BIRDCLEF_CONFIG
    base_path = birdclef_config['base_path']

    if not os.path.exists(base_path):
        print(f"  -> Папка BirdCLEF_Merged не найдена: {base_path}. Пропускаю шаг.")
        return False

    type0_meta, type1_meta, type3_meta, type4_meta = [], [], [], []

    # ============================================================================
    # 1. ОБРАБОТКА ОСНОВНЫХ TRAIN AUDIO (ТИП 3 - WEAK SPECIFIC LABELS)
    # ============================================================================
    meta_path = os.path.join(base_path, birdclef_config['metadata_csv'])
    audio_path = os.path.join(base_path, birdclef_config['train_audio'])

    if os.path.exists(meta_path) and os.path.exists(audio_path):
        print(f"\n--- Обработка merged_train_audio (тип 3) ---")
        df = pd.read_csv(meta_path, low_memory=False, encoding='utf-8')
        df.drop_duplicates(subset=['filename'], inplace=True, keep='first')

        # В тестовом режиме берем только часть
        if config.TEST_MODE:
            limit = config.TEST_LIMITS.get('birdclef', 500)
            print(f"  -> ТЕСТОВЫЙ РЕЖИМ: Обрабатываем {limit} из {len(df)} файлов")
            df = df.head(limit)

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Копирование train audio"):
            try:
                # Безопасная обработка filename
                filename = sanitize_filename(row['filename'])
                original_filepath = safe_path_join(audio_path, filename)

                if not os.path.exists(original_filepath):
                    continue

                # Новое имя файла с префиксом bc_
                new_filename = f"bc_{filename}"

                # Безопасное копирование в type3
                dest_file = os.path.join(dest_paths['type3_weak_specific'], 'audio', new_filename)
                shutil.copy2(original_filepath, dest_file)
            except (ValueError, OSError) as e:
                tqdm.write(f"  -> Ошибка обработки {row.get('filename', 'unknown')}: {e}")
                continue

            # Получаем метку из таксономии
            label = taxonomy_manager.get_or_create_label(
                sci_name=row.get('scientific_name'),
                primary_code=row.get('primary_label'),
                com_name=row.get('common_name')
            )

            # Сохраняем метаданные
            year = row.get('year', 'unknown')
            type3_meta.append({
                'filename': new_filename,
                'primary_label': label,
                'source_dataset': f"BirdCLEF_{year}",
                'latitude': row.get('latitude'),
                'longitude': row.get('longitude'),
                'rating': row.get('rating')
            })

    # ============================================================================
    # 2. ОБРАБОТКА LABELED SOUNDSCAPES (ТИП 4 - STRONG SPECIFIC LABELS)
    # ============================================================================
    soundscapes_audio_path = os.path.join(base_path, birdclef_config['labeled_soundscapes']['audio'])
    soundscapes_labels_path = os.path.join(base_path, birdclef_config['labeled_soundscapes']['labels'])

    if os.path.exists(soundscapes_audio_path) and os.path.exists(soundscapes_labels_path):
        print(f"\n--- Обработка labeled soundscapes (тип 4) ---")

        label_files = [f for f in os.listdir(soundscapes_labels_path) if f.endswith('.csv')]

        # В тестовом режиме берем только часть
        if config.TEST_MODE:
            limit = config.TEST_LIMITS.get('birdclef_soundscapes', 50)
            print(f"  -> ТЕСТОВЫЙ РЕЖИМ: Обрабатываем {limit} из {len(label_files)} soundscapes")
            label_files = label_files[:limit]

        for label_file in tqdm(label_files, desc="Копирование soundscapes"):
            try:
                labels_df = pd.read_csv(os.path.join(soundscapes_labels_path, label_file), encoding='utf-8')

                # Ищем соответствующий аудио файл
                audio_basename = os.path.splitext(label_file)[0]  # Убираем .csv

                # Пробуем разные расширения
                audio_file = None
                for ext in ['.ogg', '.wav', '.mp3', '.flac']:
                    candidate = os.path.join(soundscapes_audio_path, audio_basename + ext)
                    if os.path.exists(candidate):
                        audio_file = candidate
                        break

                if not audio_file:
                    continue

                # Копируем аудио
                safe_basename = sanitize_filename(os.path.basename(audio_file))
                new_filename = f"bc_ss_{safe_basename}"
                dest_audio = os.path.join(dest_paths['type4_strong_specific'], 'audio', new_filename)
                shutil.copy2(audio_file, dest_audio)

                # Обрабатываем метки
                for _, label_row in labels_df.iterrows():
                    if label_row.get('birds') == 'nocall':
                        continue

                    birds = str(label_row['birds']).split(' ')

                    # FIX: Проверяем что seconds валидное число и не отрицательное
                    try:
                        seconds = float(label_row['seconds'])
                        # FIX: Используем константу вместо магического числа 5
                        start_time = max(0.0, seconds - config.SOUNDSCAPE_WINDOW_SEC)
                        end_time = seconds
                    except (ValueError, TypeError):
                        tqdm.write(f"  -> Некорректное значение seconds в {label_file}")
                        continue

                    for species_code in birds:
                        type4_meta.append({
                            'filename': new_filename,
                            'start_time': start_time,
                            'end_time': end_time,
                            'primary_label': species_code,
                            'source_dataset': 'BirdCLEF_soundscapes'
                        })
            except Exception as e:
                tqdm.write(f"  -> Ошибка обработки soundscape {label_file}: {e}")
                continue

    # ============================================================================
    # 3. ОБРАБОТКА UNLABELED SOUNDSCAPES (ТИП 1 - БЕЗ РАЗМЕТКИ)
    # ============================================================================
    unlabeled_path = os.path.join(base_path, birdclef_config['unlabeled_soundscapes'])

    if os.path.exists(unlabeled_path):
        print(f"\n--- Обработка unlabeled soundscapes (тип 1) ---")

        unlabeled_files = os.listdir(unlabeled_path)

        # В тестовом режиме берем только часть
        if config.TEST_MODE:
            limit = config.TEST_LIMITS.get('birdclef_unlabeled', 50)
            print(f"  -> ТЕСТОВЫЙ РЕЖИМ: Обрабатываем {limit} из {len(unlabeled_files)} файлов")
            unlabeled_files = unlabeled_files[:limit]

        # Фильтруем только файлы (не директории)
        unlabeled_files = [f for f in unlabeled_files if os.path.isfile(os.path.join(unlabeled_path, f))]

        for filename in tqdm(unlabeled_files, desc="Копирование unlabeled"):
            try:
                safe_filename = sanitize_filename(filename)
                source_file = safe_path_join(unlabeled_path, safe_filename)

                if not os.path.exists(source_file):
                    continue

                new_filename = f"bc_unlabeled_{safe_filename}"
                dest_file = os.path.join(dest_paths['type1_unlabeled'], 'audio', new_filename)
                shutil.copy2(source_file, dest_file)

                type1_meta.append({
                    'filename': new_filename,
                    'source_dataset': 'BirdCLEF_unlabeled'
                })
            except (ValueError, OSError) as e:
                tqdm.write(f"  -> Ошибка обработки {filename}: {e}")
                continue

    # ============================================================================
    # 4. ОБРАБОТКА OTHER CLASSES 2025 (ТИП 0 - НЕГАТИВНЫЕ ПРИМЕРЫ)
    # ============================================================================
    other_audio_path = os.path.join(base_path, birdclef_config['other_classes']['audio'])
    other_meta_path = os.path.join(base_path, birdclef_config['other_classes']['metadata'])

    if os.path.exists(other_audio_path):
        print(f"\n--- Обработка other_classes_2025 (тип 0) ---")

        # Если есть метаданные, используем их
        if os.path.exists(other_meta_path):
            other_df = pd.read_csv(other_meta_path, encoding='utf-8')

            # В тестовом режиме берем только часть
            if config.TEST_MODE:
                limit = config.TEST_LIMITS.get('birdclef_other', 100)
                print(f"  -> ТЕСТОВЫЙ РЕЖИМ: Обрабатываем {limit} из {len(other_df)} файлов")
                other_df = other_df.head(limit)

            for _, row in tqdm(other_df.iterrows(), total=len(other_df), desc="Копирование other classes"):
                try:
                    safe_filename = sanitize_filename(row['filename'])
                    source_file = safe_path_join(other_audio_path, safe_filename)

                    if not os.path.exists(source_file):
                        continue

                    new_filename = f"bc_other_{safe_filename}"
                    dest_file = os.path.join(dest_paths['type0_negative_examples'], 'audio', new_filename)
                    shutil.copy2(source_file, dest_file)
                except (ValueError, OSError) as e:
                    tqdm.write(f"  -> Ошибка обработки {row.get('filename', 'unknown')}: {e}")
                    continue

                type0_meta.append({
                    'filename': new_filename,
                    'class_name': row.get('common_name', row.get('primary_label')),
                    'source_dataset': 'BirdCLEF_2025_other'
                })
        else:
            # Если нет метаданных, просто копируем файлы
            other_files = os.listdir(other_audio_path)

            # В тестовом режиме берем только часть
            if config.TEST_MODE:
                limit = config.TEST_LIMITS.get('birdclef_other', 100)
                print(f"  -> ТЕСТОВЫЙ РЕЖИМ: Обрабатываем {limit} из {len(other_files)} файлов")
                other_files = other_files[:limit]

            # Фильтруем только файлы
            other_files = [f for f in other_files if os.path.isfile(os.path.join(other_audio_path, f))]

            for filename in tqdm(other_files, desc="Копирование other classes"):
                try:
                    safe_filename = sanitize_filename(filename)
                    source_file = safe_path_join(other_audio_path, safe_filename)

                    if not os.path.exists(source_file):
                        continue

                    new_filename = f"bc_other_{safe_filename}"
                    dest_file = os.path.join(dest_paths['type0_negative_examples'], 'audio', new_filename)
                    shutil.copy2(source_file, dest_file)

                    type0_meta.append({
                        'filename': new_filename,
                        'class_name': 'unknown',
                        'source_dataset': 'BirdCLEF_2025_other'
                    })
                except (ValueError, OSError) as e:
                    tqdm.write(f"  -> Ошибка обработки {filename}: {e}")
                    continue

    # ============================================================================
    # ФИНАЛИЗАЦИЯ И ВЕРИФИКАЦИЯ
    # ============================================================================
    print("\n--- Сохранение метаданных и верификация для BirdCLEF ---")

    if type0_meta:
        update_metadata(dest_paths['type0_negative_examples'], type0_meta)
        verify_step(dest_paths['type0_negative_examples'], check_audio=False)

    if type1_meta:
        update_metadata(dest_paths['type1_unlabeled'], type1_meta, mode='append')
        verify_step(dest_paths['type1_unlabeled'], check_audio=False)

    if type3_meta:
        update_metadata(dest_paths['type3_weak_specific'], type3_meta)
        verify_step(dest_paths['type3_weak_specific'], check_audio=False)

    if type4_meta:
        update_metadata(dest_paths['type4_strong_specific'], type4_meta)
        verify_step(dest_paths['type4_strong_specific'], check_audio=False)

    taxonomy_manager.save()
    print("\nОбработка BirdCLEF завершена.")
    return True
