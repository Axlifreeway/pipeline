import os
import shutil
import pandas as pd
from tqdm import tqdm

from .utils import update_metadata, verify_step, safe_path_join, sanitize_filename

# ==============================================================================
# ОБРАБОТЧИК ДЛЯ XENO-CANTO
# ==============================================================================

def process_xenocanto(source_root, dest_paths, taxonomy_manager, config=None):
    """
    Обрабатывает данные Xeno-Canto.

    Структура исходных данных:
    - audio/ : папка с аудиофайлами (формат: XC123456.mp3)
    - downloaded_metadata.csv : метаданные записей
    - downloaded_taxonomy.csv : таксономия видов

    Логика распределения:
    - Записи с grp='birds' → Тип 3 (weak specific labels)
    - Записи с grp!='birds' → Тип 0 (negative examples)
    """
    print("\n" + "="*60)
    print("НАЧАЛО ОБРАБОТКИ ДАННЫХ XENO-CANTO")
    print("="*60)

    # Импортируем конфигурацию
    if config is None:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import config

    xc_config = config.XENOCANTO_CONFIG
    xc_path = xc_config['base_path']

    if not os.path.exists(xc_path):
        print(f"  -> Папка Xeno-Canto не найдена: {xc_path}. Пропускаю шаг.")
        return False

    metadata_path = os.path.join(xc_path, xc_config['metadata_csv'])
    taxonomy_path = os.path.join(xc_path, xc_config['taxonomy_csv'])
    audio_path = os.path.join(xc_path, xc_config['audio_dir'])

    if not os.path.exists(metadata_path):
        print(f"  -> Файл metadata не найден: {metadata_path}. Пропускаю шаг.")
        return False

    if not os.path.exists(audio_path):
        print(f"  -> Папка audio не найдена: {audio_path}. Пропускаю шаг.")
        return False

    # Загружаем метаданные
    print("\n--- Загрузка метаданных Xeno-Canto ---")
    df = pd.read_csv(metadata_path, low_memory=False, encoding='utf-8')

    # В тестовом режиме берем только часть
    if config.TEST_MODE:
        limit = config.TEST_LIMITS.get('xenocanto', 300)
        print(f"  -> ТЕСТОВЫЙ РЕЖИМ: Обрабатываем {limit} из {len(df)} записей")
        df = df.head(limit)

    # Загружаем таксономию (опционально, для дополнительной валидации)
    if os.path.exists(taxonomy_path):
        taxonomy_df = pd.read_csv(taxonomy_path, encoding='utf-8')
        print(f"  -> Загружена таксономия: {len(taxonomy_df)} видов")
    else:
        taxonomy_df = None
        print("  -> Файл таксономии не найден, используем только metadata")

    type0_meta = []  # Негативные примеры (не птицы)
    type3_meta = []  # Слабые специфичные метки (птицы)

    print(f"\n--- Обработка {len(df)} записей Xeno-Canto ---")

    # Счетчики для статистики
    birds_count = 0
    non_birds_count = 0
    missing_files = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Обработка Xeno-Canto"):
        try:
            # Определяем, является ли запись птицей
            is_bird = str(row.get('grp', '')).lower() == 'birds'

            # Формируем имя файла
            # Пробуем несколько вариантов, т.к. filename может быть в разных форматах
            original_filename = None
            if pd.notna(row.get('filename')) and row['filename']:
                original_filename = str(row['filename'])
            elif pd.notna(row.get('file-name')) and row['file-name']:
                original_filename = str(row['file-name'])
            elif pd.notna(row.get('id')):
                # Fallback: пробуем разные расширения
                xc_id = row['id']
                for ext in ['.mp3', '.wav', '.ogg', '.flac']:
                    candidate = f"XC{xc_id}{ext}"
                    if os.path.exists(os.path.join(audio_path, candidate)):
                        original_filename = candidate
                        break

            if not original_filename:
                continue

            # Безопасная обработка filename
            safe_filename = sanitize_filename(original_filename)
            source_filepath = safe_path_join(audio_path, safe_filename)

            # Проверяем существование файла
            if not os.path.exists(source_filepath):
                missing_files += 1
                continue

            # Формируем научное название с правильной проверкой NaN
            gen = row.get('gen')
            sp = row.get('sp')

            scientific_name = None
            if pd.notna(gen) and pd.notna(sp) and gen and sp:
                gen_str = str(gen).strip()
                sp_str = str(sp).strip()
                if gen_str and sp_str and gen_str.lower() not in ('nan', 'none', ''):
                    scientific_name = f"{gen_str} {sp_str}"

            # Английское название
            common_name = None
            if pd.notna(row.get('en')) and row.get('en'):
                common_name = str(row['en']).strip()

            # Новое имя файла с префиксом
            new_filename = f"xc_{safe_filename}"
        except (ValueError, OSError) as e:
            tqdm.write(f"  -> Ошибка обработки записи ID={row.get('id', 'unknown')}: {e}")
            continue

        if is_bird:
            # Тип 3: Слабые специфичные метки
            dest_folder = os.path.join(dest_paths['type3_weak_specific'], 'audio')

            # Копируем файл
            shutil.copy2(source_filepath, os.path.join(dest_folder, new_filename))

            # Получаем или создаем метку в таксономии
            if scientific_name:
                primary_label = taxonomy_manager.get_or_create_label(
                    sci_name=scientific_name,
                    primary_code=None,  # Xeno-Canto не имеет кодов как BirdCLEF
                    com_name=common_name
                )
            else:
                # Если нет научного названия, используем common_name
                primary_label = taxonomy_manager.get_or_create_label(
                    sci_name=common_name if common_name else 'unknown',
                    com_name=common_name
                )

            # Добавляем метаданные
            meta_entry = {
                'filename': new_filename,
                'primary_label': primary_label,
                'source_dataset': 'Xeno-Canto',
                'xc_id': row.get('id'),
                'quality': row.get('q'),  # Качество записи (A-E)
                'country': row.get('cnt'),
                'location': row.get('loc'),
                'recordist': row.get('rec')
            }
            type3_meta.append(meta_entry)
            birds_count += 1

        else:
            # Тип 0: Негативные примеры (не птицы)
            dest_folder = os.path.join(dest_paths['type0_negative_examples'], 'audio')

            # Копируем файл
            shutil.copy2(source_filepath, os.path.join(dest_folder, new_filename))

            # Добавляем метаданные
            meta_entry = {
                'filename': new_filename,
                'class_name': common_name if common_name else scientific_name,
                'source_dataset': 'Xeno-Canto',
                'xc_id': row.get('id'),
                'group': row.get('grp')
            }
            type0_meta.append(meta_entry)
            non_birds_count += 1

    # --- Статистика ---
    print("\n--- Статистика обработки Xeno-Canto ---")
    print(f"  -> Обработано птиц (тип 3): {birds_count}")
    print(f"  -> Обработано не-птиц (тип 0): {non_birds_count}")
    print(f"  -> Пропущено (файлы не найдены): {missing_files}")

    # --- Сохранение метаданных и верификация ---
    print("\n--- Сохранение метаданных и верификация для Xeno-Canto ---")

    if type0_meta:
        update_metadata(dest_paths['type0_negative_examples'], type0_meta)
        verify_step(dest_paths['type0_negative_examples'], check_audio=False)

    if type3_meta:
        update_metadata(dest_paths['type3_weak_specific'], type3_meta)
        verify_step(dest_paths['type3_weak_specific'], check_audio=False)

    # Сохраняем обновленную таксономию
    taxonomy_manager.save()

    print("\nОбработка Xeno-Canto завершена.")
    return True
