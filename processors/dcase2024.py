import os
import pandas as pd
from tqdm import tqdm
import librosa
import soundfile as sf

from .utils import update_metadata, verify_step

# ==============================================================================
# 4. ОБРАБОТЧИК ДЛЯ DCASE 2024
# ==============================================================================

def process_dcase(source_root, dest_paths, taxonomy_manager, config=None):
    """
    Обрабатывает DCASE 2024, распределяя птиц (тип 4) и других животных (тип 0).
    """
    print("\n" + "="*60)
    print("НАЧАЛО ОБРАБОТКИ ДАННЫХ DCASE 2024")
    print("="*60)

    # Импортируем конфигурацию
    if config is None:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import config

    dcase_config = config.DCASE_CONFIG
    dcase_base = dcase_config['base_path']
    dcase_path = os.path.join(dcase_base, dcase_config['dev_set_path'])
    dcase_class_files_path = dcase_base

    if not os.path.exists(dcase_path):
        print(f"  -> Папка DCASE не найдена: {dcase_path}. Пропускаю шаг.")
        return False

    bird_folders = dcase_config['bird_folders']
    other_folders = dcase_config['other_folders']

    type0_meta, type4_meta = [], []
    processed_count = {'birds': 0, 'other': 0}

    for subset in ['Training_Set', 'Validation_Set']:
        subset_path = os.path.join(dcase_path, subset)
        if not os.path.exists(subset_path): continue

        try:
            class_map_df = pd.read_csv(os.path.join(dcase_class_files_path, f'DCASE2024_task5_{subset.lower()}_classes.csv'))
        except FileNotFoundError:
            print(f"  -> Предупреждение: Файл с классами для {subset} не найден."); continue

        for folder_name in os.listdir(subset_path):
            folder_path = os.path.join(subset_path, folder_name)
            if not os.path.isdir(folder_path): continue

            is_bird_folder, is_other_folder = folder_name in bird_folders, folder_name in other_folders
            if not (is_bird_folder or is_other_folder): continue

            # Проверяем лимиты в тестовом режиме
            if config.TEST_MODE:
                limit_key = 'dcase_birds' if is_bird_folder else 'dcase_other'
                if processed_count['birds' if is_bird_folder else 'other'] >= config.TEST_LIMITS.get(limit_key, 100):
                    print(f"  -> ТЕСТОВЫЙ РЕЖИМ: Лимит достигнут для {'птиц' if is_bird_folder else 'других'}. Пропускаю {folder_name}.")
                    continue

            print(f"\n--- Анализ DCASE папки: {folder_name} ({'Птицы' if is_bird_folder else 'Другие'}) ---")

            csv_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
            for csv_file in tqdm(csv_files, desc=f"Обработка {folder_name}"):
                ann_df = pd.read_csv(os.path.join(folder_path, csv_file))
                
                # --- ИСПРАВЛЕНИЕ: Имя аудиофайла берется из имени CSV ---
                audio_filename_orig = os.path.basename(csv_file).replace('.csv', '.wav')
                source_audio_path = os.path.join(folder_path, audio_filename_orig)
                if not os.path.exists(source_audio_path): continue

                for _, row in ann_df.iterrows():
                    start, end = row.iloc[1], row.iloc[2]
                    
                    if not (pd.api.types.is_number(start) and pd.api.types.is_number(end)): continue
                    
                    labels = []
                    if subset == 'Training_Set':
                        labels = [col for col in ann_df.columns[3:] if str(row[col]).strip() == 'POS']
                    else: # Validation
                        rec_name = os.path.splitext(audio_filename_orig)[0]
                        info = class_map_df[class_map_df['recording'] == rec_name]
                        if not info.empty: labels.append(info.iloc[0]['class_code'])
                    
                    if not labels: continue
                    
                    new_filename = f"dcase_{os.path.splitext(audio_filename_orig)[0]}.wav"
                    dest_audio_path = os.path.join(dest_paths['type4_strong_specific' if is_bird_folder else 'type0_negative_examples'], 'audio', new_filename)
                    if not os.path.exists(dest_audio_path):
                        y, sr = librosa.load(source_audio_path, sr=None, mono=True)
                        y_resampled = librosa.resample(y, orig_sr=sr, target_sr=32000)
                        sf.write(dest_audio_path, y_resampled, 32000)

                    for label_code in labels:
                        if is_bird_folder:
                            info_row = class_map_df[class_map_df['class_code'] == label_code]
                            sci_name = info_row.iloc[0]['class_name'].split('-')[0].replace('_', ' ').strip() if not info_row.empty else label_code
                            com_name = info_row.iloc[0]['class_name'] if not info_row.empty else label_code
                            primary_label = taxonomy_manager.get_or_create_label(sci_name, label_code, com_name)
                            type4_meta.append({'filename': new_filename, 'start_time': start, 'end_time': end, 'primary_label': primary_label, 'source_dataset': 'DCASE2024'})
                        else:
                            type0_meta.append({'filename': new_filename, 'start_time': start, 'end_time': end, 'label': label_code, 'source_dataset': 'DCASE2024'})

                # Увеличиваем счетчик обработанных файлов
                processed_count['birds' if is_bird_folder else 'other'] += 1

                # В тестовом режиме проверяем лимит
                if config.TEST_MODE:
                    limit_key = 'dcase_birds' if is_bird_folder else 'dcase_other'
                    if processed_count['birds' if is_bird_folder else 'other'] >= config.TEST_LIMITS.get(limit_key, 100):
                        print(f"\n  -> ТЕСТОВЫЙ РЕЖИМ: Достигнут лимит {config.TEST_LIMITS.get(limit_key)} файлов.")
                        break
                            
    # --- Финализация ---
    print("\n--- Сохранение метаданных и верификация для DCASE ---")
    if type0_meta:
        update_metadata(dest_paths['type0_negative_examples'], type0_meta)
        verify_step(dest_paths['type0_negative_examples'])
    if type4_meta:
        update_metadata(dest_paths['type4_strong_specific'], type4_meta)
        verify_step(dest_paths['type4_strong_specific'])
    taxonomy_manager.save()
    print("\nОбработка DCASE 2024 завершена.")
    return True