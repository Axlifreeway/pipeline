"""
Анализ аудио данных с использованием winning solutions методов.

Выполняемые анализы:
1. Duration distribution
2. Sample rate analysis
3. SNR (Signal-to-Noise Ratio) analysis
4. Clipping detection
5. Spectral characteristics
6. Class distribution
"""
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool
from functools import partial
import json
import config
from utils import extract_audio_features, get_audio_info


def analyze_single_file(filepath, duration=None):
    """
    Анализ одного аудио файла.

    Returns:
        dict с признаками
    """
    try:
        features = extract_audio_features(
            filepath,
            sr=config.TARGET_SAMPLE_RATE,
            duration=duration
        )
        return features
    except Exception as e:
        print(f"Error analyzing {filepath}: {e}")
        return None


def analyze_audio_batch(sample_df, n_jobs=None):
    """
    Параллельный анализ батча аудио файлов.

    Args:
        sample_df: DataFrame с выборкой
        n_jobs: количество процессов (None = auto)

    Returns:
        results_df: DataFrame с результатами анализа
    """
    print("\n" + "="*60)
    print("АНАЛИЗ АУДИО ФАЙЛОВ")
    print("="*60)

    filepaths = sample_df['audio_path'].tolist()
    n_jobs = n_jobs or config.N_JOBS

    print(f"\nВсего файлов для анализа: {len(filepaths):,}")
    print(f"Параллельных процессов: {n_jobs}")
    print(f"Длительность анализа на файл: {config.ANALYSIS_PARAMS['clip_duration']} сек")

    # Функция с фиксированными параметрами
    analyze_func = partial(
        analyze_single_file,
        duration=config.ANALYSIS_PARAMS['clip_duration']
    )

    # Параллельная обработка
    results = []

    if n_jobs > 1:
        with Pool(n_jobs) as pool:
            for result in tqdm(
                pool.imap(analyze_func, filepaths, chunksize=config.BATCH_SIZE),
                total=len(filepaths),
                desc="Анализ аудио"
            ):
                if result is not None:
                    results.append(result)
    else:
        # Последовательная обработка (для отладки)
        for filepath in tqdm(filepaths, desc="Анализ аудио"):
            result = analyze_func(filepath)
            if result is not None:
                results.append(result)

    # Конвертируем в DataFrame
    results_df = pd.DataFrame(results)

    print(f"\n✓ Успешно проанализировано файлов: {len(results_df):,} из {len(filepaths):,}")
    print(f"✗ Ошибок: {len(filepaths) - len(results_df):,}")

    return results_df


def compute_statistics(sample_df, audio_features_df):
    """
    Вычисление статистик для датасета.

    Returns:
        dict со статистиками
    """
    print("\n" + "="*60)
    print("ВЫЧИСЛЕНИЕ СТАТИСТИК")
    print("="*60)

    stats = {}

    # Объединяем данные
    merged_df = sample_df.merge(
        audio_features_df,
        left_on='audio_path',
        right_on='filepath',
        how='inner'
    )

    # 1. Duration statistics
    print("\n[1] Статистика длительности:")
    duration_stats = {
        'count': len(merged_df),
        'mean': float(merged_df['duration_total'].mean()),
        'std': float(merged_df['duration_total'].std()),
        'min': float(merged_df['duration_total'].min()),
        'max': float(merged_df['duration_total'].max()),
        'median': float(merged_df['duration_total'].median()),
        'q25': float(merged_df['duration_total'].quantile(0.25)),
        'q75': float(merged_df['duration_total'].quantile(0.75)),
    }
    stats['duration'] = duration_stats

    print(f"  Среднее: {duration_stats['mean']:.2f} сек")
    print(f"  Медиана: {duration_stats['median']:.2f} сек")
    print(f"  Мин/Макс: {duration_stats['min']:.2f} / {duration_stats['max']:.2f} сек")

    # 2. Sample rate statistics
    print("\n[2] Статистика частоты дискретизации:")
    sr_counts = merged_df['sample_rate_original'].value_counts()
    stats['sample_rate'] = {
        'distribution': sr_counts.to_dict(),
        'unique_rates': len(sr_counts),
        'most_common': int(sr_counts.index[0]),
        'needs_resampling': int((merged_df['sample_rate_original'] != config.TARGET_SAMPLE_RATE).sum())
    }

    print(f"  Уникальных частот: {stats['sample_rate']['unique_rates']}")
    print(f"  Наиболее частая: {stats['sample_rate']['most_common']} Hz")
    print(f"  Требуют ресемплинга: {stats['sample_rate']['needs_resampling']} ({stats['sample_rate']['needs_resampling']/len(merged_df)*100:.1f}%)")

    # 3. SNR statistics
    print("\n[3] Статистика SNR (Signal-to-Noise Ratio):")
    snr_stats = {
        'mean': float(merged_df['snr_db'].mean()),
        'std': float(merged_df['snr_db'].std()),
        'min': float(merged_df['snr_db'].min()),
        'max': float(merged_df['snr_db'].max()),
        'median': float(merged_df['snr_db'].median()),
    }

    low_snr_threshold = config.ANALYSIS_PARAMS['low_snr_threshold']
    low_snr_count = (merged_df['snr_db'] < low_snr_threshold).sum()
    snr_stats['low_snr_count'] = int(low_snr_count)
    snr_stats['low_snr_ratio'] = float(low_snr_count / len(merged_df))

    stats['snr'] = snr_stats

    print(f"  Среднее SNR: {snr_stats['mean']:.2f} dB")
    print(f"  Медиана: {snr_stats['median']:.2f} dB")
    print(f"  Низкое SNR (<{low_snr_threshold} dB): {low_snr_count} ({snr_stats['low_snr_ratio']*100:.1f}%)")

    # 4. Clipping statistics
    print("\n[4] Статистика клиппинга:")
    clipping_threshold = config.ANALYSIS_PARAMS['clipping_threshold']
    clipped_count = (merged_df['clipping_ratio'] > clipping_threshold).sum()

    clipping_stats = {
        'mean_ratio': float(merged_df['clipping_ratio'].mean()),
        'max_ratio': float(merged_df['clipping_ratio'].max()),
        'clipped_files': int(clipped_count),
        'clipped_ratio': float(clipped_count / len(merged_df)),
        'threshold': clipping_threshold
    }
    stats['clipping'] = clipping_stats

    print(f"  Средняя доля клиппинга: {clipping_stats['mean_ratio']*100:.4f}%")
    print(f"  Файлов с клиппингом (>{clipping_threshold*100}%): {clipped_count} ({clipping_stats['clipped_ratio']*100:.1f}%)")

    # 5. Format distribution
    print("\n[5] Распределение форматов:")
    format_counts = merged_df['format'].value_counts()
    stats['formats'] = format_counts.to_dict()

    for fmt, count in format_counts.items():
        print(f"  {fmt}: {count} ({count/len(merged_df)*100:.1f}%)")

    # 6. Channels distribution
    print("\n[6] Распределение каналов:")
    channels_counts = merged_df['channels'].value_counts()
    stats['channels'] = channels_counts.to_dict()

    for ch, count in channels_counts.items():
        ch_name = 'mono' if ch == 1 else f'{ch} channels'
        print(f"  {ch_name}: {count} ({count/len(merged_df)*100:.1f}%)")

    # 7. Class distribution (для категорий 3 и 4)
    species_df = merged_df[merged_df['category_id'].isin([3, 4])]
    if 'primary_label' in species_df.columns and len(species_df) > 0:
        print("\n[7] Распределение классов (виды птиц):")

        class_counts = species_df['primary_label'].value_counts()
        stats['classes'] = {
            'total_samples': len(species_df),
            'unique_classes': len(class_counts),
            'mean_samples_per_class': float(class_counts.mean()),
            'median_samples_per_class': float(class_counts.median()),
            'top_10_classes': class_counts.head(10).to_dict(),
            'rare_classes_count': int((class_counts < 10).sum()),
        }

        print(f"  Всего записей с метками: {len(species_df):,}")
        print(f"  Уникальных классов: {stats['classes']['unique_classes']}")
        print(f"  Среднее примеров на класс: {stats['classes']['mean_samples_per_class']:.1f}")
        print(f"  Редких классов (<10 примеров): {stats['classes']['rare_classes_count']}")

    # 8. Category distribution
    print("\n[8] Распределение по категориям:")
    category_counts = merged_df['category'].value_counts().sort_index()
    stats['categories'] = category_counts.to_dict()

    for cat, count in category_counts.items():
        print(f"  {cat}: {count} ({count/len(merged_df)*100:.1f}%)")

    # 9. Country statistics
    print("\n[9] Статистика по странам:")
    if 'country' in merged_df.columns:
        country_counts = merged_df['country'].value_counts()
        unique_countries = merged_df['country'].notna().sum()
        total_countries = len(country_counts)

        stats['countries'] = {
            'total_unique': total_countries,
            'top_10': country_counts.head(10).to_dict(),
            'records_with_country': unique_countries
        }

        print(f"  Всего уникальных стран: {total_countries}")
        print(f"  Записей с указанием страны: {unique_countries:,}")
        print(f"  Топ-5 стран: {', '.join(country_counts.head(5).index.tolist())}")
    else:
        stats['countries'] = {'total_unique': 0, 'top_10': {}, 'records_with_country': 0}

    return stats, merged_df


def convert_to_native_types(obj):
    """Конвертация numpy типов в нативные Python типы для JSON сериализации."""
    import numpy as np

    if isinstance(obj, dict):
        return {k: convert_to_native_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native_types(item) for item in obj]
    elif isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    else:
        return obj


def save_analysis_results(stats, merged_df):
    """
    Сохранение результатов анализа.
    """
    print("\n" + "="*60)
    print("СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
    print("="*60)

    os.makedirs(config.STATS_DIR, exist_ok=True)

    # Конвертируем numpy типы в нативные Python типы
    stats = convert_to_native_types(stats)

    # 1. Сохраняем статистики в JSON
    stats_json_path = os.path.join(config.STATS_DIR, 'audio_statistics.json')
    with open(stats_json_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"  ✓ JSON статистики: {stats_json_path}")

    # 2. Сохраняем полные данные
    full_data_path = os.path.join(config.STATS_DIR, 'full_analysis_results.csv')
    merged_df.to_csv(full_data_path, index=False)
    print(f"  ✓ Полные данные: {full_data_path}")

    # 3. Текстовый отчет
    report_path = os.path.join(config.STATS_DIR, 'analysis_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("ОТЧЕТ ПО АНАЛИЗУ АУДИО ДАТАСЕТА\n")
        f.write("="*60 + "\n\n")

        f.write(f"Всего проанализировано файлов: {len(merged_df):,}\n\n")

        f.write("ДЛИТЕЛЬНОСТЬ:\n")
        f.write(f"  Среднее: {stats['duration']['mean']:.2f} сек\n")
        f.write(f"  Медиана: {stats['duration']['median']:.2f} сек\n")
        f.write(f"  Диапазон: {stats['duration']['min']:.2f} - {stats['duration']['max']:.2f} сек\n\n")

        f.write("ЧАСТОТА ДИСКРЕТИЗАЦИИ:\n")
        for sr, count in sorted(stats['sample_rate']['distribution'].items()):
            f.write(f"  {sr} Hz: {count} файлов\n")
        f.write(f"  Требуют ресемплинга: {stats['sample_rate']['needs_resampling']}\n\n")

        f.write("КАЧЕСТВО (SNR):\n")
        f.write(f"  Среднее SNR: {stats['snr']['mean']:.2f} dB\n")
        f.write(f"  Медиана: {stats['snr']['median']:.2f} dB\n")
        f.write(f"  Низкое качество: {stats['snr']['low_snr_count']} ({stats['snr']['low_snr_ratio']*100:.1f}%)\n\n")

        f.write("КЛИППИНГ:\n")
        f.write(f"  Файлов с клиппингом: {stats['clipping']['clipped_files']} ({stats['clipping']['clipped_ratio']*100:.1f}%)\n\n")

        f.write("ФОРМАТЫ:\n")
        for fmt, count in stats['formats'].items():
            f.write(f"  {fmt}: {count}\n")
        f.write("\n")

        if 'classes' in stats:
            f.write("КЛАССЫ (ВИДЫ):\n")
            f.write(f"  Уникальных видов: {stats['classes']['unique_classes']}\n")
            f.write(f"  Среднее примеров на вид: {stats['classes']['mean_samples_per_class']:.1f}\n")
            f.write(f"  Редких видов: {stats['classes']['rare_classes_count']}\n")
            f.write(f"\n  Топ-10 видов:\n")
            for species, count in stats['classes']['top_10_classes'].items():
                f.write(f"    {species}: {count}\n")

    print(f"  ✓ Текстовый отчет: {report_path}")


def main():
    """
    Главная функция анализа.
    """
    # 1. Загружаем выборку
    if not os.path.exists(config.SAMPLE_INFO_PATH):
        print(f"ОШИБКА: Файл выборки не найден: {config.SAMPLE_INFO_PATH}")
        print("Сначала запустите: python sample_dataset.py")
        return

    print("\n" + "="*60)
    print("ЗАГРУЗКА ВЫБОРКИ")
    print("="*60)

    sample_df = pd.read_csv(config.SAMPLE_INFO_PATH)
    print(f"Загружено записей: {len(sample_df):,}")

    # 2. Анализ аудио файлов
    audio_features_df = analyze_audio_batch(sample_df, n_jobs=config.N_JOBS)

    # 3. Вычисление статистик
    stats, merged_df = compute_statistics(sample_df, audio_features_df)

    # 4. Сохранение результатов
    save_analysis_results(stats, merged_df)

    print("\n" + "="*60)
    print("АНАЛИЗ ЗАВЕРШЕН")
    print("="*60)
    print(f"\nРезультаты сохранены в: {config.STATS_DIR}")
    print(f"Для создания визуализаций запустите: python visualize_results.py")


if __name__ == '__main__':
    main()
