"""
Создание стратифицированной выборки из финального датасета.

Стратегия:
- Пропорциональное семплирование по классам с ограничениями
- Включение редких видов
- Балансировка по источникам данных
- Представленность всех категорий (0-4)
"""
import os
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import config
from utils import stratified_sample


def load_all_metadata():
    """
    Загрузка метаданных из всех категорий финального датасета.

    Returns:
        combined_df: объединенный DataFrame со всеми метаданными
    """
    print("\n" + "="*60)
    print("ЗАГРУЗКА МЕТАДАННЫХ ИЗ ФИНАЛЬНОГО ДАТАСЕТА")
    print("="*60)

    categories = [
        '0_negative_examples',
        '1_unlabeled',
        '2_weak_generic_labels',
        '3_weak_specific_labels',
        '4_strong_specific_labels'
    ]

    all_data = []

    for category in categories:
        category_path = os.path.join(config.FINAL_DATASET_ROOT, category)
        metadata_path = os.path.join(category_path, 'metadata.csv')
        audio_path = os.path.join(category_path, 'audio')

        if not os.path.exists(metadata_path):
            print(f"  ⚠️  Пропуск {category}: metadata.csv не найдена")
            continue

        # Загружаем метаданные
        df = pd.read_csv(metadata_path)

        # Добавляем информацию о категории
        df['category'] = category
        df['category_id'] = int(category[0])

        # Добавляем полный путь к аудио файлу
        df['audio_path'] = df['filename'].apply(lambda x: os.path.join(audio_path, x))

        # Проверяем существование файлов
        df['file_exists'] = df['audio_path'].apply(os.path.exists)

        print(f"\n  {category}:")
        print(f"    - Всего записей в CSV: {len(df)}")
        print(f"    - Файлов существует: {df['file_exists'].sum()}")
        print(f"    - Файлов отсутствует: {(~df['file_exists']).sum()}")

        # Оставляем только существующие файлы
        df = df[df['file_exists']].copy()

        all_data.append(df)

    # Объединяем все данные
    combined_df = pd.concat(all_data, ignore_index=True)

    print(f"\n{'='*60}")
    print(f"ВСЕГО ФАЙЛОВ В ДАТАСЕТЕ: {len(combined_df):,}")
    print(f"{'='*60}")

    return combined_df


def analyze_dataset_composition(df):
    """
    Анализ состава датасета для формирования стратегии выборки.
    """
    print("\n" + "="*60)
    print("АНАЛИЗ СОСТАВА ДАТАСЕТА")
    print("="*60)

    # 1. Распределение по категориям
    print("\n[1] Распределение по категориям:")
    cat_dist = df['category'].value_counts().sort_index()
    for cat, count in cat_dist.items():
        print(f"    {cat}: {count:,} ({count/len(df)*100:.1f}%)")

    # 2. Распределение по источникам
    print("\n[2] Распределение по источникам (source_dataset):")
    if 'source_dataset' in df.columns:
        source_dist = df['source_dataset'].value_counts()
        for source, count in source_dist.head(10).items():
            print(f"    {source}: {count:,} ({count/len(df)*100:.1f}%)")

    # 3. Распределение по видам (только для категорий 3 и 4)
    print("\n[3] Распределение по видам (категории 3 и 4):")
    species_df = df[df['category_id'].isin([3, 4])]

    if 'primary_label' in species_df.columns and len(species_df) > 0:
        species_counts = species_df['primary_label'].value_counts()
        print(f"    Всего уникальных видов: {len(species_counts)}")
        print(f"    Топ-10 видов:")
        for species, count in species_counts.head(10).items():
            print(f"      {species}: {count:,}")

        # Анализ редких видов
        rare_threshold = 10
        rare_species = species_counts[species_counts < rare_threshold]
        print(f"\n    Редких видов (<{rare_threshold} примеров): {len(rare_species)}")
        print(f"    Составляют {rare_species.sum()} записей ({rare_species.sum()/len(species_df)*100:.1f}%)")

    return {
        'category_distribution': cat_dist,
        'total_files': len(df),
    }


def create_stratified_sample(df, sample_size=10000):
    """
    Создание стратифицированной выборки.

    Стратегия:
    1. Пропорциональное представление всех категорий
    2. Для категорий с видами - стратификация по видам с ограничениями
    3. Редкие виды - гарантированное включение
    """
    print("\n" + "="*60)
    print(f"СОЗДАНИЕ ВЫБОРКИ РАЗМЕРОМ {sample_size:,}")
    print("="*60)

    sampled_dfs = []

    # Вычисляем пропорции категорий
    category_counts = df['category'].value_counts()
    category_proportions = category_counts / len(df)

    for category in sorted(df['category'].unique()):
        print(f"\n[{category}]")

        category_df = df[df['category'] == category].copy()
        category_sample_size = int(sample_size * category_proportions[category])

        print(f"  Всего файлов: {len(category_df):,}")
        print(f"  Размер выборки: {category_sample_size:,}")

        # Для категорий с метками видов - стратифицированная выборка
        if 'primary_label' in category_df.columns and category_df['primary_label'].notna().any():
            # Убираем NaN метки
            category_df = category_df[category_df['primary_label'].notna()].copy()

            # Стратифицированная выборка по видам
            sampled = stratified_sample(
                category_df,
                column='primary_label',
                n_samples=min(category_sample_size, len(category_df)),
                min_per_class=config.SAMPLING_STRATEGY['min_files_per_class'],
                max_per_class=config.SAMPLING_STRATEGY['max_files_per_class'],
                random_state=config.RANDOM_SEED
            )

            print(f"  Уникальных видов в выборке: {sampled['primary_label'].nunique()}")

        else:
            # Простая случайная выборка для категорий без меток видов
            n = min(category_sample_size, len(category_df))
            sampled = category_df.sample(n=n, random_state=config.RANDOM_SEED)

        print(f"  Отобрано файлов: {len(sampled):,}")
        sampled_dfs.append(sampled)

    # Объединяем все выборки
    final_sample = pd.concat(sampled_dfs, ignore_index=True)

    # Перемешиваем
    final_sample = final_sample.sample(frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)

    print(f"\n{'='*60}")
    print(f"ИТОГОВЫЙ РАЗМЕР ВЫБОРКИ: {len(final_sample):,}")
    print(f"{'='*60}")

    return final_sample


def save_sample_info(sample_df):
    """
    Сохранение информации о выборке.
    """
    print("\n" + "="*60)
    print("СОХРАНЕНИЕ ВЫБОРКИ")
    print("="*60)

    # Создаем выходную директорию если нужно
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # Сохраняем выборку
    sample_df.to_csv(config.SAMPLE_INFO_PATH, index=False)
    print(f"  ✓ Выборка сохранена: {config.SAMPLE_INFO_PATH}")

    # Сохраняем статистику
    stats_path = os.path.join(config.STATS_DIR, 'sample_statistics.txt')
    os.makedirs(config.STATS_DIR, exist_ok=True)

    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("СТАТИСТИКА ВЫБОРКИ ДАТАСЕТА\n")
        f.write("="*60 + "\n\n")

        f.write(f"Общий размер выборки: {len(sample_df):,}\n\n")

        # Распределение по категориям
        f.write("Распределение по категориям:\n")
        for cat, count in sample_df['category'].value_counts().sort_index().items():
            f.write(f"  {cat}: {count:,} ({count/len(sample_df)*100:.1f}%)\n")

        # Распределение по источникам
        if 'source_dataset' in sample_df.columns:
            f.write("\nРаспределение по источникам:\n")
            for source, count in sample_df['source_dataset'].value_counts().head(10).items():
                f.write(f"  {source}: {count:,} ({count/len(sample_df)*100:.1f}%)\n")

        # Виды
        species_df = sample_df[sample_df['category_id'].isin([3, 4])]
        if 'primary_label' in species_df.columns and len(species_df) > 0:
            f.write(f"\nВиды (категории 3 и 4):\n")
            f.write(f"  Всего записей с видами: {len(species_df):,}\n")
            f.write(f"  Уникальных видов: {species_df['primary_label'].nunique()}\n")

            species_counts = species_df['primary_label'].value_counts()
            f.write(f"\n  Топ-20 видов:\n")
            for species, count in species_counts.head(20).items():
                f.write(f"    {species}: {count}\n")

    print(f"  ✓ Статистика сохранена: {stats_path}")


def main():
    """
    Главная функция создания выборки.
    """
    # 1. Загрузка всех метаданных
    all_metadata = load_all_metadata()

    # 2. Анализ состава
    analyze_dataset_composition(all_metadata)

    # 3. Создание выборки
    sample = create_stratified_sample(all_metadata, sample_size=config.SAMPLE_SIZE)

    # 4. Сохранение
    save_sample_info(sample)

    print("\n" + "="*60)
    print("СОЗДАНИЕ ВЫБОРКИ ЗАВЕРШЕНО")
    print("="*60)
    print(f"\nВыборка сохранена в: {config.SAMPLE_INFO_PATH}")
    print(f"Для запуска анализа используйте: python analyze_audio.py")


if __name__ == '__main__':
    main()
