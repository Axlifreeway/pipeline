"""
Создание визуализаций для анализа датасета.

Генерируемые графики:
1. Duration distribution
2. Sample rate distribution
3. SNR distribution
4. Class distribution (top species)
5. Category distribution
6. Dataset source contribution
7. Mel-spectrogram examples
8. Correlation matrix
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Для серверов без display
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import librosa
import librosa.display
import config
from utils import load_audio, compute_mel_spectrogram


# Настройка стиля
plt.style.use(config.VISUALIZATION_PARAMS['style'])
sns.set_palette("husl")


def plot_duration_distribution(df, output_path):
    """
    Гистограмма распределения длительности аудио файлов.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Основная гистограмма
    axes[0].hist(df['duration_total'], bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Длительность (секунды)', fontsize=12)
    axes[0].set_ylabel('Количество файлов', fontsize=12)
    axes[0].set_title('Распределение длительности файлов', fontsize=14, fontweight='bold')
    axes[0].axvline(df['duration_total'].median(), color='red', linestyle='--',
                    label=f'Медиана: {df["duration_total"].median():.2f}с')
    axes[0].axvline(df['duration_total'].mean(), color='green', linestyle='--',
                    label=f'Среднее: {df["duration_total"].mean():.2f}с')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Boxplot
    axes[1].boxplot(df['duration_total'], vert=True)
    axes[1].set_ylabel('Длительность (секунды)', fontsize=12)
    axes[1].set_title('Box Plot длительности', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=config.VISUALIZATION_PARAMS['dpi'], bbox_inches='tight')
    plt.close()

    print(f"  ✓ {os.path.basename(output_path)}")


def plot_sample_rate_distribution(df, output_path):
    """
    Распределение частот дискретизации.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    sr_counts = df['sample_rate_original'].value_counts().sort_index()

    bars = ax.bar(range(len(sr_counts)), sr_counts.values, edgecolor='black', alpha=0.7)

    # Раскрашиваем бар для целевой частоты
    target_sr = config.TARGET_SAMPLE_RATE
    for i, (sr, count) in enumerate(sr_counts.items()):
        if sr == target_sr:
            bars[i].set_color('green')
            bars[i].set_label(f'Целевая SR: {target_sr} Hz')

    ax.set_xticks(range(len(sr_counts)))
    ax.set_xticklabels([f'{int(sr/1000)}kHz' for sr in sr_counts.index], rotation=45)
    ax.set_xlabel('Частота дискретизации', fontsize=12)
    ax.set_ylabel('Количество файлов', fontsize=12)
    ax.set_title('Распределение частот дискретизации', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Добавляем проценты на барах
    for i, (sr, count) in enumerate(sr_counts.items()):
        percentage = count / len(df) * 100
        ax.text(i, count, f'{percentage:.1f}%', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=config.VISUALIZATION_PARAMS['dpi'], bbox_inches='tight')
    plt.close()

    print(f"  ✓ {os.path.basename(output_path)}")


def plot_snr_distribution(df, output_path):
    """
    Распределение SNR (Signal-to-Noise Ratio).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Гистограмма
    axes[0].hist(df['snr_db'], bins=40, edgecolor='black', alpha=0.7, color='skyblue')
    axes[0].axvline(config.ANALYSIS_PARAMS['low_snr_threshold'], color='red',
                    linestyle='--', linewidth=2,
                    label=f'Порог низкого SNR: {config.ANALYSIS_PARAMS["low_snr_threshold"]} dB')
    axes[0].set_xlabel('SNR (dB)', fontsize=12)
    axes[0].set_ylabel('Количество файлов', fontsize=12)
    axes[0].set_title('Распределение SNR', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Violin plot по категориям
    categories = df['category'].unique()
    data_by_cat = [df[df['category'] == cat]['snr_db'].values for cat in sorted(categories)]

    parts = axes[1].violinplot(data_by_cat, positions=range(len(categories)),
                                showmeans=True, showmedians=True)

    axes[1].set_xticks(range(len(categories)))
    axes[1].set_xticklabels([cat.replace('_', '\n') for cat in sorted(categories)],
                            rotation=45, ha='right', fontsize=9)
    axes[1].set_ylabel('SNR (dB)', fontsize=12)
    axes[1].set_title('SNR по категориям', fontsize=14, fontweight='bold')
    axes[1].axhline(config.ANALYSIS_PARAMS['low_snr_threshold'], color='red',
                    linestyle='--', linewidth=1, alpha=0.5)
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=config.VISUALIZATION_PARAMS['dpi'], bbox_inches='tight')
    plt.close()

    print(f"  ✓ {os.path.basename(output_path)}")


def plot_class_distribution(df, output_path):
    """
    Распределение классов (топ виды).
    """
    species_df = df[df['category_id'].isin([3, 4])]

    if 'primary_label' not in species_df.columns or len(species_df) == 0:
        print("  ⚠️  Нет данных о видах для визуализации")
        return

    class_counts = species_df['primary_label'].value_counts()
    top_n = config.ANALYSIS_PARAMS['top_n_species']

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Топ N видов
    top_classes = class_counts.head(top_n)
    axes[0].barh(range(len(top_classes)), top_classes.values, edgecolor='black', alpha=0.7)
    axes[0].set_yticks(range(len(top_classes)))
    axes[0].set_yticklabels(top_classes.index, fontsize=10)
    axes[0].set_xlabel('Количество примеров', fontsize=12)
    axes[0].set_title(f'Топ-{top_n} наиболее представленных видов', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='x')
    axes[0].invert_yaxis()

    # Логарифмическое распределение всех классов
    axes[1].hist(class_counts.values, bins=50, edgecolor='black', alpha=0.7, color='coral')
    axes[1].set_xlabel('Количество примеров на класс', fontsize=12)
    axes[1].set_ylabel('Количество классов', fontsize=12)
    axes[1].set_title('Распределение количества примеров (long-tail)', fontsize=14, fontweight='bold')
    axes[1].set_yscale('log')
    axes[1].grid(True, alpha=0.3)

    # Добавляем статистики
    textstr = f'Всего видов: {len(class_counts)}\n'
    textstr += f'Среднее примеров/вид: {class_counts.mean():.1f}\n'
    textstr += f'Медиана: {class_counts.median():.0f}\n'
    textstr += f'Редких видов (<10): {(class_counts < 10).sum()}'

    axes[1].text(0.95, 0.95, textstr, transform=axes[1].transAxes,
                fontsize=11, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_path, dpi=config.VISUALIZATION_PARAMS['dpi'], bbox_inches='tight')
    plt.close()

    print(f"  ✓ {os.path.basename(output_path)}")


def plot_category_distribution(df, output_path):
    """
    Распределение по категориям датасета.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    category_counts = df['category'].value_counts().sort_index()

    # Bar chart
    axes[0].bar(range(len(category_counts)), category_counts.values,
                edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].set_xticks(range(len(category_counts)))
    axes[0].set_xticklabels([cat.replace('_', '\n') for cat in category_counts.index],
                            rotation=45, ha='right', fontsize=9)
    axes[0].set_ylabel('Количество файлов', fontsize=12)
    axes[0].set_title('Распределение по категориям', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')

    # Добавляем проценты
    for i, count in enumerate(category_counts.values):
        percentage = count / len(df) * 100
        axes[0].text(i, count, f'{percentage:.1f}%', ha='center', va='bottom', fontsize=10)

    # Pie chart
    colors = plt.cm.Set3(range(len(category_counts)))
    axes[1].pie(category_counts.values, labels=category_counts.index,
                autopct='%1.1f%%', startangle=90, colors=colors)
    axes[1].set_title('Доли категорий', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=config.VISUALIZATION_PARAMS['dpi'], bbox_inches='tight')
    plt.close()

    print(f"  ✓ {os.path.basename(output_path)}")


def plot_dataset_source_contribution(df, output_path):
    """
    Вклад разных источников данных.
    """
    if 'source_dataset' not in df.columns:
        print("  ⚠️  Нет данных об источниках")
        return

    source_counts = df['source_dataset'].value_counts()

    fig, ax = plt.subplots(figsize=(12, max(6, len(source_counts) * 0.3)))

    ax.barh(range(len(source_counts)), source_counts.values,
            edgecolor='black', alpha=0.7, color='mediumseagreen')
    ax.set_yticks(range(len(source_counts)))
    ax.set_yticklabels(source_counts.index, fontsize=10)
    ax.set_xlabel('Количество файлов', fontsize=12)
    ax.set_title('Вклад источников данных', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    ax.invert_yaxis()

    # Добавляем проценты
    for i, count in enumerate(source_counts.values):
        percentage = count / len(df) * 100
        ax.text(count, i, f'  {percentage:.1f}%', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=config.VISUALIZATION_PARAMS['dpi'], bbox_inches='tight')
    plt.close()

    print(f"  ✓ {os.path.basename(output_path)}")


def plot_mel_spectrogram_examples(df, output_path):
    """
    Примеры mel-спектрограмм для разных категорий.
    """
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    axes = axes.flatten()

    categories = sorted(df['category'].unique())
    n_examples = min(6, len(categories))

    print("  Генерация примеров mel-спектрограмм...")

    for idx, category in enumerate(categories[:n_examples]):
        cat_df = df[df['category'] == category]
        if len(cat_df) == 0:
            continue

        # Берем случайный файл
        sample_row = cat_df.sample(1).iloc[0]
        filepath = sample_row['audio_path']

        # Загружаем аудио
        y, sr = load_audio(filepath, sr=config.TARGET_SAMPLE_RATE,
                          duration=config.ANALYSIS_PARAMS['clip_duration'])

        if y is None:
            axes[idx].text(0.5, 0.5, 'Ошибка загрузки',
                          ha='center', va='center', transform=axes[idx].transAxes)
            continue

        # Вычисляем mel-спектрограмму
        mel_spec = compute_mel_spectrogram(
            y, sr,
            n_mels=config.MEL_SPEC_PARAMS['n_mels'],
            n_fft=config.MEL_SPEC_PARAMS['n_fft'],
            hop_length=config.MEL_SPEC_PARAMS['hop_length'],
            fmin=config.MEL_SPEC_PARAMS['fmin'],
            fmax=config.MEL_SPEC_PARAMS['fmax'],
            to_db=True
        )

        # Визуализация
        img = librosa.display.specshow(
            mel_spec,
            sr=sr,
            hop_length=config.MEL_SPEC_PARAMS['hop_length'],
            x_axis='time',
            y_axis='mel',
            fmin=config.MEL_SPEC_PARAMS['fmin'],
            fmax=config.MEL_SPEC_PARAMS['fmax'],
            ax=axes[idx],
            cmap='viridis'
        )

        # Заголовок с информацией
        title = f"{category}\n"
        if 'primary_label' in sample_row and pd.notna(sample_row['primary_label']):
            title += f"Вид: {sample_row['primary_label']}"

        axes[idx].set_title(title, fontsize=10, fontweight='bold')
        axes[idx].set_xlabel('Время (с)', fontsize=9)
        axes[idx].set_ylabel('Частота (Hz)', fontsize=9)

        # Colorbar
        plt.colorbar(img, ax=axes[idx], format='%+2.0f dB')

    # Убираем пустые субплоты
    for idx in range(n_examples, 6):
        fig.delaxes(axes[idx])

    plt.suptitle('Примеры Mel-спектрограмм из разных категорий',
                fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(output_path, dpi=config.VISUALIZATION_PARAMS['dpi'], bbox_inches='tight')
    plt.close()

    print(f"  ✓ {os.path.basename(output_path)}")


def plot_feature_correlation(df, output_path):
    """
    Корреляционная матрица признаков.
    """
    # Выбираем числовые признаки
    numeric_features = [
        'duration_total', 'snr_db', 'clipping_ratio',
        'rms_mean', 'rms_std', 'spectral_centroid_mean',
        'spectral_rolloff_mean', 'zcr_mean'
    ]

    # Фильтруем только существующие колонки
    available_features = [f for f in numeric_features if f in df.columns]

    if len(available_features) < 2:
        print("  ⚠️  Недостаточно признаков для корреляционной матрицы")
        return

    corr_matrix = df[available_features].corr()

    fig, ax = plt.subplots(figsize=(10, 8))

    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                ax=ax)

    ax.set_title('Корреляционная матрица аудио признаков',
                fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(output_path, dpi=config.VISUALIZATION_PARAMS['dpi'], bbox_inches='tight')
    plt.close()

    print(f"  ✓ {os.path.basename(output_path)}")


def main():
    """
    Главная функция создания визуализаций.
    """
    # Загружаем результаты анализа
    results_path = os.path.join(config.STATS_DIR, 'full_analysis_results.csv')

    if not os.path.exists(results_path):
        print(f"ОШИБКА: Файл результатов не найден: {results_path}")
        print("Сначала запустите: python analyze_audio.py")
        return

    print("\n" + "="*60)
    print("СОЗДАНИЕ ВИЗУАЛИЗАЦИЙ")
    print("="*60)

    df = pd.read_csv(results_path)
    print(f"\nЗагружено записей: {len(df):,}")

    os.makedirs(config.PLOTS_DIR, exist_ok=True)

    # Генерируем графики
    print("\nСоздание графиков:")

    plot_duration_distribution(
        df,
        os.path.join(config.PLOTS_DIR, '01_duration_distribution.png')
    )

    plot_sample_rate_distribution(
        df,
        os.path.join(config.PLOTS_DIR, '02_sample_rate_distribution.png')
    )

    plot_snr_distribution(
        df,
        os.path.join(config.PLOTS_DIR, '03_snr_distribution.png')
    )

    plot_class_distribution(
        df,
        os.path.join(config.PLOTS_DIR, '04_class_distribution.png')
    )

    plot_category_distribution(
        df,
        os.path.join(config.PLOTS_DIR, '05_category_distribution.png')
    )

    plot_dataset_source_contribution(
        df,
        os.path.join(config.PLOTS_DIR, '06_dataset_sources.png')
    )

    plot_mel_spectrogram_examples(
        df,
        os.path.join(config.PLOTS_DIR, '07_mel_spectrogram_examples.png')
    )

    plot_feature_correlation(
        df,
        os.path.join(config.PLOTS_DIR, '08_feature_correlation.png')
    )

    print("\n" + "="*60)
    print("ВИЗУАЛИЗАЦИЯ ЗАВЕРШЕНА")
    print("="*60)
    print(f"\nГрафики сохранены в: {config.PLOTS_DIR}")


if __name__ == '__main__':
    main()
