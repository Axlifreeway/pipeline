"""
Утилиты для анализа аудио данных
Основано на winning solutions BirdCLEF и best practices
"""
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


def load_audio(filepath, sr=32000, duration=None, offset=0.0):
    """
    Загрузка аудио файла с унификацией параметров.

    Args:
        filepath: путь к аудио файлу
        sr: целевая частота дискретизации
        duration: длительность загрузки (None = весь файл)
        offset: смещение начала (секунды)

    Returns:
        y: аудио сигнал (mono)
        sr: частота дискретизации
    """
    try:
        y, orig_sr = librosa.load(filepath, sr=sr, mono=True, duration=duration, offset=offset)
        return y, sr
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None, None


def get_audio_info(filepath):
    """
    Получение метаинформации об аудио файле без полной загрузки.

    Returns:
        dict с информацией: duration, sr, channels, format
    """
    try:
        info = sf.info(filepath)
        return {
            'duration': info.duration,
            'sample_rate': info.samplerate,
            'channels': info.channels,
            'format': info.format,
            'subtype': info.subtype,
        }
    except Exception as e:
        # Fallback: используем librosa
        try:
            y, sr = librosa.load(filepath, sr=None)
            return {
                'duration': len(y) / sr,
                'sample_rate': sr,
                'channels': 1 if y.ndim == 1 else y.shape[0],
                'format': Path(filepath).suffix,
                'subtype': 'unknown',
            }
        except Exception as e2:
            print(f"Error getting info for {filepath}: {e2}")
            return None


def compute_rms_energy(y, frame_length=2048, hop_length=512):
    """
    Вычисление RMS энергии сигнала.

    Returns:
        rms: массив RMS значений по фреймам
    """
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    return rms


def compute_snr(y, sr, top_db=60):
    """
    Оценка Signal-to-Noise Ratio.

    Метод: берем топ 20% энергетических фреймов как сигнал,
           нижние 20% как шум.

    Returns:
        snr_db: SNR в децибелах
    """
    # Вычисляем RMS энергию
    rms = compute_rms_energy(y)

    # Конвертируем в dB
    rms_db = librosa.amplitude_to_db(rms, ref=np.max)

    # Сортируем
    rms_sorted = np.sort(rms_db)

    # Топ 20% - сигнал, низ 20% - шум
    n = len(rms_sorted)
    signal_power = np.mean(rms_sorted[int(0.8*n):])
    noise_power = np.mean(rms_sorted[:int(0.2*n)])

    snr_db = signal_power - noise_power

    return max(0, snr_db)  # Минимум 0


def detect_clipping(y, threshold=0.99):
    """
    Определение клиппинга (перегрузки) в аудио.

    Returns:
        clipping_ratio: доля клиппированных сэмплов
        is_clipped: True если превышен порог
    """
    clipped_samples = np.sum(np.abs(y) >= threshold)
    total_samples = len(y)
    clipping_ratio = clipped_samples / total_samples

    return clipping_ratio


def remove_silence(y, sr, top_db=60, frame_length=2048, hop_length=512):
    """
    Удаление тишины из аудио (winning solutions approach).

    Returns:
        y_trimmed: аудио без тишины в начале/конце
        trim_indices: индексы обрезки
    """
    y_trimmed, index = librosa.effects.trim(
        y,
        top_db=top_db,
        frame_length=frame_length,
        hop_length=hop_length
    )

    return y_trimmed, index


def normalize_audio(y, method='peak', target_level=-1.0):
    """
    Нормализация громкости аудио.

    Args:
        method: 'peak' или 'rms'
        target_level: целевой уровень в dB

    Returns:
        y_normalized: нормализованное аудио
    """
    if method == 'peak':
        # Peak normalization
        peak = np.abs(y).max()
        if peak > 0:
            y_normalized = y / peak
            # Scale to target dB
            target_amplitude = 10 ** (target_level / 20)
            y_normalized = y_normalized * target_amplitude
        else:
            y_normalized = y

    elif method == 'rms':
        # RMS normalization
        rms = np.sqrt(np.mean(y**2))
        if rms > 0:
            target_rms = 10 ** (target_level / 20)
            y_normalized = y * (target_rms / rms)
        else:
            y_normalized = y

    else:
        raise ValueError(f"Unknown normalization method: {method}")

    # Clip to [-1, 1]
    y_normalized = np.clip(y_normalized, -1.0, 1.0)

    return y_normalized


def compute_mel_spectrogram(y, sr, n_mels=128, n_fft=2048, hop_length=512,
                            fmin=500, fmax=16000, power=2.0, to_db=True):
    """
    Вычисление mel-спектрограммы (стандарт winning solutions).

    Returns:
        mel_spec: mel-спектрограмма (в dB если to_db=True)
    """
    # Вычисляем mel-спектрограмму
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmin=fmin,
        fmax=fmax,
        power=power
    )

    if to_db:
        # Конвертация в децибелы
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    else:
        return mel_spec


def apply_pcen(mel_spec, sr, hop_length=512, gain=0.98, bias=2, power=0.5, eps=1e-6):
    """
    Per-Channel Energy Normalization (PCEN).
    Используется в Google Perch и других современных системах.

    Более робастен к изменениям громкости чем log scaling.
    """
    pcen_spec = librosa.pcen(
        mel_spec,
        sr=sr,
        hop_length=hop_length,
        gain=gain,
        bias=bias,
        power=power,
        eps=eps
    )

    return pcen_spec


def extract_audio_features(filepath, sr=32000, duration=5.0):
    """
    Извлечение набора признаков из аудио файла.

    Returns:
        dict с признаками или None при ошибке
    """
    # Загружаем аудио
    y, sr_loaded = load_audio(filepath, sr=sr, duration=duration)

    if y is None:
        return None

    # Базовая информация
    info = get_audio_info(filepath)
    if info is None:
        return None

    # Вычисляем признаки
    features = {
        # Метаинформация
        'filepath': str(filepath),
        'duration_total': info['duration'],
        'sample_rate_original': info['sample_rate'],
        'channels': info['channels'],
        'format': info['format'],

        # Длительность загруженного отрезка
        'duration_analyzed': len(y) / sr,

        # Качество
        'snr_db': compute_snr(y, sr),
        'clipping_ratio': detect_clipping(y),

        # Энергетические характеристики
        'rms_mean': float(np.sqrt(np.mean(y**2))),
        'rms_std': float(np.std(librosa.feature.rms(y=y)[0])),

        # Спектральные характеристики
        'spectral_centroid_mean': float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))),
        'spectral_rolloff_mean': float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))),

        # Zero crossing rate
        'zcr_mean': float(np.mean(librosa.feature.zero_crossing_rate(y))),
    }

    return features


def stratified_sample(df, column, n_samples, min_per_class=1, max_per_class=None, random_state=42):
    """
    Стратифицированная выборка из DataFrame.

    Args:
        df: pandas DataFrame
        column: колонка для стратификации
        n_samples: общее количество сэмплов
        min_per_class: минимум сэмплов на класс
        max_per_class: максимум сэмплов на класс (None = без ограничения)
        random_state: seed для воспроизводимости

    Returns:
        sampled_df: выборка
    """
    import pandas as pd
    np.random.seed(random_state)

    # Подсчитываем распределение классов
    class_counts = df[column].value_counts()

    # Фильтруем классы с достаточным количеством примеров
    valid_classes = class_counts[class_counts >= min_per_class].index

    # Фильтруем DataFrame
    df_filtered = df[df[column].isin(valid_classes)].copy()

    # Вычисляем пропорции
    total_filtered = len(df_filtered)
    class_proportions = df_filtered[column].value_counts(normalize=True)

    # Вычисляем количество сэмплов на класс
    samples_per_class = (class_proportions * n_samples).round().astype(int)

    # Применяем max_per_class если задано
    if max_per_class is not None:
        samples_per_class = samples_per_class.clip(upper=max_per_class)

    # Корректируем, чтобы сумма была равна n_samples
    while samples_per_class.sum() > n_samples:
        # Уменьшаем самые большие классы
        max_class = samples_per_class.idxmax()
        samples_per_class[max_class] -= 1

    while samples_per_class.sum() < n_samples:
        # Увеличиваем случайный класс
        random_class = np.random.choice(samples_per_class.index)
        samples_per_class[random_class] += 1

    # Производим выборку
    sampled_dfs = []
    for class_val, n in samples_per_class.items():
        class_df = df_filtered[df_filtered[column] == class_val]
        if len(class_df) <= n:
            # Берем все
            sampled_dfs.append(class_df)
        else:
            # Случайная выборка
            sampled_dfs.append(class_df.sample(n=n, random_state=random_state))

    # Объединяем
    result = pd.concat(sampled_dfs, ignore_index=True)

    # Перемешиваем
    result = result.sample(frac=1, random_state=random_state).reset_index(drop=True)

    return result
