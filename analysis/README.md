# Анализ и визуализация аудио датасета

Инструменты для анализа и визуализации финального объединенного датасета.

## 📋 Возможности

### Анализ данных
- ✅ **Duration distribution** - распределение длительности файлов
- ✅ **Sample rate analysis** - анализ частот дискретизации
- ✅ **SNR (Signal-to-Noise Ratio)** - оценка качества записей
- ✅ **Clipping detection** - обнаружение перегрузки
- ✅ **Class distribution** - анализ дисбаланса классов
- ✅ **Dataset contribution** - вклад разных источников
- ✅ **Spectral features** - спектральные характеристики

### Визуализация
- 📊 8 типов графиков с детальной статистикой
- 📈 Mel-спектрограммы примеров из каждой категории
- 🗺️ Корреляционная матрица признаков
- 📉 Long-tail distribution классов

## 🚀 Быстрый старт

### 1. Установка зависимостей

```bash
cd ~/pipeline/analysis
pip install -r requirements.txt
```

### 2. Запуск полного анализа (автоматически)

```bash
python run_analysis.py
```

Этот скрипт автоматически выполнит:
1. Создание стратифицированной выборки (10k файлов из 250k+)
2. Анализ аудио с извлечением признаков
3. Создание визуализаций

**Время выполнения:** ~20-30 минут (зависит от железа)

### 3. Или запуск по шагам (вручную)

```bash
# Шаг 1: Создание выборки
python sample_dataset.py

# Шаг 2: Анализ аудио
python analyze_audio.py

# Шаг 3: Визуализация
python visualize_results.py
```

## ⚙️ Конфигурация

Все настройки находятся в `config.py`:

```python
# Размер выборки для анализа
SAMPLE_SIZE = 10000  # из 250k+ файлов

# Параллельная обработка
N_JOBS = 8  # количество процессов

# Параметры mel-спектрограммы (winning solutions)
MEL_SPEC_PARAMS = {
    'n_mels': 128,
    'n_fft': 2048,
    'hop_length': 512,
    'fmin': 500,    # Hz
    'fmax': 16000,  # Hz
}

# Целевая частота дискретизации
TARGET_SAMPLE_RATE = 32000  # Hz
```

## 📁 Структура выходных данных

```
analysis/
├── outputs/
│   ├── sample_dataset.csv          # Информация о выборке
│   ├── stats/
│   │   ├── audio_statistics.json   # JSON с метриками
│   │   ├── full_analysis_results.csv  # Полная таблица
│   │   ├── analysis_report.txt     # Текстовый отчет
│   │   └── sample_statistics.txt   # Статистика выборки
│   └── plots/
│       ├── 01_duration_distribution.png
│       ├── 02_sample_rate_distribution.png
│       ├── 03_snr_distribution.png
│       ├── 04_class_distribution.png
│       ├── 05_category_distribution.png
│       ├── 06_dataset_sources.png
│       ├── 07_mel_spectrogram_examples.png
│       └── 08_feature_correlation.png
```

## 📊 Описание графиков

### 1. Duration Distribution
- Гистограмма и box plot длительности файлов
- Медиана и среднее значение
- Выявление выбросов

### 2. Sample Rate Distribution
- Распределение частот дискретизации
- Процент файлов, требующих ресемплинга
- Выделение целевой частоты (32kHz)

### 3. SNR Distribution
- Распределение Signal-to-Noise Ratio
- Violin plots по категориям
- Маркировка низкокачественных записей (<10 dB)

### 4. Class Distribution
- Топ-20 наиболее представленных видов
- Long-tail распределение (логарифмическая шкала)
- Статистика редких видов (<10 примеров)

### 5. Category Distribution
- Bar chart и pie chart по категориям (0-4)
- Процентное соотношение

### 6. Dataset Sources
- Вклад каждого датасета (BirdCLEF, FSD50K, DCASE, Xeno-Canto)
- Горизонтальный bar chart с процентами

### 7. Mel-Spectrogram Examples
- 6 примеров mel-спектрограмм из разных категорий
- Визуализация частотно-временной структуры
- Информация о виде

### 8. Feature Correlation
- Heatmap корреляций между признаками
- Выявление взаимосвязей

## 🔧 Стратегия выборки

Используется **стратифицированная выборка**:

1. **Пропорциональное представление категорий** (0-4)
2. **Балансировка по видам**:
   - Min 5 примеров на вид для включения
   - Max 500 примеров на вид (против доминирования)
3. **Гарантированное включение редких видов** (20% выборки)
4. **Представленность всех источников данных**

Результат: 10,000 файлов, репрезентативных для всего датасета.

## 📈 Извлекаемые признаки

Для каждого аудио файла:

**Метаинформация:**
- Duration, sample rate, channels, format

**Качество:**
- SNR (Signal-to-Noise Ratio)
- Clipping ratio

**Энергетика:**
- RMS mean/std
- Энергия по фреймам

**Спектральные:**
- Spectral centroid (яркость)
- Spectral rolloff (частотный баланс)
- Zero crossing rate

## 🖥️ Требования к системе

- **RAM:** минимум 8 GB (рекомендуется 16 GB)
- **CPU:** многопоточный процессор (используется multiprocessing)
- **Диск:** ~5 GB для выходных данных
- **Python:** 3.8+

## 📦 Зависимости

```
librosa >= 0.10.0
soundfile >= 0.12.0
numpy >= 1.23.0
pandas >= 2.0.0
matplotlib >= 3.7.0
seaborn >= 0.12.0
tqdm >= 4.65.0
scipy >= 1.10.0
```

## 🐛 Решение проблем

### Ошибка памяти (MemoryError)
```python
# В config.py уменьшите:
SAMPLE_SIZE = 5000  # вместо 10000
N_JOBS = 4  # вместо 8
```

### Медленная обработка
```python
# В config.py:
ANALYSIS_PARAMS['clip_duration'] = 3.0  # вместо 5.0
N_JOBS = 16  # увеличьте для мощных CPU
```

### Нет display (headless сервер)
- Уже настроено: `matplotlib.use('Agg')`
- Графики сохраняются в файлы, GUI не требуется

## 📝 Использование результатов

### Для научной работы
```
outputs/stats/analysis_report.txt  # Скопируйте статистики в paper
outputs/plots/*.png                # Вставьте графики в публикацию
```

### Для preprocessing pipeline
```python
import json
with open('outputs/stats/audio_statistics.json') as f:
    stats = json.load(f)

# Используйте медианную длительность для crop/pad
target_duration = stats['duration']['median']

# Фильтруйте по SNR
min_snr = 10  # dB
```

### Для curriculum learning
```python
# Загрузите полные результаты
df = pd.read_csv('outputs/stats/full_analysis_results.csv')

# Сортируйте по качеству
df_sorted = df.sort_values('snr_db', ascending=False)

# Начните обучение с высококачественных примеров
```

## 🔗 Интеграция с основным pipeline

```bash
# 1. Сначала объедините датасеты
cd ~/pipeline
python main.py

# 2. Затем запустите анализ
cd analysis
python run_analysis.py
```

## 📧 Поддержка

При возникновении проблем проверьте:
1. Существование `~/FINAL_DATASET/`
2. Наличие `metadata.csv` в каждой категории
3. Доступность аудио файлов
4. Установленные зависимости: `pip list | grep librosa`

---

**Основано на winning solutions BirdCLEF 2023-2025 и best practices биоакустики**
