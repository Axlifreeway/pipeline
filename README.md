# Pipeline для объединения датасетов Bird Audio Classification

Пайплайн для объединения данных из BirdCLEF, FSD50K, DCASE 2024 и Xeno-Canto в единый структурированный датасет.

## 📋 Содержание

- [Быстрый старт](#быстрый-старт)
- [Структура проекта](#структура-проекта)
- [Конфигурация](#конфигурация)
- [Категории данных](#категории-данных)
- [Тестовый режим](#тестовый-режим)

## 🚀 Быстрый старт

### 1. Проверка структуры датасетов

```bash
cd ~/pipeline
python3 verify_structure.py
```

Этот скрипт проверит наличие всех необходимых папок и файлов. Все обязательные пути должны быть помечены зеленой галочкой ✓.

**Ожидаемые датасеты:**
- `~/BirdCLEF_Merged/` - объединенные данные BirdCLEF 2021-2025
- `~/FSD50K_birds/FSD50K_birds/` - FSD50K датасет
- `~/DCASE2024Task5_birds/DCASE2024Task5_birds/` - DCASE 2024 Task 5
- `~/xeno_canto_downloads/` - Xeno-Canto recordings

### 2. Настройка конфигурации

Отредактируйте `config.py`:

```python
# ТЕСТОВЫЙ РЕЖИМ (рекомендуется для первого запуска)
TEST_MODE = True  # True = только часть данных, False = все данные

# Лимиты для тестового режима
TEST_LIMITS = {
    'birdclef': 500,       # Из ~146,775 файлов
    'xenocanto': 300,      # Из ~141,040 файлов
    # ... и т.д.
}
```

### 3. Запуск в тестовом режиме

```bash
cd ~/pipeline
python3 main.py
```

**В тестовом режиме** будет обработано:
- BirdCLEF: 500 файлов + 50 soundscapes + 50 unlabeled + 100 other
- FSD50K: 200 dev + 100 eval
- DCASE: 100 птиц + 50 других
- Xeno-Canto: 300 файлов

**Итого: ~1,450 файлов** вместо ~300,000+ (обработка займет ~5-10 минут вместо нескольких часов)

### 4. Проверка результатов

Результат будет в `~/FINAL_DATASET/` со структурой:

```
FINAL_DATASET/
├── type0_negative_examples/    # Не-птицы
│   ├── audio/
│   └── metadata.csv
├── type1_unlabeled/            # Без разметки
│   ├── audio/
│   └── metadata.csv
├── type2_weak_generic/         # Общая метка "bird"
│   ├── audio/
│   └── metadata.csv
├── type3_weak_specific/        # Конкретный вид (слабая разметка)
│   ├── audio/
│   └── metadata.csv
├── type4_strong_specific/      # Конкретный вид + временные метки
│   ├── audio/
│   └── metadata.csv
└── taxonomy/
    └── taxonomy.csv            # Единая таксономия
```

### 5. Запуск на всех данных

После успешного тестового запуска:

1. Откройте `config.py`
2. Измените `TEST_MODE = False`
3. Запустите снова: `python3 main.py`

**⚠️ Внимание:** Полная обработка ~300,000+ файлов займет несколько часов и потребует ~50-100 GB свободного места.

## 📁 Структура проекта

```
pipeline/
├── main.py                  # Главный скрипт
├── config.py                # Конфигурация
├── verify_structure.py      # Проверка структуры датасетов
├── README.md               # Эта инструкция
├── processors/
│   ├── __init__.py
│   ├── birdclef.py         # Обработчик BirdCLEF Merged
│   ├── fsd50k.py           # Обработчик FSD50K
│   ├── dcase2024.py        # Обработчик DCASE 2024
│   ├── xenocanto.py        # Обработчик Xeno-Canto
│   └── utils.py            # Утилиты (таксономия, верификация)
└── analysis/               # Анализ и веб-визуализация
    ├── run_analysis.py
    ├── web_viewer/
    └── ...
```

## ⚙️ Конфигурация

Все настройки находятся в `config.py`:

### Режим работы

```python
TEST_MODE = True  # True/False
```

### Пути

```python
SOURCE_DATA_ROOT = os.path.expanduser('~')  # Где лежат исходные датасеты
FINAL_DATASET_ROOT = os.path.join(HOME_DIR, 'FINAL_DATASET')  # Куда сохранять
```

### Лимиты для тестового режима

```python
TEST_LIMITS = {
    'birdclef': 500,
    'birdclef_soundscapes': 50,
    'birdclef_unlabeled': 50,
    'birdclef_other': 100,
    'fsd50k_dev': 200,
    'fsd50k_eval': 100,
    'dcase_birds': 100,
    'dcase_other': 50,
    'xenocanto': 300,
}
```

### Параметры обработки

```python
TARGET_SAMPLE_RATE = 32000  # Ресемплинг для DCASE
FSD50K_BIRD_LABELS = {...}  # Метки для определения птиц в FSD50K
```

## 📊 Категории данных

### Type 0 - Negative Examples (не-птицы)
- FSD50K файлы без меток птиц
- DCASE другие животные (HT, MT, HB, ME, RD, PW)
- BirdCLEF 2025 other_classes
- Xeno-Canto записи с grp != 'birds'

### Type 1 - Unlabeled (без разметки)
- BirdCLEF unlabeled soundscapes

### Type 2 - Weak Generic Labels (общая метка)
- FSD50K файлы с общими метками "Bird", "Bird_vocalization", "Chirp_and_tweet"

### Type 3 - Weak Specific Labels (конкретный вид)
- BirdCLEF train_audio (все годы)
- Xeno-Canto птицы (grp='birds')

### Type 4 - Strong Specific Labels (вид + временные метки)
- BirdCLEF labeled soundscapes
- DCASE птицы (BV, JD, WMW, PB, PB24)

## 🧪 Тестовый режим

### Зачем нужен?

1. **Быстрая проверка** - протестировать работу пайплайна за минуты
2. **Отладка** - убедиться что все пути правильные
3. **Экономия места** - не занимать сразу 100 GB

### Как работает?

При `TEST_MODE = True`:
- Каждый датасет обрабатывается частично
- Берутся первые N файлов согласно `TEST_LIMITS`
- Выводится информация о лимитах
- Создается та же структура что и в полном режиме

### Пример вывода

```
⚠️  РЕЖИМ: ТЕСТОВЫЙ
   Будет обработана только часть данных для проверки:
   - birdclef: 500 файлов
   - xenocanto: 300 файлов
   ...
```

## 📈 После обработки

### Анализ датасета

```bash
cd ~/pipeline/analysis
pip install -r requirements.txt
python run_analysis.py
```

Создаст:
- Статистики в `outputs/stats/`
- Графики в `outputs/plots/`
- Выборку для анализа

### Веб-визуализация

```bash
cd ~/pipeline/analysis/web_viewer
python app.py
```

Откройте в браузере: `http://localhost:5000`

## 🔧 Решение проблем

### "Папка не найдена"

Запустите `python3 verify_structure.py` - он покажет какие пути отсутствуют.

### "Permission denied"

```bash
chmod +x verify_structure.py
chmod +x main.py
```

### Ошибки импорта

```bash
pip install pandas tqdm librosa soundfile scipy
```

### Медленная обработка

1. Убедитесь что `TEST_MODE = True` для первого запуска
2. Уменьшите лимиты в `TEST_LIMITS`
3. Проверьте скорость диска (SSD быстрее HDD)

### Нехватка места

Полный датасет требует ~50-100 GB. Проверьте:
```bash
df -h ~/FINAL_DATASET
```

## 📝 Примечания

- **BirdCLEF Merged** содержит данные с 2021 по 2025 годы уже объединенными
- **Вложенная структура** FSD50K и DCASE автоматически обрабатывается
- **Дубликаты** файлов исключаются по имени
- **Таксономия** строится единая для всех датасетов
- **Метаданные** сохраняются в CSV с информацией об источнике

## 🎯 Следующие шаги

1. ✅ Запустите `verify_structure.py`
2. ✅ Протестируйте с `TEST_MODE = True`
3. ✅ Проверьте `~/FINAL_DATASET/`
4. ⏭️ Запустите полную обработку с `TEST_MODE = False`
5. ⏭️ Проанализируйте результаты через `analysis/`

---

**Основано на winning solutions BirdCLEF 2023-2025**
