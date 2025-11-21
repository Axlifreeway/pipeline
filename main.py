import os
import sys

# Добавляем путь к модулю config
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

from processors import process_birdclef, process_fsd50k, process_dcase, process_xenocanto
from processors.utils import TaxonomyManager, setup_directories

def main():
    """Главная функция, управляющая всем процессом."""

    print("\n" + "="*80)
    print("  ПАЙПЛАЙН ОБЪЕДИНЕНИЯ ДАТАСЕТОВ ДЛЯ BIRD AUDIO CLASSIFICATION")
    print("="*80)

    # Показываем режим работы
    if config.TEST_MODE:
        print("\n⚠️  РЕЖИМ: ТЕСТОВЫЙ")
        print("   Будет обработана только часть данных для проверки:")
        for dataset, limit in config.TEST_LIMITS.items():
            print(f"   - {dataset}: {limit} файлов")
        print("\n   Для обработки всех данных установите TEST_MODE=False в config.py\n")
    else:
        print("\n✓  РЕЖИМ: ПОЛНЫЙ")
        print("   Будут обработаны ВСЕ датасеты целиком\n")

    # Получаем настройки из config
    SOURCE_DATA_ROOT = config.SOURCE_DATA_ROOT
    FINAL_DATASET_ROOT = config.FINAL_DATASET_ROOT

    print(f"Источник данных: {SOURCE_DATA_ROOT}")
    print(f"Результат будет в: {FINAL_DATASET_ROOT}")
    print("="*80 + "\n")

    # 1. Создание основной структуры папок
    dest_paths = setup_directories(FINAL_DATASET_ROOT)

    # 2. Инициализация менеджера таксономии
    taxonomy_manager = TaxonomyManager(dest_paths['taxonomy'])

    # 3. Последовательная обработка датасетов
    # --- ШАГ 1: Обработка BirdCLEF ---
    process_birdclef(
        source_root=SOURCE_DATA_ROOT,
        dest_paths=dest_paths,
        taxonomy_manager=taxonomy_manager,
        config=config
    )

    # --- ШАГ 2: Обработка FSD50K ---
    process_fsd50k(
        source_root=SOURCE_DATA_ROOT,
        dest_paths=dest_paths,
        taxonomy_manager=taxonomy_manager,
        config=config
    )

    # --- ШАГ 3: Обработка DCASE ---
    process_dcase(
        source_root=SOURCE_DATA_ROOT,
        dest_paths=dest_paths,
        taxonomy_manager=taxonomy_manager,
        config=config
    )

    # --- ШАГ 4: Обработка Xeno-Canto ---
    process_xenocanto(
        source_root=SOURCE_DATA_ROOT,
        dest_paths=dest_paths,
        taxonomy_manager=taxonomy_manager,
        config=config
    )

    print("\n" + "="*80)
    print("✓ ВЕСЬ ПРОЦЕСС СЛИЯНИЯ ЗАВЕРШЕН УСПЕШНО!")
    print("="*80)
    print(f"\nИтоговый датасет собран в: {FINAL_DATASET_ROOT}")
    print("\nСтруктура:")
    for cat_name, cat_path in dest_paths.items():
        if os.path.isdir(cat_path):
            audio_dir = os.path.join(cat_path, 'audio')
            if os.path.exists(audio_dir):
                file_count = len([f for f in os.listdir(audio_dir) if os.path.isfile(os.path.join(audio_dir, f))])
                print(f"  - {cat_name}: {file_count} файлов")
    print("\n" + "="*80)


if __name__ == '__main__':
    main()