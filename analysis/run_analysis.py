"""
Главный скрипт для запуска полного анализа датасета.

Выполняет последовательно:
1. Создание выборки (sample_dataset.py)
2. Анализ аудио (analyze_audio.py)
3. Визуализация (visualize_results.py)
"""
import os
import sys
import time
from datetime import datetime


def print_header(text):
    """Красивый заголовок."""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")


def run_step(step_name, module_name):
    """
    Запуск одного шага анализа.

    Args:
        step_name: название шага для вывода
        module_name: имя модуля для импорта
    """
    print_header(f"ШАГ: {step_name}")
    start_time = time.time()

    try:
        # Динамический импорт и запуск
        module = __import__(module_name)
        module.main()

        elapsed = time.time() - start_time
        print(f"\n✓ Шаг '{step_name}' завершен за {elapsed:.1f} сек")
        return True

    except Exception as e:
        elapsed = time.time() - start_time
        print(f"\n✗ ОШИБКА на шаге '{step_name}' (после {elapsed:.1f} сек):")
        print(f"  {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """
    Главная функция - запускает весь pipeline анализа.
    """
    overall_start = time.time()

    print("\n" + "="*70)
    print("  ПОЛНЫЙ АНАЛИЗ ДАТАСЕТА - АВТОМАТИЧЕСКИЙ ЗАПУСК")
    print("="*70)
    print(f"  Начало: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)

    # Проверяем наличие финального датасета
    import config

    if not os.path.exists(config.FINAL_DATASET_ROOT):
        print(f"\n✗ ОШИБКА: Финальный датасет не найден:")
        print(f"  {config.FINAL_DATASET_ROOT}")
        print("\nСначала запустите основной pipeline (main.py)")
        return

    print(f"\n✓ Финальный датасет найден: {config.FINAL_DATASET_ROOT}")

    # Создаем выходные директории
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    os.makedirs(config.STATS_DIR, exist_ok=True)

    # ========== ШАГ 1: СОЗДАНИЕ ВЫБОРКИ ==========
    success = run_step("1/3 - Создание стратифицированной выборки", "sample_dataset")
    if not success:
        print("\n✗ Pipeline прерван из-за ошибки")
        return

    # ========== ШАГ 2: АНАЛИЗ АУДИО ==========
    success = run_step("2/3 - Анализ аудио файлов", "analyze_audio")
    if not success:
        print("\n✗ Pipeline прерван из-за ошибки")
        return

    # ========== ШАГ 3: ВИЗУАЛИЗАЦИЯ ==========
    success = run_step("3/3 - Создание визуализаций", "visualize_results")
    if not success:
        print("\n✗ Pipeline прерван из-за ошибки")
        return

    # ========== ФИНАЛИЗАЦИЯ ==========
    overall_elapsed = time.time() - overall_start

    print_header("АНАЛИЗ УСПЕШНО ЗАВЕРШЕН")

    print(f"Общее время выполнения: {overall_elapsed/60:.1f} минут")
    print(f"\nРезультаты сохранены в: {config.OUTPUT_DIR}")
    print(f"  - Статистики: {config.STATS_DIR}")
    print(f"  - Графики: {config.PLOTS_DIR}")

    # Список созданных файлов
    print("\nСозданные файлы:")

    stats_files = []
    if os.path.exists(config.STATS_DIR):
        stats_files = [f for f in os.listdir(config.STATS_DIR) if os.path.isfile(os.path.join(config.STATS_DIR, f))]
        print(f"\n  Статистики ({len(stats_files)} файлов):")
        for f in sorted(stats_files):
            print(f"    - {f}")

    plot_files = []
    if os.path.exists(config.PLOTS_DIR):
        plot_files = [f for f in os.listdir(config.PLOTS_DIR) if f.endswith('.png')]
        print(f"\n  Графики ({len(plot_files)} файлов):")
        for f in sorted(plot_files):
            print(f"    - {f}")

    print("\n" + "="*70)
    print("  Для просмотра результатов:")
    print(f"    cd {config.OUTPUT_DIR}")
    print("    ls -lh stats/")
    print("    ls -lh plots/")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
