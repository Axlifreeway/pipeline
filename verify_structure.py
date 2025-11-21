#!/usr/bin/env python3
"""
Скрипт для проверки структуры датасетов перед запуском main.py
Проверяет наличие всех необходимых папок и файлов
"""
import os
import sys
from pathlib import Path

# Цвета для терминала
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    END = '\033[0m'

def check_path(path, path_type="file", required=True):
    """
    Проверяет существование пути

    Args:
        path: путь для проверки
        path_type: 'file' или 'dir'
        required: обязательный ли путь

    Returns:
        tuple: (exists, message)
    """
    exists = False
    if path_type == "dir":
        exists = os.path.isdir(path)
    else:
        exists = os.path.isfile(path)

    status = f"{Colors.GREEN}✓{Colors.END}" if exists else f"{Colors.RED}✗{Colors.END}"
    req_mark = f"{Colors.RED}[REQUIRED]{Colors.END}" if required and not exists else ""

    message = f"{status} {path} {req_mark}"

    if exists and path_type == "dir":
        # Подсчет файлов в директории
        try:
            files = list(Path(path).rglob('*.*'))
            message += f" {Colors.BLUE}({len(files)} files){Colors.END}"
        except (PermissionError, OSError) as e:
            # Игнорируем ошибки доступа, но не системные ошибки
            pass

    return exists, message

def main():
    print(f"\n{Colors.BOLD}{'='*80}{Colors.END}")
    print(f"{Colors.BOLD}  ПРОВЕРКА СТРУКТУРЫ ДАТАСЕТОВ{Colors.END}")
    print(f"{Colors.BOLD}{'='*80}{Colors.END}\n")

    HOME_DIR = os.path.expanduser('~')
    all_ok = True
    warnings = []

    # ============================================================================
    # 1. BIRDCLEF MERGED
    # ============================================================================
    print(f"{Colors.BOLD}[1] BirdCLEF Merged Dataset{Colors.END}")
    print("-" * 80)

    birdclef_base = os.path.join(HOME_DIR, 'BirdCLEF_Merged')
    exists, msg = check_path(birdclef_base, "dir", required=True)
    print(msg)
    all_ok = all_ok and exists

    if exists:
        # Проверяем merged_train_audio
        audio_path = os.path.join(birdclef_base, 'merged_train_audio')
        exists, msg = check_path(audio_path, "dir", required=True)
        print(f"  {msg}")
        all_ok = all_ok and exists

        # Проверяем merged_metadata
        metadata_path = os.path.join(birdclef_base, 'merged_metadata', 'merged_train_metadata.csv')
        exists, msg = check_path(metadata_path, "file", required=True)
        print(f"  {msg}")
        all_ok = all_ok and exists

        # Проверяем taxonomy (опционально)
        taxonomy_path = os.path.join(birdclef_base, 'merged_metadata', 'merged_taxonomy.csv')
        exists, msg = check_path(taxonomy_path, "file", required=False)
        print(f"  {msg}")

        # Проверяем soundscapes (опционально)
        soundscapes_audio = os.path.join(birdclef_base, 'merged_labeled_soundscapes', 'audio')
        exists, msg = check_path(soundscapes_audio, "dir", required=False)
        print(f"  {msg}")
        if exists:
            soundscapes_labels = os.path.join(birdclef_base, 'merged_labeled_soundscapes', 'labels')
            exists, msg = check_path(soundscapes_labels, "dir", required=False)
            print(f"  {msg}")

        # Проверяем unlabeled soundscapes (опционально)
        unlabeled = os.path.join(birdclef_base, 'merged_unlabeled_soundscapes')
        exists, msg = check_path(unlabeled, "dir", required=False)
        print(f"  {msg}")

        # Проверяем other_classes_2025 (опционально)
        other_classes = os.path.join(birdclef_base, 'other_classes_2025', 'audio')
        exists, msg = check_path(other_classes, "dir", required=False)
        print(f"  {msg}")

    print()

    # ============================================================================
    # 2. FSD50K
    # ============================================================================
    print(f"{Colors.BOLD}[2] FSD50K Dataset{Colors.END}")
    print("-" * 80)

    fsd50k_base = os.path.join(HOME_DIR, 'FSD50K_birds', 'FSD50K_birds')
    exists, msg = check_path(fsd50k_base, "dir", required=True)
    print(msg)
    all_ok = all_ok and exists

    if exists:
        # Проверяем dev set
        dev_audio = os.path.join(fsd50k_base, 'dev_audio')
        exists, msg = check_path(dev_audio, "dir", required=True)
        print(f"  {msg}")
        all_ok = all_ok and exists

        dev_csv = os.path.join(fsd50k_base, 'ground_truth', 'dev.csv')
        exists, msg = check_path(dev_csv, "file", required=True)
        print(f"  {msg}")
        all_ok = all_ok and exists

        # Проверяем eval set
        eval_audio = os.path.join(fsd50k_base, 'eval_audio')
        exists, msg = check_path(eval_audio, "dir", required=True)
        print(f"  {msg}")
        all_ok = all_ok and exists

        eval_csv = os.path.join(fsd50k_base, 'ground_truth', 'eval.csv')
        exists, msg = check_path(eval_csv, "file", required=True)
        print(f"  {msg}")
        all_ok = all_ok and exists

        # Проверяем vocabulary (опционально)
        vocab = os.path.join(fsd50k_base, 'ground_truth', 'vocabulary.csv')
        exists, msg = check_path(vocab, "file", required=False)
        print(f"  {msg}")

    print()

    # ============================================================================
    # 3. DCASE 2024
    # ============================================================================
    print(f"{Colors.BOLD}[3] DCASE 2024 Task 5 Dataset{Colors.END}")
    print("-" * 80)

    dcase_base = os.path.join(HOME_DIR, 'DCASE2024Task5_birds', 'DCASE2024Task5_birds')
    exists, msg = check_path(dcase_base, "dir", required=True)
    print(msg)
    all_ok = all_ok and exists

    if exists:
        # Проверяем Development_Set
        dev_set = os.path.join(dcase_base, 'Development_Set')
        exists, msg = check_path(dev_set, "dir", required=True)
        print(f"  {msg}")
        all_ok = all_ok and exists

        if exists:
            # Training Set
            train_set = os.path.join(dev_set, 'Training_Set')
            exists, msg = check_path(train_set, "dir", required=True)
            print(f"    {msg}")
            all_ok = all_ok and exists

            # Validation Set
            val_set = os.path.join(dev_set, 'Validation_Set')
            exists, msg = check_path(val_set, "dir", required=True)
            print(f"    {msg}")
            all_ok = all_ok and exists

        # Проверяем CSV с классами
        train_classes = os.path.join(dcase_base, 'DCASE2024_task5_training_set_classes.csv')
        exists, msg = check_path(train_classes, "file", required=True)
        print(f"  {msg}")
        all_ok = all_ok and exists

        val_classes = os.path.join(dcase_base, 'DCASE2024_task5_validation_set_classes.csv')
        exists, msg = check_path(val_classes, "file", required=True)
        print(f"  {msg}")
        all_ok = all_ok and exists

    print()

    # ============================================================================
    # 4. XENO-CANTO
    # ============================================================================
    print(f"{Colors.BOLD}[4] Xeno-Canto Dataset{Colors.END}")
    print("-" * 80)

    xc_base = os.path.join(HOME_DIR, 'xeno_canto_downloads')
    exists, msg = check_path(xc_base, "dir", required=True)
    print(msg)
    all_ok = all_ok and exists

    if exists:
        # Проверяем audio
        audio_path = os.path.join(xc_base, 'audio')
        exists, msg = check_path(audio_path, "dir", required=True)
        print(f"  {msg}")
        all_ok = all_ok and exists

        # Проверяем metadata
        metadata = os.path.join(xc_base, 'downloaded_metadata.csv')
        exists, msg = check_path(metadata, "file", required=True)
        print(f"  {msg}")
        all_ok = all_ok and exists

        # Проверяем taxonomy (опционально)
        taxonomy = os.path.join(xc_base, 'downloaded_taxonomy.csv')
        exists, msg = check_path(taxonomy, "file", required=False)
        print(f"  {msg}")

    print()

    # ============================================================================
    # ИТОГИ
    # ============================================================================
    print(f"{Colors.BOLD}{'='*80}{Colors.END}")

    if all_ok:
        print(f"{Colors.GREEN}{Colors.BOLD}✓ ВСЕ ОБЯЗАТЕЛЬНЫЕ ПУТИ НАЙДЕНЫ{Colors.END}")
        print(f"\n{Colors.GREEN}Можно запускать:{Colors.END} python main.py")
    else:
        print(f"{Colors.RED}{Colors.BOLD}✗ НЕКОТОРЫЕ ОБЯЗАТЕЛЬНЫЕ ПУТИ НЕ НАЙДЕНЫ{Colors.END}")
        print(f"\n{Colors.YELLOW}Исправьте структуру папок перед запуском main.py{Colors.END}")

    print(f"{Colors.BOLD}{'='*80}{Colors.END}\n")

    # Проверяем существование FINAL_DATASET (предупреждение)
    final_dataset = os.path.join(HOME_DIR, 'FINAL_DATASET')
    if os.path.exists(final_dataset):
        print(f"{Colors.YELLOW}⚠ ВНИМАНИЕ:{Colors.END} Папка FINAL_DATASET уже существует.")
        print(f"  Путь: {final_dataset}")
        print(f"  Данные будут {Colors.BOLD}дополнены{Colors.END} (не перезаписаны).\n")

    return 0 if all_ok else 1

if __name__ == '__main__':
    sys.exit(main())
