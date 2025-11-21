"""
Flask веб-сервер для просмотра результатов анализа датасета.

Функции:
- Просмотр статистик и графиков
- Прослушивание аудио примеров
- Фильтрация и поиск по данным
- Интерактивная таблица
"""
import os
import sys
import json
from pathlib import Path
from flask import Flask, render_template, jsonify, send_file, request
import pandas as pd

# Добавляем родительскую директорию в path для импорта config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

app = Flask(__name__)
app.config['SECRET_KEY'] = 'bird-dataset-analysis-2025'

# Пути к данным
STATS_DIR = config.STATS_DIR
PLOTS_DIR = config.PLOTS_DIR
ANALYSIS_RESULTS_PATH = os.path.join(STATS_DIR, 'full_analysis_results.csv')
STATISTICS_JSON_PATH = os.path.join(STATS_DIR, 'audio_statistics.json')


def load_statistics():
    """Загрузка JSON статистик."""
    if not os.path.exists(STATISTICS_JSON_PATH):
        return None
    with open(STATISTICS_JSON_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_analysis_data():
    """Загрузка полных результатов анализа."""
    if not os.path.exists(ANALYSIS_RESULTS_PATH):
        return None
    return pd.read_csv(ANALYSIS_RESULTS_PATH)


@app.route('/')
def index():
    """Главная страница с обзором статистик."""
    stats = load_statistics()

    if stats is None:
        return render_template('error.html',
                             message="Статистики не найдены. Запустите сначала: python run_analysis.py")

    # Получаем список доступных графиков
    plots = []
    if os.path.exists(PLOTS_DIR):
        plots = sorted([f for f in os.listdir(PLOTS_DIR) if f.endswith('.png')])

    return render_template('index.html', stats=stats, plots=plots)


@app.route('/api/statistics')
def api_statistics():
    """API endpoint для получения статистик."""
    stats = load_statistics()
    if stats is None:
        return jsonify({'error': 'Statistics not found'}), 404
    return jsonify(stats)


@app.route('/plots')
def plots():
    """Страница с графиками."""
    if not os.path.exists(PLOTS_DIR):
        return render_template('error.html',
                             message="Графики не найдены. Запустите: python visualize_results.py")

    plots = sorted([f for f in os.listdir(PLOTS_DIR) if f.endswith('.png')])

    return render_template('plots.html', plots=plots)


@app.route('/plot/<filename>')
def plot_image(filename):
    """Отдача изображения графика."""
    filepath = os.path.join(PLOTS_DIR, filename)
    if not os.path.exists(filepath):
        return "Plot not found", 404
    return send_file(filepath, mimetype='image/png')


@app.route('/data')
def data_table():
    """Страница с интерактивной таблицей данных."""
    df = load_analysis_data()

    if df is None:
        return render_template('error.html',
                             message="Данные не найдены. Запустите: python analyze_audio.py")

    # Получаем информацию о колонках
    columns = df.columns.tolist()

    # Уникальные значения для фильтров
    categories = sorted(df['category'].unique().tolist()) if 'category' in df.columns else []
    sources = sorted(df['source_dataset'].unique().tolist()) if 'source_dataset' in df.columns else []

    return render_template('data_table.html',
                         columns=columns,
                         categories=categories,
                         sources=sources,
                         total_records=len(df))


@app.route('/api/data')
def api_data():
    """API endpoint для получения данных таблицы с фильтрацией."""
    df = load_analysis_data()

    if df is None:
        return jsonify({'error': 'Data not found'}), 404

    # Параметры пагинации
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 50))

    # Фильтры
    category = request.args.get('category', None)
    source = request.args.get('source_dataset', None)
    min_snr = request.args.get('min_snr', None)
    max_snr = request.args.get('max_snr', None)

    # Применяем фильтры
    filtered_df = df.copy()

    if category:
        filtered_df = filtered_df[filtered_df['category'] == category]

    if source:
        filtered_df = filtered_df[filtered_df['source_dataset'] == source]

    if min_snr:
        filtered_df = filtered_df[filtered_df['snr_db'] >= float(min_snr)]

    if max_snr:
        filtered_df = filtered_df[filtered_df['snr_db'] <= float(max_snr)]

    # Пагинация
    total = len(filtered_df)
    start = (page - 1) * per_page
    end = start + per_page

    # Заменяем NaN и infinity на None для корректной JSON сериализации
    page_df = filtered_df.iloc[start:end].copy()

    # Более надежная замена NaN, Inf и -Inf
    import numpy as np
    page_df = page_df.replace([np.nan, np.inf, -np.inf], None)
    page_data = page_df.to_dict(orient='records')

    return jsonify({
        'data': page_data,
        'total': total,
        'page': page,
        'per_page': per_page,
        'total_pages': (total + per_page - 1) // per_page
    })


@app.route('/audio/<path:filename>')
def audio_file(filename):
    """Отдача аудио файла для прослушивания."""
    # Если путь относительный, добавляем корень датасета
    if not filename.startswith('/'):
        filepath = os.path.join(config.FINAL_DATASET_ROOT, filename)
    else:
        filepath = filename

    if not os.path.exists(filepath):
        return "Audio file not found", 404

    # Определяем MIME type
    ext = os.path.splitext(filepath)[1].lower()
    mime_types = {
        '.mp3': 'audio/mpeg',
        '.wav': 'audio/wav',
        '.ogg': 'audio/ogg',
        '.flac': 'audio/flac'
    }
    mime_type = mime_types.get(ext, 'audio/mpeg')

    return send_file(filepath, mimetype=mime_type)


@app.route('/audio_player')
def audio_player():
    """Страница для прослушивания аудио примеров."""
    df = load_analysis_data()

    if df is None:
        return render_template('error.html',
                             message="Данные не найдены")

    # Выбираем случайные примеры из каждой категории
    samples = []
    for category in sorted(df['category'].unique()):
        cat_df = df[df['category'] == category]
        sample = cat_df.sample(min(5, len(cat_df))).to_dict(orient='records')

        # Преобразуем пути к относительным от FINAL_DATASET_ROOT для URL
        for s in sample:
            if 'audio_path' in s and s['audio_path']:
                # Делаем путь относительным от корня датасета
                s['audio_url'] = s['audio_path'].replace(config.FINAL_DATASET_ROOT + '/', '')

        samples.extend(sample)

    return render_template('audio_player.html', samples=samples)


@app.route('/country_map')
def country_map():
    """Страница с картой распределения по странам."""
    df = load_analysis_data()

    if df is None:
        return render_template('error.html',
                             message="Данные не найдены")

    # Словарь координат центров стран
    country_coords = {
        'Malaysia': (4.2105, 101.9758), 'Indonesia': (-0.7893, 113.9213),
        'Russian Federation': (61.5240, 105.3188), 'Colombia': (4.5709, -74.2973),
        'Philippines': (12.8797, 121.7740), 'Ecuador': (-1.8312, -78.1834),
        'Saudi Arabia': (23.8859, 45.0792), 'Tanzania': (-6.3690, 34.8888),
        'Bolivia': (-16.2902, -63.5887), 'Peru': (-9.1900, -75.0152),
        'Japan': (36.2048, 138.2529), 'Mexico': (23.6345, -102.5528),
        'Papua New Guinea': (-6.3150, 143.9555), 'United Arab Emirates': (23.4241, 53.8478),
        'Chile': (-35.6751, -71.5430), 'Gambia': (13.4432, -15.3101),
        'Thailand': (15.8700, 100.9925), 'Panama': (8.5380, -80.7821),
        'Argentina': (-38.4161, -63.6167), 'United States': (37.0902, -95.7129),
        'Brazil': (-14.2350, -51.9253), 'India': (20.5937, 78.9629),
        'China': (35.8617, 104.1954), 'Australia': (-25.2744, 133.7751),
        'Canada': (56.1304, -106.3468), 'South Africa': (-30.5595, 22.9375),
        'Costa Rica': (9.7489, -83.7534), 'Venezuela': (6.4238, -66.5897),
        'Guatemala': (15.7835, -90.2308), 'Honduras': (15.2000, -86.2419),
        'Nicaragua': (12.8654, -85.2072), 'Vietnam': (14.0583, 108.2772),
        'Cambodia': (12.5657, 104.9910), 'Laos': (19.8563, 102.4955),
        'Myanmar': (21.9162, 95.9560), 'Bangladesh': (23.6850, 90.3563),
        'Nepal': (28.3949, 84.1240), 'Sri Lanka': (7.8731, 80.7718),
        'Kenya': (-0.0236, 37.9062), 'Uganda': (1.3733, 32.2903),
        'Ethiopia': (9.1450, 40.4897), 'Nigeria': (9.0820, 8.6753),
        'Ghana': (7.9465, -1.0232), 'Madagascar': (-18.7669, 46.8691),
    }

    # Разделяем данные Xeno-Canto и BirdCLEF
    xeno_df = df[df['source_dataset'] == 'Xeno-Canto'].copy()
    clef_df = df[df['source_dataset'].str.startswith('BirdCLEF', na=False)].copy()

    # Статистика по странам для обоих источников
    xeno_country_stats = xeno_df['country'].value_counts().to_dict()
    clef_country_stats = clef_df['country'].value_counts().to_dict()
    all_country_stats = df['country'].value_counts().to_dict()

    # Координаты для карты (где есть lat/lon) - BirdCLEF GPS точки
    coords_df = clef_df[clef_df['latitude'].notna() & clef_df['longitude'].notna()].copy()

    # Подготавливаем точки для карты
    map_points = []

    # 1. Добавляем GPS точки BirdCLEF (точные координаты)
    import numpy as np
    for _, row in coords_df.iterrows():
        # Пропускаем точки с некорректными координатами
        lat = row['latitude']
        lon = row['longitude']
        snr = row.get('snr_db', 0)

        if pd.isna(lat) or pd.isna(lon) or np.isinf(lat) or np.isinf(lon):
            continue

        # Заменяем NaN в snr на 0
        if pd.isna(snr) or np.isinf(snr):
            snr = 0

        point = {
            'lat': float(lat),
            'lon': float(lon),
            'category': row.get('category', 'Unknown'),
            'filename': row.get('filename', 'Unknown'),
            'country': row.get('country', 'GPS точка'),
            'snr_db': float(snr),
            'has_gps': True,
            'source': 'BirdCLEF'
        }
        map_points.append(point)

    # 2. Добавляем точки Xeno-Canto (центры стран)
    for country, count in xeno_country_stats.items():
        if country in country_coords:
            sample = xeno_df[xeno_df['country'] == country].iloc[0]
            lat, lon = country_coords[country]
            snr = sample.get('snr_db', 0)

            # Заменяем NaN в snr на 0
            if pd.isna(snr) or np.isinf(snr):
                snr = 0

            point = {
                'lat': float(lat),
                'lon': float(lon),
                'category': sample.get('category', 'Unknown'),
                'filename': f'{country} ({count} записей)',
                'country': country,
                'snr_db': float(snr),
                'has_gps': False,
                'count': int(count),
                'source': 'Xeno-Canto'
            }
            map_points.append(point)

    gps_count = len(coords_df)
    xeno_count = len(xeno_country_stats)

    return render_template('country_map.html',
                         xeno_country_stats=xeno_country_stats,
                         clef_country_stats=clef_country_stats,
                         all_country_stats=all_country_stats,
                         map_points=map_points,
                         total_xeno_countries=xeno_count,
                         total_clef_countries=len(clef_country_stats),
                         total_points=len(map_points),
                         gps_count=gps_count,
                         xeno_count=xeno_count)


@app.route('/api/country_data')
def api_country_data():
    """API endpoint для данных о странах."""
    df = load_analysis_data()

    if df is None:
        return jsonify({'error': 'Data not found'}), 404

    # Статистика по странам
    country_stats = df['country'].value_counts().to_dict()

    # Координаты
    import numpy as np
    coords_df = df[df['latitude'].notna() & df['longitude'].notna()]
    points_df = coords_df[['latitude', 'longitude', 'country', 'category', 'snr_db']].copy()
    # Заменяем NaN, Inf и -Inf на None для корректной JSON сериализации
    points_df = points_df.replace([np.nan, np.inf, -np.inf], None)
    points = points_df.to_dict(orient='records')

    return jsonify({
        'country_stats': country_stats,
        'coordinates': points,
        'total_countries': len(country_stats),
        'total_coordinates': len(points)
    })


@app.route('/presentation')
def presentation():
    """Страница презентации для показа результатов работы."""
    stats = load_statistics()

    # Получаем список доступных графиков
    plots = []
    if os.path.exists(PLOTS_DIR):
        plots = sorted([f for f in os.listdir(PLOTS_DIR) if f.endswith('.png')])

    return render_template('presentation.html', stats=stats, plots=plots)


if __name__ == '__main__':
    # Проверяем наличие данных
    if not os.path.exists(STATS_DIR):
        print("\n" + "="*70)
        print("ОШИБКА: Директория со статистиками не найдена")
        print("="*70)
        print(f"Ожидается: {STATS_DIR}")
        print("\nЗапустите сначала анализ:")
        print("  cd ~/pipeline/analysis")
        print("  python run_analysis.py")
        print("="*70 + "\n")
        sys.exit(1)

    print("\n" + "="*70)
    print("  ЗАПУСК ВЕБ-СЕРВЕРА ДЛЯ ПРОСМОТРА РЕЗУЛЬТАТОВ АНАЛИЗА")
    print("="*70)
    print("\n  Сервер будет доступен по адресу:")
    print("    http://localhost:5000")
    print("    http://<IP-сервера>:5000  (для удаленного доступа)")
    print("\n  Для остановки нажмите Ctrl+C")
    print("="*70 + "\n")

    # Запускаем сервер
    # host='0.0.0.0' - доступен извне
    # debug=False - для production
    app.run(host='0.0.0.0', port=5000, debug=False)
