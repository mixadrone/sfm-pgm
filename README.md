# sfm-pgm (`sfm_bench`)

Тестове середовище для порівняння нейромережевих та класичних матчерів із [`Vincentqyw/image-matching-webui`](https://github.com/Vincentqyw/image-matching-webui) (`imcui`) у повному фотограмметричному SfM-пайплайні `pycolmap` із геодезичною оцінкою точності за RTK-центрами камер та експортом у Agisoft Metashape.

Побудовано на базі еталонного скрипту [`hloc-colmap.py`](hloc-colmap.py) (який збережено без змін). Працює і локально на Windows (NVIDIA GPU + `uv`), і в Google Colab.

## Можливості

- **Спільні вхідні умови для всіх матчерів**: багатопотокове копіювання зображень у локальний SSD-кеш (із опційною 16-біт CLAHE нормалізацією TIFF), зчитування `XMP-RTK` / `EXIF-GPS`, проєкція в локальну метричну СК AEQD та побудова просторових пар через `cKDTree` (`max_pair_dist_m`) виконуються один раз.
- **Чесна оцінка RTK-точності**: фіксовані `10%` кадрів (`control_cam_ratio`, із фіксованим `seed`) виключаються з оцінки `Sim3` вирівнювання і слугують незалежними контрольними камерами (`rtk_check_rmse_xy_m`, `rtk_check_rmse_z_m`, `rtk_check_median_xyz_m`).
- **Вбудовані матчери за замовчуванням**:
  - `aliked+lightglue` *(baseline)*
  - `superpoint+lightglue`
  - `disk+lightglue`
  - `sift+lightglue`
  - `xfeat` *(XFeat + MNN)*
  - `xfeat+lighterglue` *(XFeat + LighterGlue)*
  - `loftr` *(LoFTR outdoor)*
  - `eloftr` *(EfficientLoFTR outdoor)*
  - Будь-яка інша комбінація `<extractor>+<matcher>` або standalone-модель із `imcui.hloc.configs` додається одним рядком у YAML.
- **Відмовостійкість та резюмування**: падіння чи OOM окремого матчера записується як `status=failed` у `metrics.csv`, не зупиняючи інші моделі; повторний запуск пропускає вже пораховані `features.h5`, `matches.h5` та `sfm/` (прапор `--force` перераховує з нуля).
- **Повний набір артефактів** у `results/<run_name>/`:
  - `metrics.csv` та `plots/summary_comparison.png`
  - `<matcher>/matches_png/` — візуалізація збігів на одних і тих самих контрольних парах
  - `<matcher>/sfm/` — бінарна модель COLMAP у RTK-координатах + `camera_rtk_errors.csv`
  - `<matcher>/metashape/` — `bundle.out`, `image_list.txt`, `rtk_reference.csv`
  - `<matcher>/reconstruction_3d.html` — інтерактивна 3D-сцена Plotly

## Локальне встановлення (Windows, Python 3.10 + uv)

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
.\.venv\Scripts\Activate.ps1
```

## Використання

Переглянути доступні матчери:

```powershell
python -m sfm_bench list-matchers
```

Швидкий smoke-тест на 15 фото і двох швидких моделях:

```powershell
python -m sfm_bench run --config configs/local.yaml --max-images 15 -m aliked+lightglue xfeat --run-name smoke_test
```

Повний прогін усіх матчерів за конфігом:

```powershell
python -m sfm_bench run --config configs/local.yaml
```

## Запуск у Google Colab

Відкрий [`notebooks/colab_bench.ipynb`](notebooks/colab_bench.ipynb) у Google Colab (GPU runtime), змонтуй Google Drive і запусти комірки послідовно.
