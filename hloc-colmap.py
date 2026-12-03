from google.colab import drive
drive.mount('/content/drive')

!apt install nvtop

!rm -rf /content/hloc
!git clone --recursive https://github.com/cvg/Hierarchical-Localization/ /content/hloc
!pip install -q pycolmap pyproj pillow numpy scipy matplotlib opencv-python-headless
!pip install -q /content/hloc

import os
import sys
import time
import re
import shutil
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

if "hloc" in sys.modules:
    del sys.modules["hloc"]
sys.path.insert(0, "/content/hloc")

import cv2
import h5py
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ExifTags
from pyproj import Transformer
from scipy.spatial import cKDTree
from tqdm.auto import tqdm
import pycolmap

from hloc import extract_features, match_features, reconstruction, visualization, pairs_from_exhaustive
from hloc.visualization import plot_images, read_image
from hloc.utils import viz_3d


# ==========================================
# НАЛАШТУВАННЯ ШЛЯХІВ ТА ПАРАМЕТРІВ
# ==========================================
GDRIVE_PHOTOS_DIR = Path("/content/drive/MyDrive/0. PVWISE Projects/test/images")
GDRIVE_EXPORT_DIR = Path("/content/drive/MyDrive/0. PVWISE Projects/test/metashape_import")
LOCAL_WORK_DIR = Path("/content/work_rtk")

RECURSIVE_SEARCH = True      # True — рекурсивний пошук у всіх підпапках; False — лише в корені
MAX_PAIR_DIST_M = 50.0      # Для похилої зйомки (oblique) краще брати 150-180 м
RTK_ACCURACY_M = 0.03        # Точність RTK (3 см для DJI P1 RTK)
IS_THERMAL_OR_16BIT = False  # True для 16-бітних термальних/мультиспектральних TIFF
CAMERA_MODE = pycolmap.CameraMode.SINGLE  # Для DJI P1 (одна камера) — SINGLE

IO_WORKERS = 16
CPU_WORKERS = os.cpu_count() or 4


def log_stage(step_num: int, total_steps: int, title: str):
    print(f"\n{'='*60}")
    print(f"[{step_num}/{total_steps}] {title}")
    print(f"{'='*60}")


# ==========================================
# 1. ШВИДКИЙ РЕКУРСИВНИЙ ПОШУК ТА БАГАТОПОТОКОВЕ КОПІЮВАННЯ
# ==========================================
def _scan_dir(directory: Path, valid_ext: set):
    found, subdirs = [], []
    with os.scandir(directory) as it:
        for entry in it:
            if entry.is_file() and Path(entry.name).suffix.lower() in valid_ext:
                found.append(Path(entry.path))
            elif entry.is_dir():
                subdirs.append(Path(entry.path))
    return found, subdirs


def fast_rglob_images(root_dir: Path, valid_ext: set, recursive: bool = True, workers: int = 16):
    all_files = []
    dirs_to_scan = [root_dir]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        while dirs_to_scan:
            results = list(ex.map(lambda d: _scan_dir(d, valid_ext), dirs_to_scan))
            dirs_to_scan = []
            for files, subdirs in results:
                all_files.extend(files)
                if recursive:
                    dirs_to_scan.extend(subdirs)
    return sorted(all_files)


def _process_single_image(args):
    src_path, dst_path, normalize_16bit = args
    if normalize_16bit and src_path.suffix.lower() in {".tif", ".tiff"}:
        img = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
        if img is not None and img.dtype == np.uint16:
            p2, p98 = np.percentile(img, (2, 98))
            img_norm = np.clip((img - p2) / (p98 - p2 + 1e-6) * 255.0, 0, 255).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            cv2.imwrite(str(dst_path), clahe.apply(img_norm))
            return dst_path
    shutil.copy2(src_path, dst_path)
    return dst_path


def prepare_images_for_nn(src_dir: Path, dst_dir: Path, normalize_16bit: bool = False, recursive: bool = True):
    dst_dir.mkdir(parents=True, exist_ok=True)
    valid_ext = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}

    files = fast_rglob_images(src_dir, valid_ext, recursive=recursive, workers=IO_WORKERS)
    if not files:
        raise FileNotFoundError(f"У папці {src_dir} не знайдено зображень!")

    # Формуємо унікальні імена файлів на випадок однакових назв у різних підпапках
    tasks = []
    used_names = set()
    for p in files:
        rel_parts = p.relative_to(src_dir).parts
        target_name = "_".join(rel_parts) if len(rel_parts) > 1 else p.name
        if target_name in used_names:
            target_name = f"{len(used_names)}_{target_name}"
        used_names.add(target_name)
        tasks.append((p, dst_dir / target_name, normalize_16bit))

    Executor = ProcessPoolExecutor if normalize_16bit else ThreadPoolExecutor
    workers = CPU_WORKERS if normalize_16bit else IO_WORKERS

    with Executor(max_workers=workers) as ex:
        copied_files = list(
            tqdm(
                ex.map(_process_single_image, tasks),
                total=len(tasks),
                desc=f"Копіювання ({workers} потоків, recursive={recursive})",
                unit="фото",
            )
        )

    return sorted(copied_files)


# ==========================================
# 2. БАГАТОПОТОКОВЕ ЗЧИТУВАННЯ RTK / GPS
# ==========================================
def _read_single_rtk(image_path: Path):
    with open(image_path, "rb") as f:
        header_bytes = f.read(131072)

    xmp_match = re.search(rb"<x:xmpmeta.*?</x:xmpmeta>", header_bytes, re.DOTALL)
    if xmp_match:
        xmp_str = xmp_match.group(0).decode("utf-8", errors="ignore")
        lat_m = re.search(r'drone-dji:GpsLatitude="([+-]?\d+\.\d+)"', xmp_str)
        lon_m = re.search(r'drone-dji:GpsLongitude="([+-]?\d+\.\d+)"', xmp_str)
        alt_m = re.search(r'drone-dji:AbsoluteAltitude="([+-]?\d+\.\d+)"', xmp_str)
        if lat_m and lon_m and alt_m:
            return image_path.name, float(lat_m.group(1)), float(lon_m.group(1)), float(alt_m.group(1)), "XMP-RTK"

    with Image.open(image_path) as img:
        exif_data = img._getexif()
    if not exif_data:
        return None

    gps_info = {}
    for tag_id, value in exif_data.items():
        tag = ExifTags.TAGS.get(tag_id, tag_id)
        if tag == "GPSInfo":
            for t in value:
                gps_info[ExifTags.GPSTAGS.get(t, t)] = value[t]

    if not gps_info or "GPSLatitude" not in gps_info:
        return None

    def to_deg(val):
        d, m, s = [float(x) for x in val]
        return d + m / 60.0 + s / 3600.0

    lat = to_deg(gps_info["GPSLatitude"])
    if gps_info.get("GPSLatitudeRef") == "S":
        lat = -lat
    lon = to_deg(gps_info["GPSLongitude"])
    if gps_info.get("GPSLongitudeRef") == "W":
        lon = -lon
    alt = float(gps_info.get("GPSAltitude", 0.0))
    if gps_info.get("GPSAltitudeRef") == 1:
        alt = -alt

    return image_path.name, lat, lon, alt, "EXIF-GPS"


def build_local_coords(local_files: list):
    valid_names, wgs_coords, sources = [], [], []

    with ThreadPoolExecutor(max_workers=IO_WORKERS) as ex:
        results = list(tqdm(ex.map(_read_single_rtk, local_files), total=len(local_files), desc="Читання RTK/GPS", unit="фото"))

    for res in results:
        if res is not None:
            valid_names.append(res[0])
            wgs_coords.append(res[1:4])
            sources.append(res[4])

    if len(valid_names) < 3:
        raise ValueError(f"Знайдено лише {len(valid_names)} фото з координатами (потрібно мінімум 3).")

    wgs_coords = np.array(wgs_coords)
    lat0, lon0, _ = wgs_coords[0]
    aeqd_proj = f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs"
    transformer = Transformer.from_crs("EPSG:4979", aeqd_proj, always_xy=True)
    xs, ys, zs = transformer.transform(wgs_coords[:, 1], wgs_coords[:, 0], wgs_coords[:, 2])

    print(f"✔ Координати зчитано: {len(valid_names)} кадрів (XMP-RTK: {sources.count('XMP-RTK')}, EXIF-GPS: {sources.count('EXIF-GPS')})")
    return valid_names, wgs_coords, np.column_stack([xs, ys, zs])


# ==========================================
# 3. ВІЗУАЛІЗАЦІЯ МАТЧІНГУ У COLAB
# ==========================================
def visualize_matches(images_dir: Path, pairs_path: Path, features_path: Path, matches_path: Path, num_pairs: int = 3):
    with open(pairs_path) as f:
        pairs = [line.strip().split() for line in f if line.strip()]

    sample_pairs = random.sample(pairs, min(num_pairs, len(pairs)))

    with h5py.File(features_path, "r") as f_feats, h5py.File(matches_path, "r") as f_matches:
        for name0, name1 in sample_pairs:
            pair_key = f"{name0.replace('/', '-')}_{name1.replace('/', '-')}"
            if pair_key not in f_matches:
                continue

            kpts0 = f_feats[name0]["keypoints"][:]
            kpts1 = f_feats[name1]["keypoints"][:]
            matches0 = f_matches[pair_key]["matches0"][:]
            scores = f_matches[pair_key]["matching_scores0"][:]

            valid = matches0 > -1
            mkpts0 = kpts0[valid]
            mkpts1 = kpts1[matches0[valid]]
            mscores = scores[valid]

            img0 = cv2.cvtColor(cv2.imread(str(images_dir / name0)), cv2.COLOR_BGR2RGB)
            img1 = cv2.cvtColor(cv2.imread(str(images_dir / name1)), cv2.COLOR_BGR2RGB)

            h0, w0 = img0.shape[:2]
            h1, w1 = img1.shape[:2]
            canvas = np.zeros((max(h0, h1), w0 + w1, 3), dtype=np.uint8)
            canvas[:h0, :w0] = img0
            canvas[:h1, w0:w0 + w1] = img1

            fig, ax = plt.subplots(figsize=(16, 7))
            ax.imshow(canvas)
            ax.set_title(f"{name0}  <--->  {name1}  |  Збігів: {len(mkpts0)}", fontsize=12)
            ax.axis("off")

            step = max(1, len(mkpts0) // 250)
            cmap = plt.cm.RdYlGn
            for (x0, y0), (x1, y1), sc in zip(mkpts0[::step], mkpts1[::step], mscores[::step]):
                color = cmap(float(sc))
                ax.plot([x0, x1 + w0], [y0, y1], color=color, linewidth=0.8, alpha=0.85)
                ax.scatter([x0, x1 + w0], [y0, y1], color=color, s=6)

            plt.tight_layout()
            plt.show()


# ==========================================
# 4. БАГАТОПОТОКОВИЙ ЕКСПОРТ ДЛЯ METASHAPE
# ==========================================
def _format_bundler_point(pt_data):
    xyz, rgb, views = pt_data
    view_str = " ".join(f"{cam_idx} {kp_idx} {bx:.3f} {by:.3f}" for cam_idx, kp_idx, bx, by in views)
    return (
        f"{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}\n"
        f"{int(rgb[0])} {int(rgb[1])} {int(rgb[2])}\n"
        f"{len(views)} {view_str}\n"
    )


def export_for_metashape(model: pycolmap.Reconstruction, export_dir: Path, names: list, wgs_coords: np.ndarray):
    temp_export = LOCAL_WORK_DIR / "export_tmp"
    temp_export.mkdir(parents=True, exist_ok=True)

    bundler_out = temp_export / "bundle.out"
    image_list_txt = temp_export / "image_list.txt"
    rtk_csv = temp_export / "rtk_reference.csv"

    images = sorted(model.images.values(), key=lambda im: im.name)
    image_id_to_idx = {im.image_id: idx for idx, im in enumerate(images)}

    with open(image_list_txt, "w") as f:
        f.writelines(f"{im.name}\n" for im in images)

    valid_points = [pt for pt in model.points3D.values() if len(pt.track.elements) >= 2]

    point_tasks = []
    for pt in valid_points:
        views = []
        for el in pt.track.elements:
            cam_idx = image_id_to_idx.get(el.image_id)
            if cam_idx is not None:
                im = model.images[el.image_id]
                cam = model.cameras[im.camera_id]
                kp = im.points2D[el.point2D_idx].xy
                bx = kp[0] - (cam.width / 2.0)
                by = (cam.height / 2.0) - kp[1]
                views.append((cam_idx, el.point2D_idx, bx, by))
        point_tasks.append((pt.xyz, pt.color, views))

    with ProcessPoolExecutor(max_workers=CPU_WORKERS) as ex:
        formatted_points = list(
            tqdm(ex.map(_format_bundler_point, point_tasks, chunksize=500), total=len(point_tasks), desc="Форматування 3D треків", unit="точка")
        )

    with open(bundler_out, "w") as f:
        f.write("# Bundle file v0.3\n")
        f.write(f"{len(images)} {len(valid_points)}\n")

        flip = np.diag([1.0, -1.0, -1.0])
        for im in images:
            cam = model.cameras[im.camera_id]
            focal = cam.focal_length
            k1 = cam.params[4] if len(cam.params) > 4 else 0.0
            k2 = cam.params[5] if len(cam.params) > 5 else 0.0
            f.write(f"{focal:.6f} {k1:.6f} {k2:.6f}\n")

            pose = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
            R_b = flip @ pose.rotation.matrix()
            t_b = flip @ pose.translation
            for row in R_b:
                f.write(f"{row[0]:.8f} {row[1]:.8f} {row[2]:.8f}\n")
            f.write(f"{t_b[0]:.8f} {t_b[1]:.8f} {t_b[2]:.8f}\n")

        f.writelines(formatted_points)

    with open(rtk_csv, "w") as f:
        f.write("Label,Longitude,Latitude,Altitude,Accuracy_m\n")
        f.writelines(
            f"{name},{lon:.9f},{lat:.9f},{alt:.4f},{RTK_ACCURACY_M}\n"
            for name, (lat, lon, alt) in zip(names, wgs_coords)
        )

    export_dir.mkdir(parents=True, exist_ok=True)
    for file_path in [bundler_out, image_list_txt, rtk_csv]:
        shutil.copy2(file_path, export_dir / file_path.name)


# ==========================================
# ЗАПУСК ПАЙПЛАЙНУ
# ==========================================
t_start = time.time()
TOTAL_STEPS = 6

# Етап 1: Багатопотоковий рекурсивний пошук і копіювання з Google Диску
log_stage(1, TOTAL_STEPS, "Багатопотокове рекурсивне копіювання зображень із Google Диску")
if LOCAL_WORK_DIR.exists():
    shutil.rmtree(LOCAL_WORK_DIR)
LOCAL_WORK_DIR.mkdir(parents=True)

local_images = LOCAL_WORK_DIR / "images"
local_files = prepare_images_for_nn(
    GDRIVE_PHOTOS_DIR,
    local_images,
    normalize_16bit=IS_THERMAL_OR_16BIT,
    recursive=RECURSIVE_SEARCH,
)

# Етап 2: Багатопотокове читання RTK з локального SSD та пошук пар
log_stage(2, TOTAL_STEPS, "Багатопотокове зчитування RTK-координат та формування пар")
names, wgs_coords, local_xyz = build_local_coords(local_files)

pairs_path = LOCAL_WORK_DIR / "pairs-spatial.txt"
tree = cKDTree(local_xyz[:, :2])
pair_indices = tree.query_pairs(r=MAX_PAIR_DIST_M)
with open(pairs_path, "w") as f:
    f.writelines(f"{names[i]} {names[j]}\n" for i, j in sorted(pair_indices))
print(f"✔ Сформовано {len(pair_indices)} пар у радіусі {MAX_PAIR_DIST_M} м.")

# Етап 3: ALIKED + LightGlue
log_stage(3, TOTAL_STEPS, "Нейромережевий пошук точок (ALIKED) та матчінг (LightGlue)")
t_nn = time.time()

features_path = LOCAL_WORK_DIR / "feats-aliked-n16.h5"
matches_path = LOCAL_WORK_DIR / "matches-aliked-lightglue.h5"

features_path = extract_features.main(
    extract_features.confs["aliked-n16"],
    local_images,
    feature_path=features_path,
)

matches_path = match_features.main(
    match_features.confs["aliked+lightglue"],
    pairs_path,
    features=features_path,
    matches=matches_path,
)
print(f"✔ Матчінг завершено за {time.time() - t_nn:.1f} сек.")

# Етап 4: Візуалізація
log_stage(4, TOTAL_STEPS, "Візуалізація контрольних пар збігів")
visualize_matches(local_images, pairs_path, features_path, matches_path, num_pairs=3)
fig = viz_3d.init_figure()

# Етап 5: Урівнювання у pycolmap та вирівнювання по RTK-центрах
log_stage(5, TOTAL_STEPS, "Урівнювання (Bundle Adjustment) та RTK-прив'язка у pycolmap")
t_sfm = time.time()
sfm_dir = LOCAL_WORK_DIR / "sfm"
model = reconstruction.main(
    sfm_dir=sfm_dir,
    image_dir=local_images,
    pairs=pairs_path,
    features=features_path,
    matches=matches_path,
    camera_mode=CAMERA_MODE,
    mapper_options={
        "num_threads": CPU_WORKERS,
        "ba_refine_focal_length": True,
        "ba_refine_principal_point": False,
        "ba_refine_extra_params": True,
    },
)

# Прив'язка моделі до RTK-координат (3D Similarity / RANSAC)
name_to_xyz = {name: xyz for name, xyz in zip(names, local_xyz)}
reg_names = [im.name for im in model.images.values() if im.name in name_to_xyz]
reg_locs = [name_to_xyz[n] for n in reg_names]

ransac_opts = pycolmap.RANSACOptions(max_error=RTK_ACCURACY_M * 3.0)
if hasattr(model, "align_robust"):
    model.align_robust(reg_names, reg_locs, ransac_opts)
else:
    src_centers = np.array([model.find_image_with_name(n).projection_center() for n in reg_names])
    res = pycolmap.estimate_sim3d_robust(src_centers, np.array(reg_locs), ransac_opts)
    if res is not None:
        model.transform(res["tgt_from_src"])

print(f"✔ Урівнювання та RTK-вирівнювання завершено за {time.time() - t_sfm:.1f} сек.")
print(f"  • Зареєстровано камер: {model.num_reg_images()} із {len(names)}")
print(f"  • Побудовано 3D точок: {model.num_points3D()}")
print(f"  • Середня похибка репроєкції: {model.compute_mean_reprojection_error():.3f} px")

viz_3d.plot_reconstruction(fig, model, color='rgba(255,0,0,0.5)', name="mapping", points_rgb=True)
fig.show()

# Етап 6: Експорт на Google Диск
log_stage(6, TOTAL_STEPS, "Паралельний експорт файлів для Metashape на Google Диск")
export_for_metashape(model, GDRIVE_EXPORT_DIR, names, wgs_coords)

print(f"\n🎉 Весь пайплайн виконано за {(time.time() - t_start) / 60:.1f} хв!")
print(f"📁 Результати збережено у: {GDRIVE_EXPORT_DIR}")