import json
import os

import cv2
import matplotlib

matplotlib.use("Agg")  # рисуем в файл, без окна
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# 0. ПАРАМЕТРЫ
# ============================================================
# Пути считаем от папки, где лежит сам скрипт, - так можно запускать из любого места
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LEFT_PATH = os.path.join(BASE_DIR, "PXL_20260829_100136728_RAW-01_MP_COVER.jpg")   # левый кадр
RIGHT_PATH = os.path.join(BASE_DIR, "PXL_20260829_100138173_RAW-01_COVER.jpg")     # правый кадр
OUT_DIR = os.path.join(BASE_DIR, "lab8_results")

SCALE = 0.5          # уменьшаем кадры вдвое (2576x1940 -> 1288x970)
F_PX = 900.0         # фокусное расстояние, px (допущение, EXIF нет)
BASELINE_M = 0.12    # базис, м (из карточки заданий; реальный неизвестен)
MIN_VALID_D = 0.1    # d <= 0.1 считаем невалидным

os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# 1. ЗАГРУЗКА КАДРОВ
# ============================================================
def load_image(path):
    """Читает изображение и уменьшает его в SCALE раз."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)


# ============================================================
# 2. СОВПАДЕНИЯ И ФУНДАМЕНТАЛЬНАЯ МАТРИЦА
# ============================================================
def find_matches_and_F(img_l, img_r):
    """
    SIFT-совпадения + RANSAC.
    Возвращает F и координаты совпавших точек-инлайеров (Nx2) в левом и правом кадрах.
    """
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(6000)
    kp_l, des_l = sift.detectAndCompute(gray_l, None)
    kp_r, des_r = sift.detectAndCompute(gray_r, None)

    # Тест отношения расстояний Лоу: оставляем только уверенные совпадения
    knn = cv2.BFMatcher().knnMatch(des_l, des_r, k=2)
    good = [m for m, n in knn if m.distance < 0.7 * n.distance]

    pts_l = np.float32([kp_l[m.queryIdx].pt for m in good])
    pts_r = np.float32([kp_r[m.trainIdx].pt for m in good])

    F, mask = cv2.findFundamentalMat(pts_l, pts_r, cv2.FM_RANSAC, 1.0, 0.999)
    inl = mask.ravel().astype(bool)

    print(f"SIFT-совпадений: {len(good)}, инлайеров RANSAC: {inl.sum()}")
    return F, pts_l[inl], pts_r[inl]


# ============================================================
# 3. ВЫРАВНИВАНИЕ (RECTIFICATION)
# ============================================================
def rectify_right(img_r, pts_l, pts_r):
    """
    Выравнивает правый кадр так, чтобы соответствующие точки лежали на одной
    строке (эпиполярные линии горизонтальны).

    cv2.stereoRectifyUncalibrated на этой паре даёт вырожденные гомографии,
    поэтому используем простую модель: поворот кадра (roll) + вертикальный сдвиг.
        dy = y_l - y_r = a*x + b*y + c,   a ~ угол поворота (рад)
    Коэффициенты находим МНК с отбрасыванием выбросов (движущиеся люди и т.п.).
    """
    h, w = img_r.shape[:2]
    dy = pts_l[:, 1] - pts_r[:, 1]
    A = np.c_[pts_r[:, 0], pts_r[:, 1], np.ones(len(pts_r))]

    keep = np.ones(len(dy), dtype=bool)
    for _ in range(6):                                   # итеративное отбрасывание выбросов
        coef = np.linalg.lstsq(A[keep], dy[keep], rcond=None)[0]
        resid = dy - A @ coef
        keep = np.abs(resid) < max(0.8, 2 * np.std(resid[keep]))

    a, b, c = coef
    # Аффинное преобразование правого кадра: убираем поворот и вертикальную невязку
    M = np.array([[1.0, -a, 0.0],
                  [a, 1.0 + b, c]], dtype=np.float32)
    img_r_rect = cv2.warpAffine(img_r, M, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)

    pts_r_rect = (M[:, :2] @ pts_r.T).T + M[:, 2]
    print(f"Угол поворота: {np.degrees(a):.2f} град")
    print(f"Вертикальная невязка совпадений: {np.abs(dy).mean():.2f} px -> "
          f"{np.abs(pts_l[:, 1] - pts_r_rect[:, 1])[keep].mean():.2f} px")
    return img_r_rect, pts_r_rect


# ============================================================
# 4. ЭПИПОЛЯРНАЯ ПРОВЕРКА x'^T F x
# ============================================================
def sampson_distance(F, pts_l, pts_r):
    """
    Возвращает (x'^T F x, расстояние Сэмпсона в px) для каждой пары точек.
    Малое значение -> точка правого кадра лежит на эпиполярной линии.
    """
    xl = np.c_[pts_l, np.ones(len(pts_l))]
    xr = np.c_[pts_r, np.ones(len(pts_r))]
    Fx = xl @ F.T          # эпиполярные линии в правом кадре
    Ftx = xr @ F           # эпиполярные линии в левом кадре
    resid = np.einsum("ij,ij->i", xr, Fx)
    denom = Fx[:, 0] ** 2 + Fx[:, 1] ** 2 + Ftx[:, 0] ** 2 + Ftx[:, 1] ** 2
    return resid, np.sqrt(resid ** 2 / denom)


# ============================================================
# 5. КАРТЫ DISPARITY
# ============================================================
def make_bm(gray_l, gray_r, num_disp, block):
    """StereoBM (блочное сопоставление)."""
    bm = cv2.StereoBM_create(numDisparities=num_disp, blockSize=block)
    bm.setUniquenessRatio(10)
    bm.setTextureThreshold(10)
    bm.setSpeckleWindowSize(100)
    bm.setSpeckleRange(2)
    # OpenCV отдаёт disparity в формате fixed-point (x16) -> делим на 16
    return bm.compute(gray_l, gray_r).astype(np.float32) / 16.0


def make_sgbm(gray_l, gray_r, num_disp, block):
    """StereoSGBM (полуглобальное сопоставление, сглаженное)."""
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=block,
        P1=8 * block * block,       # штраф за изменение disparity на 1
        P2=32 * block * block,      # штраф за большой скачок disparity
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    return sgbm.compute(gray_l, gray_r).astype(np.float32) / 16.0


def disparity_to_depth(disp):
    """
    Z = f*B/d. Пиксели с d <= MIN_VALID_D невалидны (нет совпадения или d~0,
    что даёт бесконечную глубину), поэтому для них оставляем NaN.
    """
    valid = disp > MIN_VALID_D
    depth = np.full_like(disp, np.nan, dtype=np.float32)
    depth[valid] = F_PX * BASELINE_M / disp[valid]
    return depth


def roughness(disp):
    """Оценка шума: среднее отклонение disparity от своей медианы 5x5."""
    valid = disp > MIN_VALID_D
    smooth = cv2.medianBlur(np.where(valid, disp, 0).astype(np.float32), 5)
    return float(np.abs(disp - smooth)[valid & (smooth > 0)].mean())


# ============================================================
# 6. ВЫБОР 10 ТОЧЕК И ТАБЛИЦА Z(d-1), Z(d), Z(d+1)
# ============================================================
def window_median(disp, x, y, r=7):
    """Медиана валидной disparity в окне (2r+1)x(2r+1) вокруг (x, y)."""
    win = disp[y - r:y + r + 1, x - r:x + r + 1]
    win = win[win > MIN_VALID_D]
    return float(np.median(win)) if len(win) else None


def pick_points(disp, disp_wide, n_total=10):
    """
    Выбирает точки с гладкой disparity равномерно по диапазону d
    (от дальних к ближним). Последняя точка - ближний объект (перила),
    её disparity берём из карты с numDisparities=96, т.к. она больше 64.
    """
    h, w = disp.shape
    cands = []
    for y in range(20, h - 20, 25):
        for x in range(100, w - 20, 25):
            win = disp[y - 7:y + 8, x - 7:x + 8]
            ok = win > MIN_VALID_D
            if ok.mean() > 0.9 and win[ok].std() < 0.6 and 20 < np.median(win[ok]) < 45:
                cands.append((x, y, float(np.median(win[ok]))))
    cands = np.array(cands)
    order = np.argsort(cands[:, 2])

    points = []
    for q in np.linspace(0, 1, n_total - 1):
        x, y, d = cands[order[int(q * (len(order) - 1))]]
        points.append((int(x), int(y), d))

    rail_x, rail_y = 1240, 890                           # перила в правом нижнем углу
    points.append((rail_x, rail_y, window_median(disp_wide, rail_x, rail_y)))
    return points


def sensitivity_table(points):
    """Для каждой точки считает Z при d-1, d, d+1 и |dZ| на 1 px."""
    rows = []
    for i, (x, y, d) in enumerate(points, 1):
        z = lambda dd: F_PX * BASELINE_M / dd
        rows.append({
            "n": i, "x": x, "y": y, "d": round(d, 2),
            "Z_minus": round(z(d - 1), 2),
            "Z": round(z(d), 2),
            "Z_plus": round(z(d + 1), 2),
            "dZ_per_px": round(abs(z(d - 1) - z(d + 1)) / 2, 3),
        })
    return rows


# ============================================================
# 7. ГРАФИКИ
# ============================================================
def plot_sensitivity(rows, path):
    """|dZ| против disparity (с теоретической кривой fB/d^2) и против глубины."""
    d_axis = np.linspace(15, 75, 200)
    d_pts = [r["d"] for r in rows]
    z_pts = [r["Z"] for r in rows]
    dz_pts = [r["dZ_per_px"] for r in rows]

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(d_axis, F_PX * BASELINE_M / d_axis ** 2, label="теория fB/d²")
    ax[0].scatter(d_pts, dz_pts, c="r", label="10 точек (±1 px)")
    ax[0].set_xlabel("disparity d, px")
    ax[0].set_ylabel("|ΔZ| на 1 px, м")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ax[1].scatter(z_pts, dz_pts, c="r")
    ax[1].set_xlabel("глубина Z, м")
    ax[1].set_ylabel("|ΔZ| на 1 px, м")
    ax[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close(fig)


def plot_overview(img_l, img_r, disp_bm, disp_sgbm, depth, rows, valid_bm, valid_sgbm, path):
    """Сводная картинка: кадры, обе disparity-карты и depth map."""
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    axs = axs.ravel()

    axs[0].imshow(cv2.cvtColor(img_l, cv2.COLOR_BGR2RGB))
    axs[0].set_title("Левый кадр (с номерами 10 точек)")
    for r in rows:
        axs[0].plot(r["x"], r["y"], "yo", ms=5)
        axs[0].text(r["x"] + 8, r["y"], str(r["n"]), color="yellow", fontsize=10, weight="bold")

    axs[1].imshow(cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB))
    axs[1].set_title("Правый кадр после выравнивания")
    for a in (axs[0], axs[1]):                           # горизонтальные линии для проверки
        for yy in (200, 500, 800):
            a.axhline(yy, color="c", lw=0.6)

    axs[2].imshow(np.where(disp_bm > MIN_VALID_D, disp_bm, np.nan), cmap="turbo", vmin=15, vmax=45)
    axs[2].set_title(f"StereoBM disparity (валидно {valid_bm:.1f}%)")

    axs[3].imshow(np.where(disp_sgbm > MIN_VALID_D, disp_sgbm, np.nan), cmap="turbo", vmin=15, vmax=45)
    axs[3].set_title(f"StereoSGBM disparity (валидно {valid_sgbm:.1f}%)")

    m = axs[4].imshow(depth, cmap="turbo_r", vmin=2, vmax=8)
    axs[4].set_title("Depth map, м (SGBM)")
    plt.colorbar(m, ax=axs[4], fraction=0.04)

    for a in axs:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=90)
    plt.close(fig)


# ============================================================
# 8. ГЛАВНАЯ ПРОГРАММА
# ============================================================
def main():
    # --- 1. загрузка ---
    img_l = load_image(LEFT_PATH)
    img_r = load_image(RIGHT_PATH)

    # --- 2. F и совпадения ---
    F, pts_l, pts_r = find_matches_and_F(img_l, img_r)

    # --- 3. выравнивание правого кадра ---
    img_r_rect, pts_r_rect = rectify_right(img_r, pts_l, pts_r)
    cv2.imwrite(os.path.join(OUT_DIR, "left.png"), img_l)
    cv2.imwrite(os.path.join(OUT_DIR, "right_rectified.png"), img_r_rect)

    # --- 4. эпиполярный остаток ---
    resid, samp = sampson_distance(F, pts_l, pts_r)
    print(f"\nИнлайеры: средний |x'Fx| = {np.abs(resid).mean():.3f}, "
          f"Сэмпсон = {samp.mean():.2f} px")
    # Для сравнения портим 200 соответствий (сдвиг на 25 px по вертикали)
    bad_resid, bad_samp = sampson_distance(F, pts_l[:200], pts_r[:200] + np.array([0, 25.0]))
    print(f"Испорченные соответствия: средний |x'Fx| = {np.abs(bad_resid).mean():.2f}, "
          f"Сэмпсон = {bad_samp.mean():.1f} px")

    # --- 5. disparity: BM и SGBM с разными параметрами ---
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img_r_rect, cv2.COLOR_BGR2GRAY)
    h, w = gray_l.shape

    configs = {
        "BM   nd=64 bs=15": make_bm(gray_l, gray_r, 64, 15),
        "BM   nd=64 bs=21": make_bm(gray_l, gray_r, 64, 21),
        "BM   nd=96 bs=15": make_bm(gray_l, gray_r, 96, 15),
        "SGBM nd=64 bs=5": make_sgbm(gray_l, gray_r, 64, 5),
        "SGBM nd=64 bs=9": make_sgbm(gray_l, gray_r, 64, 9),
        "SGBM nd=96 bs=9": make_sgbm(gray_l, gray_r, 96, 9),
    }

    print("\nСравнение методов (левую полосу 100 px не учитываем - там нет совпадений):")
    print(f"{'метод':<18}{'валидно, %':>12}{'шум, px':>10}")
    valid_pct = {}
    for name, disp in configs.items():
        valid_pct[name] = 100.0 * (disp[:, 100:] > MIN_VALID_D).mean()
        print(f"{name:<18}{valid_pct[name]:>12.1f}{roughness(disp):>10.3f}")

    disp_bm = configs["BM   nd=64 bs=15"]
    disp_sgbm = configs["SGBM nd=64 bs=9"]
    disp_wide = configs["SGBM nd=96 bs=9"]

    # --- 6. глубина ---
    depth = disparity_to_depth(disp_sgbm)

    # Проверка SGBM по разреженным SIFT-совпадениям
    d_sift = pts_l[:, 0] - pts_r_rect[:, 0]
    xi = np.clip(np.round(pts_l[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(pts_l[:, 1]).astype(int), 0, h - 1)
    d_map = disp_sgbm[yi, xi]
    ok = d_map > MIN_VALID_D
    diff = np.abs(d_map[ok] - d_sift[ok])
    print(f"\nSGBM vs SIFT: медиана расхождения {np.median(diff):.2f} px, "
          f"доля точек с ошибкой < 1.5 px: {(diff < 1.5).mean() * 100:.0f}%")

    # --- 7. 10 точек и таблица ---
    rows = sensitivity_table(pick_points(disp_sgbm, disp_wide))
    print(f"\nf = {F_PX:.0f} px, B = {BASELINE_M} m")
    print(f"{'№':>2} {'(x, y)':>12} {'d':>7} {'Z(d-1)':>8} {'Z(d)':>7} {'Z(d+1)':>8} {'|dZ|':>7}")
    for r in rows:
        print(f"{r['n']:>2} {str((r['x'], r['y'])):>12} {r['d']:>7.2f} {r['Z_minus']:>8.2f} "
              f"{r['Z']:>7.2f} {r['Z_plus']:>8.2f} {r['dZ_per_px']:>7.3f}")

    with open(os.path.join(OUT_DIR, "table.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)

    # --- 8. графики ---
    plot_sensitivity(rows, os.path.join(OUT_DIR, "sensitivity.png"))
    plot_overview(img_l, img_r_rect, disp_bm, disp_sgbm, depth, rows,
                  valid_pct["BM   nd=64 bs=15"], valid_pct["SGBM nd=64 bs=9"],
                  os.path.join(OUT_DIR, "overview.png"))
    print(f"\nГотово. Результаты в папке: {OUT_DIR}/")


if __name__ == "__main__":
    main()