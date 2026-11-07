"""Лабораторная работа №7 — калибровка камеры по шахматной доске.
Скрипт и папка photos/ с кадрами (jpg/jpeg/png) должны лежать в одной директории."""
import os
import glob
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.path.join(BASE, "photos")
PATTERN = (7, 7)        # внутренние углы (столбцы, строки)
SQUARE_MM = 25.0        


# ---------- Вопросы 1 и 2 ----------
def theory_check():
    K = np.array([[800, 0, 320], [0, 820, 240], [0, 0, 1]], float)
    P = np.array([0.5, -0.2, 2])
    u, v, w = K @ P
    print(f"Q1: (u, v) = ({u / w:.0f}, {v / w:.0f})")
    x, y, k1, k2 = 0.4, 0.3, -0.2, 0.05
    r2 = x * x + y * y
    f = 1 + k1 * r2 + k2 * r2 ** 2
    print(f"Q2: factor={f:.6f}, (x_d, y_d)=({x * f:.4f}, {y * f:.4f})")
    a = np.array([.1, .2, .3]); b = np.array([400, 482, 558]) - 320
    print(f"Q2: fx = {a @ b / (a @ a):.2f} px")


# ---------- Загрузка и поиск углов ----------
def load_images():
    files = sorted(glob.glob(os.path.join(PHOTOS, "*.jp*g")) + glob.glob(os.path.join(PHOTOS, "*.png")))
    if not files:
        raise FileNotFoundError(f"Нет изображений в {PHOTOS}")
    imgs = [cv2.imread(f) for f in files]
    ref = imgs[0].shape[:2]
    for i, im in enumerate(imgs):                       # приводим к одной ориентации
        if im.shape[:2] != ref and im.shape[:2] == ref[::-1]:
            imgs[i] = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
    return [os.path.basename(f) for f in files], imgs


def find_corners(imgs):
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE_MM   # Z = 0
    ids, obj, img_pts = [], [], []
    for i, im in enumerate(imgs):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        ok, c = cv2.findChessboardCorners(g, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit)
            ids.append(i); obj.append(objp); img_pts.append(c)
    return ids, obj, img_pts


# ---------- Калибровка и собственный расчёт RMSE ----------
def calibrate(obj, img_pts, size):
    # модель дисторсии k1, k2 (как в теории): k3 и тангенциальные коэффициенты зафиксированы,
    # иначе при 10 кадрах k3 «переобучается»
    flags = cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    rms, K, dist, rv, tv = cv2.calibrateCamera(obj, img_pts, size, None, None, flags=flags)
    return rms, K, dist, rv, tv


def frame_rmse(obj, img_pts, rv, tv, K, dist):
    errs = []
    for o, ip, r, t in zip(obj, img_pts, rv, tv):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        e = ip.reshape(-1, 2) - proj.reshape(-1, 2)
        errs.append(np.sqrt(np.mean(np.sum(e ** 2, axis=1))))
    return np.array(errs)


def summary(name, K, errs, rms):
    print(f"{name}: fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f} "
          f"mean RMSE={errs.mean():.3f} px (cv2 RMS={rms:.3f})")


if __name__ == "__main__":
    theory_check()
    names, imgs = load_images()
    h, w = imgs[0].shape[:2]
    ids, obj, img_pts = find_corners(imgs)
    print(f"\nКадров: {len(imgs)}, углы найдены на {len(ids)}; размер {w}x{h}")

    rms, K, dist, rv, tv = calibrate(obj, img_pts, (w, h))
    errs = frame_rmse(obj, img_pts, rv, tv, K, dist)
    print("\nK =\n", np.round(K, 2), "\ndist =", np.round(dist.ravel(), 4))
    for i, e in zip(ids, errs):
        print(f"  кадр {i + 1:2d} {names[i]:32s} RMSE = {e:.3f} px")
    summary("\nВсе кадры", K, errs, rms)

    # bar chart
    worst = int(np.argmax(errs))
    plt.figure(figsize=(7, 4))
    bars = plt.bar([str(i + 1) for i in ids], errs, color="tab:blue")
    bars[worst].set_color("tab:red")
    plt.axhline(errs.mean(), color="k", ls="--", label=f"среднее {errs.mean():.2f}")
    plt.xlabel("Номер кадра"); plt.ylabel("RMSE, px"); plt.legend(); plt.title("Reprojection RMSE по кадрам")
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "rmse_bar.png"), dpi=130)

    # без худшего кадра
    print(f"\nХудший кадр: {ids[worst] + 1} ({names[ids[worst]]})")
    keep = [j for j in range(len(ids)) if j != worst]
    obj2 = [obj[j] for j in keep]; ip2 = [img_pts[j] for j in keep]
    rms2, K2, dist2, rv2, tv2 = calibrate(obj2, ip2, (w, h))
    errs2 = frame_rmse(obj2, ip2, rv2, tv2, K2, dist2)
    summary("Без худшего", K2, errs2, rms2)
    print("dist (без худшего) =", np.round(dist2.ravel(), 4))

    # undistort (калибровка по всем кадрам)
    im = imgs[ids[worst]]
    newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 0)
    und = cv2.undistort(im, K, dist, None, newK)
    cv2.imwrite(os.path.join(BASE, "undistorted.png"), np.hstack([im, und]))