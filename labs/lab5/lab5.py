"""Лабораторная работа №5 — детектор углов Harris (самостоятельная реализация)."""
import os
import time
import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))     
IMG_PATH = os.path.join(BASE, "PXL_20260926_121133823.jpg") 
OUT = BASE + os.sep                                    
K, WIN, REL_THR, TOL, ANGLE = 0.04, 3, 0.01, 4, 30


# ---------- Вопросы 1 и 2: проверка расчётов ----------
def theory_check():
    M = np.array([[120, 30], [30, 80]], float)
    det, tr = np.linalg.det(M), np.trace(M)
    print(f"Q1: det={det:.0f}, trace={tr:.0f}, R={det - K * tr**2:.0f}")
    M2 = np.array([[5, 2], [2, 2]], float)
    print("Q2: eigenvalues =", np.linalg.eigvalsh(M2)[::-1])
    t = np.deg2rad(30)
    Rm = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    print("Q2: после поворота  =", np.linalg.eigvalsh(Rm @ M2 @ Rm.T)[::-1])


# ---------- Harris «с нуля» ----------
def harris_response(gray, k=K, win=WIN):
    g = gray.astype(np.float32)
    Ix = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)       # 1. производные
    Iy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    Ix2, Iy2, Ixy = Ix * Ix, Iy * Iy, Ix * Iy          # 2. карты Ix², Iy², IxIy
    # 3. локальные суммы в окне -> элементы M для каждого пикселя
    Sxx = cv2.boxFilter(Ix2, -1, (win, win), normalize=False)
    Syy = cv2.boxFilter(Iy2, -1, (win, win), normalize=False)
    Sxy = cv2.boxFilter(Ixy, -1, (win, win), normalize=False)
    det = Sxx * Syy - Sxy * Sxy                        # 4. det(M)
    trace = Sxx + Syy                                  # 5. trace(M)
    return det - k * trace ** 2                        # 6. R


def nms_corners(R, rel_thr=REL_THR, size=5, margin=8):
    """Порог + non-maximum suppression (локальный максимум в окне size×size)."""
    mask = (R > rel_thr * R.max()) & (R == cv2.dilate(R, np.ones((size, size))))
    mask[:margin, :] = mask[-margin:, :] = False
    mask[:, :margin] = mask[:, -margin:] = False
    ys, xs = np.nonzero(mask)
    return np.stack([xs, ys], 1).astype(np.float32)


# ---------- Остальные методы ----------
def cv_harris(gray):
    R = cv2.cornerHarris(np.float32(gray), 3, 3, K)
    return nms_corners(R)


def sift_pts(gray):
    return np.float32([k.pt for k in cv2.SIFT_create().detect(gray, None)])


def orb_pts(gray):
    return np.float32([k.pt for k in cv2.ORB_create(5000).detect(gray, None)])


def timeit(f, img, n=5):
    t = time.perf_counter()
    for _ in range(n):
        pts = f(img)
    return pts, (time.perf_counter() - t) / n * 1000


def repeatability(pts_src, pts_rot, M, shape, tol=TOL):
    """Доля углов исходного снимка, у которых после поворота найден угол в радиусе tol."""
    h, w = shape
    proj = cv2.transform(pts_src.reshape(-1, 1, 2), M).reshape(-1, 2)
    ok = (proj[:, 0] > 8) & (proj[:, 0] < w - 8) & (proj[:, 1] > 8) & (proj[:, 1] < h - 8)
    proj = proj[ok]
    if len(proj) == 0 or len(pts_rot) == 0:
        return 0.0
    d = np.linalg.norm(proj[:, None] - pts_rot[None], axis=2).min(1)
    return float((d <= tol).mean())


def match_with(a, b, tol=2):
    """Доля точек a, совпавших с точками b (в радиусе tol)."""
    d = np.linalg.norm(a[:, None] - b[None], axis=2).min(1)
    return float((d <= tol).mean())


def draw(img, pts, name, color):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for x, y in pts:
        cv2.circle(vis, (int(x), int(y)), 4, color, 1)
    cv2.imwrite(name, vis)


if __name__ == "__main__":
    theory_check()

    gray = cv2.imread(IMG_PATH, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Не найдено изображение: {IMG_PATH}")
    gray = cv2.resize(gray, (800, int(800 * gray.shape[0] / gray.shape[1])))
    gray = cv2.GaussianBlur(gray, (3, 3), 0)               # лёгкое сглаживание шума

    # поворот на 30° с расширением холста (углы не обрезаются)
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ANGLE, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    rot = cv2.warpAffine(gray, M, (nw, nh), borderMode=cv2.BORDER_REPLICATE)

    methods = {
        "Harris (своя)": lambda im: nms_corners(harris_response(im)),
        "cv2.cornerHarris": cv_harris,
        "SIFT": sift_pts,
        "ORB": orb_pts,
    }
    results, found = [], {}
    for name, f in methods.items():
        p0, t = timeit(f, gray)
        p1, _ = timeit(f, rot, 1)
        rep = repeatability(p0, p1, M, rot.shape)
        found[name] = p0
        results.append((name, len(p0), rep, t))
        print(f"{name:18s} kp={len(p0):5d}  repeat={rep:6.1%}  t={t:7.1f} ms")

    own, ref = found["Harris (своя)"], found["cv2.cornerHarris"]
    print(f"Совпадение своей реализации с cv2.cornerHarris (≤2 px): {match_with(own, ref):.1%}")

    draw(gray, own, OUT + "harris_own.png", (0, 0, 255))
    draw(gray, ref, OUT + "harris_cv2.png", (0, 200, 0))
    pr, _ = timeit(methods["Harris (своя)"], rot, 1)
    draw(rot, pr, OUT + "harris_rot30.png", (0, 0, 255))