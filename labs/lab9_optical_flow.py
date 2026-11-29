"""Лабораторная работа №9 — optical flow и least squares (Lucas–Kanade).
Рядом со скриптом должны лежать два последовательных кадра (имена в F1, F2)."""
import os
import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
F1 = os.path.join(BASE, "PXL_20260829_100136728_RAW-01_MP_COVER.jpg")   # кадр 1
F2 = os.path.join(BASE, "PXL_20260829_100138173_RAW-01_COVER.jpg")      # кадр 2 (через ~1.5 с)
W = 480          # ширина рабочего изображения
WIN = 21         # окно LK (WIN x WIN), радиус = 10
LEVELS = 3       # уровней пирамиды в собственной реализации


# ---------- Вопросы 1 и 2 ----------
def theory_check():
    A = np.array([[1, 0], [0, 1], [1, 1]], float)
    b = np.array([1, 2, 2], float)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    ev = np.linalg.eigvalsh(A.T @ A)
    print(f"Q2: (u, v) = {np.round(x, 4)}; собств. значения AtA = {ev}; cond(AtA) = {ev[-1] / ev[0]:.2f}")


def load(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    h, w = im.shape
    return cv2.resize(im, (W, int(h * W / w)), interpolation=cv2.INTER_AREA)


# ---------- Собственный Lucas–Kanade для одной точки ----------
def build_A(g1, p, win=WIN):
    """Матрица A = [Ix, Iy] по всем пикселям окна вокруг точки p (кадр 1)."""
    Ix = cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    Iy = cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gx = cv2.getRectSubPix(Ix, (win, win), tuple(map(float, p)))
    gy = cv2.getRectSubPix(Iy, (win, win), tuple(map(float, p)))
    return np.column_stack([gx.ravel(), gy.ravel()])


def solve_lk(A, b):
    """Решение A[u,v] = b через lstsq (без inverse(AtA)) + singular values и condition number."""
    flow, _, rank, s = np.linalg.lstsq(A, b, rcond=None)
    cond = s[0] / s[-1] if s[-1] > 1e-12 else np.inf
    return flow, s, cond


def one_shot(g1, g2, p, win=WIN):
    """Формула из задания: один шаг, без итераций (подходит только для малых смещений)."""
    A = build_A(g1, p, win)
    It = (cv2.getRectSubPix(g2, (win, win), tuple(map(float, p))) -
          cv2.getRectSubPix(g1, (win, win), tuple(map(float, p))))
    b = -It.ravel()
    return solve_lk(A, b)


def pyramid(img, levels):
    out = [img]
    for _ in range(levels - 1):
        out.append(cv2.pyrDown(out[-1]))
    return out


def lk_pyramid(g1, g2, p, win=WIN, levels=LEVELS, iters=8):
    """Итеративный LK «от грубого к точному»: на каждом уровне warp окна кадра 2 и lstsq для поправки."""
    P1, P2 = pyramid(g1, levels), pyramid(g2, levels)
    flow = np.zeros(2)
    for l in range(levels - 1, -1, -1):
        pl = np.asarray(p, float) / 2 ** l
        A = build_A(P1[l], pl, win)
        T = cv2.getRectSubPix(P1[l], (win, win), tuple(pl))
        for _ in range(iters):
            patch = cv2.getRectSubPix(P2[l], (win, win), tuple(pl + flow))
            d = np.linalg.lstsq(A, -(patch - T).ravel(), rcond=None)[0]
            flow += d
            if np.hypot(*d) < 0.01:
                break
        if l > 0:
            flow *= 2
    _, s, cond = solve_lk(build_A(g1, p, win), np.zeros(win * win))
    return flow, s, cond


# ---------- Выбор точек: угол / граница / плоская область ----------
def structure_eigs(g1, win=WIN):
    Ix = cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    Iy = cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    k = lambda a: cv2.boxFilter(a, -1, (win, win), normalize=False)
    Sxx, Syy, Sxy = k(Ix * Ix), k(Iy * Iy), k(Ix * Iy)
    tr, det = Sxx + Syy, Sxx * Syy - Sxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    return tr / 2 + disc, tr / 2 - disc                  # lambda_max, lambda_min


def lk_opencv(I1, I2, pts):
    p2, st, _ = cv2.calcOpticalFlowPyrLK(I1, I2, pts.reshape(-1, 1, 2).astype(np.float32), None,
                                         winSize=(WIN, WIN), maxLevel=3)
    return (p2 - pts.reshape(-1, 1, 2)).reshape(-1, 2), st.ravel() == 1


if __name__ == "__main__":
    theory_check()
    I1, I2 = load(F1), load(F2)
    g1 = cv2.GaussianBlur(I1.astype(np.float32), (0, 0), 1.0)
    g2 = cv2.GaussianBlur(I2.astype(np.float32), (0, 0), 1.0)
    h, w = I1.shape
    r = WIN // 2 + 2

    # 1. Shi–Tomasi + OpenCV LK
    pts = cv2.goodFeaturesToTrack(I1, 300, 0.05, 15).reshape(-1, 2)
    fl, ok = lk_opencv(I1, I2, pts)
    print(f"\nShi–Tomasi: {len(pts)} точек, OpenCV LK отследил {ok.sum()}")
    lmax, lmin = structure_eigs(g1)
    inside = lambda p: r <= p[0] < w - r and r <= p[1] < h - r

    def local_ref(p):                                   # «эталон»: медиана LK-потока 8 ближайших точек
        d = np.hypot(*(pts[ok] - p).T)
        idx = np.argsort(d)[:8]
        return np.median(fl[ok][idx], axis=0), np.median(np.hypot(*(fl[ok][idx] - np.median(fl[ok][idx], axis=0)).T))

    # угол: Shi–Tomasi-точка с максимальным lambda_min, поток согласован с соседями (статичный фон)
    best, corner = -1, None
    for p, f, o in zip(pts, fl, ok):
        if not (o and inside(p)):
            continue
        ref, spread = local_ref(p)
        sc = lmin[int(p[1]), int(p[0])]
        if spread < 1.0 and np.hypot(*(f - ref)) < 1.0 and sc > best:
            best, corner = sc, p
    # граница: lambda_min / lambda_max мало при большом lambda_max
    gridy, gridx = np.mgrid[r:h - r:4, r:w - r:4]
    ratio = (lmin / (lmax + 1e-9))[gridy, gridx]
    strong = lmax[gridy, gridx] > np.percentile(lmax, 70)
    cand = np.where(strong & (ratio < 0.03), lmax[gridy, gridx], 0)
    j = np.unravel_index(np.argmax(cand), cand.shape)
    edge = np.array([gridx[j], gridy[j]], float)
    # плоская область: минимальная сумма градиентов в окне
    j = np.unravel_index(np.argmin(lmax[gridy, gridx] + lmin[gridy, gridx]), ratio.shape)
    flat = np.array([gridx[j], gridy[j]], float)

    sel = [("угол", corner), ("граница", edge), ("плоская", flat)]
    P = np.array([p for _, p in sel])
    cv_fl, cv_ok = lk_opencv(I1, I2, P)
    print("\nТочка (x,y)   Тип       one-shot (u,v)   итеративный (u,v)   OpenCV (u,v)    эталон(соседи)   cond(A)")
    rows = []
    for (name, p), cf, co in zip(sel, cv_fl, cv_ok):
        f1, s1, c1 = one_shot(g1, g2, p)
        f2, s2, c2 = lk_pyramid(g1, g2, p)
        ref, _ = local_ref(p)
        rows.append((name, p, f1, f2, cf if co else None, ref, c2, s2))
        cvs = f"({cf[0]:6.2f},{cf[1]:6.2f})" if co else "   не отслежена  "
        print(f"({p[0]:3.0f},{p[1]:3.0f})   {name:8s} ({f1[0]:6.2f},{f1[1]:6.2f})   ({f2[0]:6.2f},{f2[1]:6.2f})      {cvs}  "
              f"({ref[0]:6.2f},{ref[1]:6.2f})   {c2:9.1f}")
    print("singular values A:", {n: np.round(s, 1).tolist() for n, _, _, _, _, _, _, s in rows})

    # визуализация
    vis = cv2.cvtColor(I1, cv2.COLOR_GRAY2BGR)
    for (name, p), col in zip(sel, [(0, 0, 255), (0, 200, 0), (255, 120, 0)]):
        x, y = int(p[0]), int(p[1])
        cv2.rectangle(vis, (x - 10, y - 10), (x + 10, y + 10), col, 2)
        cv2.putText(vis, name, (x + 14 if x < w - 90 else x - 80, y - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    cv2.imwrite(os.path.join(BASE, "points.png"), vis)
    with open(os.path.join(BASE, "table.csv"), "w", encoding="utf-8") as fh:
        fh.write("type,x,y,one_u,one_v,iter_u,iter_v,cv_u,cv_v,ref_u,ref_v,cond\n")
        for n, p, f1, f2, c, ref, cd, _ in rows:
            cu, cvv = (c if c is not None else (np.nan, np.nan))
            fh.write(f"{n},{p[0]:.0f},{p[1]:.0f},{f1[0]:.3f},{f1[1]:.3f},{f2[0]:.3f},{f2[1]:.3f},{cu:.3f},{cvv:.3f},{ref[0]:.3f},{ref[1]:.3f},{cd:.2f}\n")
