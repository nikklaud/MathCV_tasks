"""Лабораторная работа №6 — SIFT + FLANN, ratio test, RANSAC homography, reprojection error.
Скрипт и два фото должны лежать в одной папке."""
import os
import math
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
IMG_A = os.path.join(BASE, "PXL_20260927_114530996.jpg")
IMG_B = os.path.join(BASE, "PXL_20260927_114534614_MP.jpg")
WIDTH = 900          # ширина, до которой уменьшаем снимки
T_CHOSEN = 0.75      # выбранный порог ratio test


# ---------- Вопросы 1 и 2 ----------
def theory_check():
    for d1, d2 in [(42, 68), (55, 65)]:
        r = d1 / d2
        print(f"Q1: {d1}/{d2} = {r:.3f} -> {'принят' if r < 0.75 else 'отклонён'}")
    p, w, s = 0.995, 0.55, 4
    N = math.log(1 - p) / math.log(1 - w ** s)
    print(f"Q2: N = {N:.2f} -> {math.ceil(N)}")
    x, y, u, v = 2, 3, 5, 7
    A = np.array([[-x, -y, -1, 0, 0, 0, u * x, u * y, u],
                  [0, 0, 0, -x, -y, -1, v * x, v * y, v]])
    print("Q2: строки DLT:\n", A)


# ---------- Вспомогательные функции ----------
def load(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Не найдено изображение: {path}")
    h, w = img.shape[:2]
    return cv2.resize(img, (WIDTH, int(h * WIDTH / w)))


def project_points(H, pts):
    """Самостоятельная проекция: Hx, затем деление на третью компоненту."""
    pts = np.asarray(pts, dtype=float)
    pts_h = np.c_[pts, np.ones(len(pts))]
    q = (H @ pts_h.T).T
    return q[:, :2] / q[:, 2:3]


def ratio_test(knn, T):
    return [m for m, n in knn if m.distance < T * n.distance]


def reproj_stats(H, src, dst):
    err = np.linalg.norm(project_points(H, src) - dst, axis=1)
    return err.mean(), np.median(err), np.sqrt(np.mean(err ** 2)), err


if __name__ == "__main__":
    theory_check()
    A, B = load(IMG_A), load(IMG_B)
    gA, gB = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (A, B))

    # 1. SIFT + FLANN, KNN k=2
    sift = cv2.SIFT_create()
    kpA, dA = sift.detectAndCompute(gA, None)
    kpB, dB = sift.detectAndCompute(gB, None)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    knn = flann.knnMatch(dA, dB, k=2)
    print(f"\nKeypoints: A={len(kpA)}, B={len(kpB)}, пар KNN={len(knn)}")

    # 2. Ratio test для T = 0.55 ... 0.90 (+ доля inliers при RANSAC 3 px)
    Ts = np.round(np.arange(0.55, 0.901, 0.05), 2)
    counts, purity = [], []
    print("\nT     matches  inlier ratio (RANSAC 3 px)")
    for T in Ts:
        g = ratio_test(knn, T)
        counts.append(len(g))
        if len(g) >= 4:
            s_ = np.float32([kpA[m.queryIdx].pt for m in g])
            d_ = np.float32([kpB[m.trainIdx].pt for m in g])
            _, mk = cv2.findHomography(s_, d_, cv2.RANSAC, 3.0)
            purity.append(float(mk.sum()) / len(g))
        else:
            purity.append(0.0)
        print(f"{T:.2f}  {counts[-1]:6d}   {purity[-1]:.1%}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(Ts, counts, "o-", color="tab:blue")
    ax.set_xlabel("Порог ratio test T")
    ax.set_ylabel("Число matches", color="tab:blue")
    ax.grid(alpha=.3)
    ax2 = ax.twinx()
    ax2.plot(Ts, np.array(purity) * 100, "s--", color="tab:red")
    ax2.set_ylabel("Доля inliers, %", color="tab:red")
    plt.title("Зависимость числа matches от T")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "plot_T_matches.png"), dpi=130)

    # 3. Выбранные matches
    good = ratio_test(knn, T_CHOSEN)
    src = np.float32([kpA[m.queryIdx].pt for m in good])
    dst = np.float32([kpB[m.trainIdx].pt for m in good])
    print(f"\nВыбрано T={T_CHOSEN}: {len(good)} matches")

    # 4. RANSAC для разных порогов
    print("\nthr  matches  inliers  ratio   mean    median  RMSE (px)")
    results = {}
    for thr in (1, 3, 5, 8):
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, thr)
        m = mask.ravel().astype(bool)
        mean, med, rmse, _ = reproj_stats(H, src[m], dst[m])
        results[thr] = (H, m)
        print(f"{thr:<4d} {len(good):6d}  {m.sum():6d}  {m.mean():6.1%}  {mean:6.2f}  {med:6.2f}  {rmse:6.2f}")

    # 5. Визуализация для thr = 3 px
    H, m = results[3]
    print("\nH (thr=3):\n", np.round(H / H[2, 2], 5))
    h, w = A.shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    proj = project_points(H, corners)
    print("Углы A -> B:\n", np.round(proj, 1))

    # холст расширен, чтобы была видна рамка, выходящая за границы второго снимка
    hb, wb = B.shape[:2]
    l, t = int(max(0, -proj[:, 0].min())) + 20, int(max(0, -proj[:, 1].min())) + 20
    r, bt = int(max(0, proj[:, 0].max() - wb)) + 20, int(max(0, proj[:, 1].max() - hb)) + 20
    canvas = cv2.copyMakeBorder(B, t, bt, l, r, cv2.BORDER_CONSTANT, value=(235, 235, 235))
    cv2.rectangle(canvas, (l, t), (l + wb, t + hb), (255, 0, 0), 4)           # границы фото 2
    cv2.polylines(canvas, [(proj + [l, t]).astype(np.int32)], True, (0, 160, 0), 8)  # фото 1 в системе фото 2
    cv2.imwrite(os.path.join(BASE, "corners_on_B.png"), canvas)

    out = np.hstack([A, B])
    off = A.shape[1]
    rng = np.random.default_rng(0)
    for idx, color in ((np.nonzero(~m)[0], (0, 0, 255)),      # outliers — красные (40 шт.)
                       (np.nonzero(m)[0], (0, 255, 0))):      # inliers — зелёные (40 шт.)
        for i in rng.permutation(idx)[:40]:
            p, q = src[i], dst[i]
            cv2.line(out, (int(p[0]), int(p[1])), (int(q[0]) + off, int(q[1])), color, 2)
            cv2.circle(out, (int(p[0]), int(p[1])), 5, color, -1)
            cv2.circle(out, (int(q[0]) + off, int(q[1])), 5, color, -1)
    cv2.imwrite(os.path.join(BASE, "matches_inliers_outliers.png"), out)