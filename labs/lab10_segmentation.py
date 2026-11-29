"""Лабораторная работа №10 — Otsu, k-means (самостоятельно) и метрики сегментации.
Рядом со скриптом должна лежать папка photos/ с кадром 'photo_2026-10-23 10.06.58.jpeg' (лист с шахматной доской)."""
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(BASE, "photos", "photo_2026-10-23 10.06.58.jpeg")
W = 640
# Ручная разметка (ground truth): контур листа бумаги в пикселях исходного кадра 1280x964
GT_POLY = [(230, 165), (330, 178), (450, 188), (600, 190), (750, 188), (900, 178), (1000, 168), (1045, 162),
           (1175, 785), (1000, 783), (800, 780), (600, 775), (300, 768), (72, 760)]
FIXED_T = 128


# ---------- Вопросы 1 и 2 ----------
def theory_check():
    levels, counts = np.arange(4), np.array([4, 1, 1, 4], float)
    for t in range(3):
        w0, w1 = counts[:t + 1].sum() / 10, counts[t + 1:].sum() / 10
        m0 = (levels[:t + 1] * counts[:t + 1]).sum() / counts[:t + 1].sum()
        m1 = (levels[t + 1:] * counts[t + 1:]).sum() / counts[t + 1:].sum()
        print(f"Q1: t={t}: w0={w0:.1f}, mu0={m0:.2f}, w1={w1:.1f}, mu1={m1:.2f}, sigma_B^2={w0 * w1 * (m0 - m1) ** 2:.3f}")
    x = np.array([1, 2, 4, 10, 11, 13], float)
    c, lab = kmeans(x[:, None], np.array([[2.], [11.]]), verbose=True)
    print(f"Q2: центры {c.ravel()}, J = {((x - c[lab].ravel()) ** 2).sum():.3f}")


# ---------- Otsu (самостоятельно) ----------
def otsu(gray):
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    levels = np.arange(256)
    w0 = np.cumsum(p)
    mu_cum = np.cumsum(p * levels)
    mu_T = mu_cum[-1]
    w1 = 1 - w0
    valid = (w0 > 0) & (w1 > 0)
    sigma_b = np.zeros(256)
    mu0 = mu_cum[valid] / w0[valid]
    mu1 = (mu_T - mu_cum[valid]) / w1[valid]
    sigma_b[valid] = w0[valid] * w1[valid] * (mu0 - mu1) ** 2     # sigma_B^2(t)
    return int(np.argmax(sigma_b)), sigma_b, hist


# ---------- k-means (самостоятельно) ----------
def kmeans(X, centers, iters=100, tol=1e-4, verbose=False):
    centers = centers.astype(np.float64).copy()
    for it in range(iters):
        d = ((X[:, None, :] - centers[None]) ** 2).sum(2)          # assignment
        lab = d.argmin(1)
        new = np.array([X[lab == k].mean(0) if (lab == k).any() else centers[k] for k in range(len(centers))])  # update
        if verbose:
            print(f"   итерация {it + 1}: центры = {new.ravel().round(3)}")
        shift = np.abs(new - centers).max()
        centers = new
        if shift < tol:
            break
    return centers, lab


def kmeans_pp_init(X, k, rng):
    c = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d = np.min(((X[:, None] - np.array(c)[None]) ** 2).sum(2), axis=1)
        c.append(X[rng.choice(len(X), p=d / d.sum())])
    return np.array(c)


# ---------- Метрики ----------
def mask_metrics(pred, gt):
    pred = pred.astype(bool); gt = gt.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    tn = np.logical_and(~pred, ~gt).sum()
    iou = tp / (tp + fp + fn + 1e-12)
    dice = 2 * tp / (2 * tp + fp + fn + 1e-12)
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    acc = (tp + tn) / (tp + fp + fn + tn)
    return tp, fp, fn, tn, iou, dice, precision, recall, acc


def error_map(pred, gt):
    vis = np.full(pred.shape + (3,), 255, np.uint8)
    vis[pred & gt] = (80, 170, 60)       # TP — зелёный
    vis[pred & ~gt] = (60, 60, 230)      # FP — красный
    vis[~pred & gt] = (230, 130, 40)     # FN — синий (BGR)
    return vis


def clean(mask):
    """Морфологическая очистка: закрытие, заливка дыр, самая большая связная область."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnt, -1, 1, -1)
    return filled.astype(bool)


if __name__ == "__main__":
    theory_check()
    img0 = cv2.imread(IMG)
    if img0 is None:
        raise FileNotFoundError(IMG)
    s = W / img0.shape[1]
    img = cv2.resize(img0, (W, int(img0.shape[0] * s)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gt = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(gt, [(np.array(GT_POLY) * s).astype(np.int32)], 1)
    gt = gt.astype(bool)

    # Otsu: собственный и OpenCV
    t, sigma_b, hist = otsu(gray)
    t_cv, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print(f"\nOtsu: свой t = {t}, OpenCV t = {t_cv:.0f}")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].bar(range(256), hist, width=1, color="gray"); ax[0].axvline(t, color="r", label=f"Otsu t={t}")
    ax[0].axvline(FIXED_T, color="b", ls="--", label=f"фикс. T={FIXED_T}"); ax[0].set_title("Гистограмма"); ax[0].legend()
    ax[1].plot(sigma_b); ax[1].axvline(t, color="r"); ax[1].set_title("σ_B²(t)")
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "otsu_hist.png"), dpi=130); plt.close()

    # k-means на Lab-цвете (k=3), объект = самый светлый кластер
    lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
    rng = np.random.default_rng(0)
    best = None
    for seed in range(3):                                  # 3 разных инициализации — смотрим на J
        c0 = kmeans_pp_init(lab_img[::7], 3, np.random.default_rng(seed))
        c, lbl = kmeans(lab_img, c0)
        J = ((lab_img - c[lbl]) ** 2).sum()
        print(f"k-means (Lab, k=3), инициализация {seed}: J = {J:.3e}")
        if best is None or J < best[0]:
            best = (J, c, lbl)
    _, c, lbl = best
    bright = np.argmax(c[:, 0])
    km_mask = (lbl == bright).reshape(gray.shape)
    print("Центры кластеров (L,a,b):\n", c.round(1), " объект = кластер", bright)

    # GrabCut по прямоугольнику вокруг листа
    ys, xs = np.nonzero(gt)
    rect = (max(xs.min() - 10, 0), max(ys.min() - 10, 0), xs.max() - xs.min() + 20, ys.max() - ys.min() + 20)
    gc_mask = np.zeros(gray.shape, np.uint8)
    cv2.grabCut(img, gc_mask, rect, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
    gc = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)

    preds = {
        f"Порог T={FIXED_T}": gray > FIXED_T,
        f"Otsu (t={t})": gray > t,
        "k-means (Lab, k=3)": km_mask,
        "GrabCut": gc,
        "Otsu + очистка": clean(gray > t),
    }
    print("\nМетод                 IoU     Dice    Precision  Recall   Accuracy")
    rows = []
    for name, m in preds.items():
        tp, fp, fn, tn, iou, dice, pr, rc, acc = mask_metrics(m, gt)
        rows.append((name, iou, dice, pr, rc, acc, tp, fp, fn, tn))
        print(f"{name:20s}  {iou:.3f}   {dice:.3f}   {pr:.3f}      {rc:.3f}    {acc:.3f}")
    with open(os.path.join(BASE, "metrics.csv"), "w", encoding="utf-8") as f:
        f.write("method,IoU,Dice,Precision,Recall,Accuracy,TP,FP,FN,TN\n")
        for r in rows:
            f.write(",".join([r[0]] + [f"{v:.4f}" if isinstance(v, float) else str(int(v)) for v in r[1:]]) + "\n")

    # error maps
    fig, axs = plt.subplots(2, 3, figsize=(11, 6))
    axs = axs.ravel()
    axs[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); axs[0].contour(gt, [0.5], colors="y"); axs[0].set_title("Фото + GT")
    for a, (name, m) in zip(axs[1:], preds.items()):
        a.imshow(cv2.cvtColor(error_map(m, gt), cv2.COLOR_BGR2RGB)); a.set_title(name)
    for a in axs: a.axis("off")
    plt.figtext(0.5, 0.01, "зелёный — TP, красный — FP, синий — FN", ha="center")
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "error_maps.png"), dpi=120)
    cv2.imwrite(os.path.join(BASE, "gt_check.png"), np.hstack([img, cv2.cvtColor(gt.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)]))
