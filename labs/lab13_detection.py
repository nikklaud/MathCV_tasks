"""Лабораторная работа №13 — IoU, NMS и Precision–Recall для детектора лиц (Haar cascade из OpenCV).
Рядом со скриптом должны лежать 4 фото (имена ниже). Каскад берётся из cv2.data.haarcascades;
если там его нет — положите haarcascade_frontalface_default.xml рядом со скриптом."""
import os
import numpy as np
import cv2
import torch
import torchvision
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
LONG_SIDE = 1200            # длинная сторона рабочего изображения
IOU_MATCH = 0.5
CONF_THR = 3.0              # порог confidence для таблицы «до/после NMS»

# Ground truth: лица, размеченные вручную, xyxy в пикселях ИСХОДНЫХ кадров
GT = {
    "PXL_20260829_100136728_RAW-01_MP_COVER.jpg": [(1135, 835, 1235, 925), (310, 1110, 385, 1185)],      # ручей, кадр 1
    "PXL_20260829_100138173_RAW-01_COVER.jpg":    [(1430, 815, 1525, 905), (505, 1050, 580, 1135)],      # ручей, кадр 2
    "PXL_20260927_114530996.jpg": [(796, 570, 1060, 945), (0, 600, 125, 940), (1810, 660, 1940, 1080)],  # 3 лица (2 обрезаны)
    "PXL_20260927_114534614_MP.jpg": [(770, 560, 1190, 1040)],
}


# ---------- IoU: одна пара и векторизованный вариант ----------
def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + bb - inter + 1e-12)


def iou_matrix(A, B):
    """Векторизованный IoU: A (N,4), B (M,4) -> (N,M). Нет пересечения -> ширина/высота обрезаются нулём -> IoU = 0."""
    A, B = np.asarray(A, float).reshape(-1, 4), np.asarray(B, float).reshape(-1, 4)
    x1 = np.maximum(A[:, None, 0], B[None, :, 0]); y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2]); y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(A[:, 2] - A[:, 0], 0, None) * np.clip(A[:, 3] - A[:, 1], 0, None)
    area_b = np.clip(B[:, 2] - B[:, 0], 0, None) * np.clip(B[:, 3] - B[:, 1], 0, None)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-12)


# ---------- Greedy NMS ----------
def nms(boxes, scores, thr):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(boxes) != len(scores):
        raise ValueError("boxes и scores должны содержать одинаковое число элементов")
    order = np.argsort(-scores)                  # 1. сортировка по confidence (убывание)
    keep = []
    while len(order):
        i = order[0]                             # 2. берём лучший box
        keep.append(i)
        if len(order) == 1:
            break
        ious = iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= thr]           # 3. удаляем все с IoU > thr, повторяем
    return np.array(keep, dtype=int)


# ---------- Вопросы 1 и 2 ----------
def theory_check():
    print(f"Q1: IoU = {iou_xyxy((10, 20, 70, 90), (40, 50, 100, 110)):.4f}")
    boxes_iou = {("A", "B"): .65, ("A", "C"): .20, ("B", "C"): .55}
    conf = {"A": .95, "B": .85, "C": .70}
    kept = []
    for n in sorted(conf, key=conf.get, reverse=True):
        if all(boxes_iou.get((k, n), boxes_iou.get((n, k), 0)) <= .5 for k in kept):
            kept.append(n)
    print("Q2: после NMS (thr=0.5):", kept)
    tp = np.array([1, 0, 1, 1, 0]); ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    print("Q2: precision =", (ctp / (ctp + cfp)).round(3), " recall =", (ctp / 4).round(3))


# ---------- Детектор ----------
def load_cascade():
    for p in (os.path.join(BASE, "haarcascade_frontalface_default.xml"),
              os.path.join(getattr(cv2, "data", None).haarcascades, "haarcascade_frontalface_default.xml") if hasattr(cv2, "data") else ""):
        if p and os.path.exists(p):
            return cv2.CascadeClassifier(p)
    raise FileNotFoundError("haarcascade_frontalface_default.xml не найден")


def detect(casc, gray):
    """Сырые кандидаты: minNeighbors=0 (без встроенной группировки), confidence = levelWeights."""
    rects, _, w = casc.detectMultiScale3(gray, scaleFactor=1.05, minNeighbors=0, minSize=(24, 24), outputRejectLevels=True)
    if len(rects) == 0:
        return np.zeros((0, 4)), np.zeros(0)
    b = np.asarray(rects, float); b[:, 2:] += b[:, :2]
    return b, np.asarray(w, float).ravel()


# ---------- Сопоставление и PR ----------
def match_image(pred_b, pred_s, gt_b, thr=IOU_MATCH):
    """Для одного изображения: жадно по confidence, каждому prediction — ещё не занятый GT с IoU>=thr."""
    order = np.argsort(-pred_s)
    used = np.zeros(len(gt_b), bool)
    tp = np.zeros(len(pred_b), bool)
    M = iou_matrix(pred_b, gt_b) if len(gt_b) and len(pred_b) else np.zeros((len(pred_b), len(gt_b)))
    for i in order:
        if M.shape[1] == 0:
            break
        cand = np.where(~used & (M[i] >= thr))[0]
        if len(cand):
            j = cand[np.argmax(M[i, cand])]
            used[j] = True; tp[i] = True
    return tp, used


def pr_curve(all_scores, all_tp, n_gt):
    o = np.argsort(-np.asarray(all_scores))
    tp = np.asarray(all_tp)[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    return ctp / (ctp + cfp), ctp / n_gt, np.asarray(all_scores)[o]


def average_precision(prec, rec):
    """All-point AP: площадь под монотонной огибающей PR-кривой."""
    r = np.concatenate([[0], rec, [rec[-1] if len(rec) else 0]]); p = np.concatenate([[1], prec, [0]])
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    idx = np.nonzero(r[1:] != r[:-1])[0]
    return float(((r[idx + 1] - r[idx]) * p[idx + 1]).sum())


def evaluate(preds, gts, thr):
    """preds: {img: (boxes, scores)}, gts: {img: boxes}. Возвращает scores, tp-флаги, число GT."""
    S, T = [], []
    for k in preds:
        tp, _ = match_image(preds[k][0], preds[k][1], gts[k], thr)
        S += list(preds[k][1]); T += list(tp)
    return np.array(S), np.array(T, bool), sum(len(v) for v in gts.values())


if __name__ == "__main__":
    theory_check()
    casc = load_cascade()
    raw, gts, imgs = {}, {}, {}
    for name, boxes in GT.items():
        path = os.path.join(BASE, name)
        if not os.path.exists(path):
            print(f"Предупреждение: {name} не найден, кадр пропущен")
            continue
        im = cv2.imread(path)
        if im is None:
            print(f"Предупреждение: {name} не удалось прочитать, кадр пропущен")
            continue
        s = LONG_SIDE / max(im.shape[:2])
        imr = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        raw[name] = detect(casc, cv2.equalizeHist(cv2.cvtColor(imr, cv2.COLOR_BGR2GRAY)))
        gts[name] = np.array(boxes, float) * s
        imgs[name] = imr
    if not raw:
        raise FileNotFoundError("Не найдено ни одного изображения из GT. Проверьте файлы и их имена.")
    n_gt = sum(len(v) for v in gts.values())
    print(f"\nИзображений {len(GT)}, лиц в GT {n_gt}, сырых кандидатов {sum(len(v[0]) for v in raw.values())}")

    # --- NMS: свой vs torchvision.ops.nms (кандидаты с confidence >= CONF_THR) ---
    print(f"\nNMS IoU thr | boxes до | boxes после | = torchvision | precision | recall   (confidence >= {CONF_THR})")
    keeps, rows = {}, []
    for thr in (0.3, 0.5, 0.7):
        preds, same, before = {}, True, 0
        for k, (b, sc) in raw.items():
            m = sc >= CONF_THR
            b, sc = b[m], sc[m]
            before += len(b)
            kp = nms(b, sc, thr)
            kt = torchvision.ops.nms(torch.tensor(b, dtype=torch.float32), torch.tensor(sc, dtype=torch.float32), thr).numpy() if len(b) else np.array([], int)
            same &= set(kp) == set(kt)
            preds[k] = (b[kp], sc[kp])
        S, T, n = evaluate(preds, gts, IOU_MATCH)
        after = len(S)
        prec, rec = T.sum() / max(len(T), 1), T.sum() / n
        rows.append((thr, before, after, prec, rec))
        print(f"   {thr:.1f}      {before:7d}   {after:9d}      {str(same):5s}      {prec:.3f}     {rec:.3f}")
    # для PR curve используем ВСЕ кандидаты (без порога confidence) и NMS = 0.3
    keeps[0.3] = {k: (b[(kp := nms(b, sc, 0.3))], sc[kp]) for k, (b, sc) in raw.items()}

    # --- PR curve (NMS 0.3), все confidence ---
    best_thr = 0.3
    preds = keeps[best_thr]
    S, T, n = evaluate(preds, gts, IOU_MATCH)
    prec, rec, sc = pr_curve(S, T, n)
    ap50 = average_precision(prec, rec)
    aps = []
    for t in np.arange(0.5, 0.96, 0.05):
        S_, T_, n_ = evaluate(preds, gts, t)
        p_, r_, _ = pr_curve(S_, T_, n_)
        aps.append(average_precision(p_, r_))
    print(f"\nСобственная логика (NMS={best_thr}): AP50 = {ap50:.4f}, AP50-95 = {np.mean(aps):.4f}; "
          f"max recall = {rec.max():.3f}")
    try:
        from torchmetrics.detection import MeanAveragePrecision
        mp = MeanAveragePrecision(iou_type="bbox", box_format="xyxy", backend="pycocotools")
        for k in preds:
            mp.update([dict(boxes=torch.tensor(preds[k][0], dtype=torch.float32).reshape(-1, 4), scores=torch.tensor(preds[k][1], dtype=torch.float32),
                            labels=torch.zeros(len(preds[k][1]), dtype=torch.int64))],
                      [dict(boxes=torch.tensor(gts[k], dtype=torch.float32), labels=torch.zeros(len(gts[k]), dtype=torch.int64))])
        r = mp.compute()
        print(f"torchmetrics (COCO): mAP50 = {float(r['map_50']):.4f}, mAP50-95 = {float(r['map']):.4f}")
    except Exception as e:
        print("torchmetrics недоступен:", type(e).__name__)

    plt.figure(figsize=(5, 4))
    plt.step(rec, prec, where="post"); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.ylim(0, 1.05); plt.xlim(0, 1)
    plt.title(f"PR curve (лица), AP50 = {ap50:.3f}"); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(BASE, "pr_curve.png"), dpi=130); plt.close()

    # --- Разбор FP / FN и визуализация ---
    fp_list, fn_list = [], []
    fig, axs = plt.subplots(1, 4, figsize=(15, 5))
    for ax, (k, (b, sc)) in zip(axs, preds.items()):
        tp, used = match_image(b, sc, gts[k])
        vis = cv2.cvtColor(imgs[k], cv2.COLOR_BGR2RGB).copy()
        for g, u in zip(gts[k], used):
            if not u:
                cv2.rectangle(vis, tuple(g[:2].astype(int)), tuple(g[2:].astype(int)), (255, 140, 0), 4)
                best = iou_matrix(g[None], b).max() if len(b) else 0
                fn_list.append((k[-22:], g.round(0).tolist(), best))
        for bi, si, t in zip(b, sc, tp):
            if si < 3.0 and not t:                 # на картинке рисуем только уверенные FP
                continue
            cv2.rectangle(vis, tuple(bi[:2].astype(int)), tuple(bi[2:].astype(int)), (0, 200, 0) if t else (255, 0, 0), 3)
            if not t:
                fp_list.append((si, k[-22:], bi.round(0).tolist(), iou_matrix(bi[None], gts[k]).max()))
        ax.imshow(vis); ax.axis("off"); ax.set_title(k[-22:], fontsize=8)
    plt.figtext(0.5, 0.02, "зелёный — TP, красный — FP (conf ≥ 3), оранжевый — FN (пропущенный GT)", ha="center")
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "detections.png"), dpi=110)
    fp_all = sorted([(si, k[-22:], bi.round(0).tolist(), iou_matrix(bi[None], gts[k]).max())
                     for k, (b, sc) in preds.items() for bi, si, t in zip(b, sc, match_image(b, sc, gts[k])[0]) if not t], key=lambda x: -x[0])
    print("\nТоп-5 FP (confidence, файл, box в рабочих px, макс. IoU с GT):")
    for f in fp_all[:5]:
        print(f"   conf={f[0]:.2f}  {f[1]}  {f[2]}  IoU={f[3]:.2f}")
    print("FN (пропущенные лица): файл, GT box (рабочие px), лучший IoU предсказания")
    for f in fn_list:
        print("  ", f[0], f[1], f"best IoU={f[2]:.2f}")
    print(f"Всего FP: {len(fp_all)}, FN: {len(fn_list)}")
