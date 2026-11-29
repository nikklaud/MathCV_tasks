"""Лабораторная работа №14 — BCE, soft Dice и их градиенты; U-Net: BCE vs BCE+Dice, подбор threshold.
Задача: сегментация листа бумаги с шахматной доской (10 ваших кадров калибровки).
Рядом со скриптом должна лежать папка photos/ с 10 кадрами (*.jpeg). Маски строятся автоматически:
контур листа размечен вручную на одном кадре и переносится на остальные через гомографию по углам доски."""
import os
import glob
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.path.join(BASE, "photos")
REF_NAME = "10.06.58"                                       # опорный кадр с ручной разметкой листа
REF_CORNERS = [(230, 168), (1050, 162), (1180, 790), (72, 763)]   # углы листа на нём (пиксели кадра 1280x964)
PATTERN = (7, 7)
SIZE = (128, 96)                                            # (ширина, высота) входа сети
VAL, TEST = ["10.06.56", "10.07.02"], ["10.06.49", "10.07.04"]
torch.manual_seed(0); np.random.seed(0)


# ---------- Функции потерь (самостоятельно) ----------
def bce_prob(p, y, eps=1e-12):
    """BCE по вероятностям (для проверки ручных примеров)."""
    p = p.clamp(eps, 1 - eps)
    return -(y * p.log() + (1 - y) * (1 - p).log())


def bce_with_logits(z, y):
    """Устойчивая форма: max(z,0) - z*y + log(1 + exp(-|z|)); не вычисляет sigmoid и log(0)."""
    return z.clamp(min=0) - z * y + torch.log1p(torch.exp(-z.abs()))


def soft_dice(prob, target, eps=1e-7):
    inter = (prob * target).sum(dim=(1, 2, 3))             # суммируем по C, H, W — отдельно для каждого изображения
    den = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((2 * inter + eps) / (den + eps)).mean()


# ---------- Вопросы 1 и 2 ----------
def theory_check():
    y = torch.tensor([1., 0, 1, 0]); p = torch.tensor([.9, .2, .6, .1])
    print(f"Q1: mean BCE = {bce_prob(p, y).mean():.4f}")
    y2 = torch.tensor([1., 1, 0, 0]).view(1, 1, 2, 2); p2 = torch.tensor([.8, .6, .3, .1]).view(1, 1, 2, 2)
    print(f"Q2: soft Dice = {soft_dice(p2, y2, eps=0):.4f}")
    z = torch.tensor(np.log(.8 / .2), dtype=torch.float64, requires_grad=True)    # sigmoid(z) = 0.8
    bce_with_logits(z, torch.tensor(1., dtype=torch.float64)).backward()
    h = 1e-6
    fd = (bce_with_logits(z.detach() + h, torch.tensor(1., dtype=torch.float64)) - bce_with_logits(z.detach() - h, torch.tensor(1., dtype=torch.float64))) / (2 * h)
    print(f"Q2: dBCE/dz при p=0.8, y=1: autograd = {z.grad:.4f}, конечные разности = {fd:.4f}, p - y = {-0.2}")
    zz = torch.randn(1000); yy = (torch.rand(1000) > .5).float()
    print(f"    bce_with_logits vs F.binary_cross_entropy_with_logits: max diff = {(bce_with_logits(zz, yy) - F.binary_cross_entropy_with_logits(zz, yy, reduction='none')).abs().max():.2e}")


# ---------- Данные ----------
def load_gray_rgb(path):
    im = cv2.imread(path)
    if im is None:
        raise OSError(f"Не удалось прочитать изображение: {path}")
    if im.shape[0] > im.shape[1]:                           # к единой (альбомной) ориентации
        im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
    return im


def board_corners(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCorners(g, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        raise RuntimeError("доска не найдена")
    return cv2.cornerSubPix(g, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)).reshape(-1, 2)


def grid_rot(r):
    xy = np.mgrid[0:7, 0:7].T.reshape(-1, 2).astype(np.float64)       # координаты углов доски в «клетках»
    for _ in range(r):
        xy = np.c_[6 - xy[:, 1], xy[:, 0]]
    return xy


def make_dataset():
    files = sorted(glob.glob(os.path.join(PHOTOS, "*.jp*g")))
    names = [os.path.splitext(os.path.basename(f))[0].split()[-1] for f in files]
    if not files:
        raise FileNotFoundError(f"В папке {PHOTOS} нет фотографий (*.jpg/*.jpeg)")
    if REF_NAME not in names:
        raise ValueError(f"Опорный кадр {REF_NAME!r} не найден. Доступны: {', '.join(names)}")
    ims = [load_gray_rgb(f) for f in files]
    refi = names.index(REF_NAME)
    Href, _ = cv2.findHomography(grid_rot(0), board_corners(ims[refi]))
    paper = cv2.perspectiveTransform(np.array(REF_CORNERS, np.float64).reshape(-1, 1, 2), np.linalg.inv(Href)).reshape(-1, 2)   # лист в координатах доски
    masks = []
    for im in ims:
        c = board_corners(im)
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        bright = (g > cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]).astype(np.uint8)
        best = None
        for r in range(4):                                  # доска симметрична: перебираем 4 поворота индексации
            H, _ = cv2.findHomography(grid_rot(r), c)
            quad = cv2.perspectiveTransform(paper.reshape(-1, 1, 2), H).reshape(-1, 2)
            m = np.zeros(g.shape, np.uint8); cv2.fillPoly(m, [quad.astype(np.int32)], 1)
            iou = (m & bright).sum() / max((m | bright).sum(), 1)           # выбираем ориентацию, совпадающую с «белым»
            if best is None or iou > best[0]:
                best = (iou, m)
        masks.append(best[1])
    X = np.stack([cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA) for im in ims])[..., ::-1] / 255.0
    Y = np.stack([cv2.resize(m, SIZE, interpolation=cv2.INTER_NEAREST) for m in masks])
    return names, ims, masks, X.astype(np.float32).transpose(0, 3, 1, 2), Y.astype(np.float32)[:, None]


# ---------- U-Net ----------
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1, self.e2, self.e3 = block(3, 16), block(16, 32), block(32, 64)
        self.u2, self.d2 = nn.ConvTranspose2d(64, 32, 2, 2), block(64, 32)
        self.u1, self.d1 = nn.ConvTranspose2d(32, 16, 2, 2), block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        a = self.e1(x); b = self.e2(F.max_pool2d(a, 2)); c = self.e3(F.max_pool2d(b, 2))
        d = self.d2(torch.cat([self.u2(c), b], 1)); d = self.d1(torch.cat([self.u1(d), a], 1))
        return self.out(d)                                  # logits (без sigmoid)


def augment(x, y):
    if np.random.rand() < .5: x, y = x.flip(3), y.flip(3)
    if np.random.rand() < .5: x, y = x.flip(2), y.flip(2)
    x = (x * (0.8 + 0.4 * torch.rand(x.shape[0], 1, 1, 1)) + 0.1 * (torch.rand(x.shape[0], 1, 1, 1) - .5)).clamp(0, 1)
    return x, y


def train(kind, Xtr, Ytr, epochs=150):
    torch.manual_seed(0)
    net = UNet(); opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for ep in range(epochs):
        net.train()
        x, y = augment(Xtr, Ytr)
        z = net(x)
        loss = bce_with_logits(z, y).mean()
        if kind == "bce+dice":
            loss = loss + (1 - soft_dice(torch.sigmoid(z), y))
        opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


def hard_metrics(prob, y, thr):
    pred = (prob > thr); y = y > .5
    tp = (pred & y).sum().item(); fp = (pred & ~y).sum().item(); fn = (~pred & y).sum().item()
    return tp / (tp + fp + fn + 1e-12), 2 * tp / (2 * tp + fp + fn + 1e-12)


if __name__ == "__main__":
    theory_check()
    names, ims, masks, X, Y = make_dataset()
    missing = [n for n in VAL + TEST if n not in names]
    if missing:
        raise ValueError(
            "В наборе отсутствуют кадры из VAL/TEST: " + ", ".join(missing) +
            ". Добавьте заявленные фотографии в папку photos."
        )
    print(f"\nИзображений {len(names)}, размер {SIZE}, доля листа в кадре: {Y.mean():.2f} (min {Y.mean((1, 2, 3)).min():.2f}, max {Y.mean((1, 2, 3)).max():.2f})")
    cv2.imwrite(os.path.join(BASE, "masks_check.jpg"), np.vstack([np.hstack([
        cv2.drawContours(cv2.resize(ims[i], (320, 240)).copy(), cv2.findContours(cv2.resize(masks[i], (320, 240), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 255), 2)
        for i in range(r * 5, r * 5 + 5)]) for r in range(2)]))
    idx = lambda ns: [names.index(n) for n in ns]
    itest, ival = idx(TEST), idx(VAL)
    itrain = [i for i in range(len(names)) if i not in itest + ival]
    print("train:", [names[i] for i in itrain], "val:", VAL, "test:", TEST)
    Xt, Yt = torch.tensor(X[itrain]), torch.tensor(Y[itrain])
    Xv, Yv, Xs, Ys = torch.tensor(X[ival]), torch.tensor(Y[ival]), torch.tensor(X[itest]), torch.tensor(Y[itest])

    thrs = [0.3, 0.4, 0.5, 0.6, 0.7]
    rows, probs = [], {}
    for kind in ("bce", "bce+dice"):
        net = train(kind, Xt, Yt)
        with torch.no_grad():
            pv, ps = torch.sigmoid(net(Xv)), torch.sigmoid(net(Xs))
        res = {t: hard_metrics(pv, Yv, t) for t in thrs}
        bt = max(thrs, key=lambda t: res[t][1])               # threshold выбирается по Dice на val
        test_iou, test_dice = hard_metrics(ps, Ys, bt)
        print(f"\n{kind}: val IoU/Dice по threshold: " + ", ".join(f"{t}: {res[t][0]:.3f}/{res[t][1]:.3f}" for t in thrs))
        print(f"   лучший threshold (val Dice) = {bt}; val IoU = {res[bt][0]:.3f}, Dice = {res[bt][1]:.3f}; TEST IoU = {test_iou:.3f}, Dice = {test_dice:.3f}")
        rows.append((kind, res[bt][0], res[bt][1], bt, test_iou, test_dice, res)); probs[kind] = (ps, bt)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for kind, *_r, res in rows:
        ax.plot(thrs, [res[t][1] for t in thrs], "o-", label=kind)
    ax.set_xlabel("threshold"); ax.set_ylabel("val Dice"); ax.grid(alpha=.3); ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(BASE, "threshold_dice.png"), dpi=130); plt.close()

    # original / GT / prediction / error map на test
    fig, axs = plt.subplots(len(itest) * 1, 5, figsize=(13, 2.6 * len(itest)))
    for r, i in enumerate(itest):
        ps_b, tb = probs["bce"]; ps_d, td = probs["bce+dice"]
        pred = (ps_d[r, 0].numpy() > td); gt = Ys[r, 0].numpy() > .5
        err = np.full(pred.shape + (3,), 255, np.uint8)
        err[pred & gt] = (70, 170, 60); err[pred & ~gt] = (230, 60, 60); err[~pred & gt] = (60, 120, 230)
        panels = [Xs[r].numpy().transpose(1, 2, 0), gt, ps_b[r, 0].numpy() > tb, pred, err]
        for a, p, t in zip(axs[r], panels, ["фото " + names[i], "GT", "BCE", "BCE+Dice", "ошибки: FP красн., FN синий"]):
            a.imshow(p, cmap="gray" if p.ndim == 2 else None); a.set_title(t, fontsize=8); a.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "test_predictions.png"), dpi=120)

    print("\nLoss        Best val IoU  Best val Dice  Best thr   TEST IoU  TEST Dice")
    for kind, vi, vd, bt, ti, td_, _ in rows:
        print(f"{kind:10s}  {vi:10.3f}  {vd:12.3f}  {bt:8.1f}  {ti:9.3f}  {td_:9.3f}")
