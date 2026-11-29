"""Лабораторная работа №12 — Transfer learning (ResNet18), PCA/SVD и косинусная близость признаков.
Датасет собран из ваших фото: 5 классов «материалов» (вырезки 96x96 из двух снимков).
Рядом со скриптом должны лежать оба снимка (имена ниже)."""
import os
import glob
import copy
import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score

BASE = os.path.dirname(os.path.abspath(__file__))
STREAM = os.path.join(BASE, "PXL_20260829_100136728_RAW-01_MP_COVER.jpg")     # ручей
MOUNTAIN = os.path.join(BASE, "PXL_20261002_040201773.jpg")                   # горы и облака
CROP, N_TRAIN, N_VAL = 96, 60, 30
torch.manual_seed(0)
rng = np.random.default_rng(0)

# классы: (имя, снимок, область для train (x0,y0,x1,y1), область для val) — области НЕ пересекаются
CLASSES = [
    ("хвойный лес", STREAM, (0, 0, 800, 560),        (1700, 20, 2150, 400)),
    ("кусты",       STREAM, (20, 620, 640, 880),     (0, 880, 360, 1100)),
    ("камни",       STREAM, (440, 1290, 1060, 1540), (380, 1600, 780, 1870)),
    ("вода",        STREAM, (1470, 860, 1760, 1100), (1210, 860, 1440, 1100)),
    ("облака",      MOUNTAIN, (700, 0, 1510, 520),   (1750, 0, 2330, 290)),
]


# ---------- Вопросы 1 и 2 ----------
def theory_check():
    x, y = np.array([1, 2, 2.]), np.array([2, 1, 2.])
    print(f"Q1: cos = {x @ y / (np.linalg.norm(x) * np.linalg.norm(y)):.4f}")
    P = np.array([[1, 1], [2, 2], [3, 3.]])
    Xc = P - P.mean(0)
    C = Xc.T @ Xc / len(P)
    w, v = np.linalg.eigh(C)
    print(f"Q2: C =\n{C.round(4)}\n    eigenvalues = {w.round(4)}, PC1 = {v[:, -1].round(4)}")
    s = np.array([10, 3, 1.])
    e = s ** 2 / (s ** 2).sum()
    print(f"Q2: энергия rank-1 = {e[0] * 100:.2f}%, rank-2 = {e[:2].sum() * 100:.2f}%")


# ---------- Данные ----------
def sample_crops(img, box, n):
    x0, y0, x1, y1 = box
    out = []
    for _ in range(n):
        x = rng.integers(x0, x1 - CROP); y = rng.integers(y0, y1 - CROP)
        out.append(img[y:y + CROP, x:x + CROP])
    return out


def build_dataset():
    imgs, cache = {}, {}
    Xtr, ytr, Xva, yva = [], [], [], []
    for ci, (name, path, btr, bva) in enumerate(CLASSES):
        if path not in cache:
            im = cv2.imread(path)
            if im is None:
                raise FileNotFoundError(path)
            cache[path] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cache[path]
        Xtr += sample_crops(im, btr, N_TRAIN); ytr += [ci] * N_TRAIN
        Xva += sample_crops(im, bva, N_VAL); yva += [ci] * N_VAL
    return Xtr, np.array(ytr), Xva, np.array(yva)


MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def to_tensor(crops):
    arr = [cv2.resize(c, (224, 224), interpolation=cv2.INTER_CUBIC) / 255.0 for c in crops]
    arr = (np.stack(arr) - MEAN) / STD
    return torch.tensor(arr.transpose(0, 3, 1, 2), dtype=torch.float32)


def load_resnet18():
    try:
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        print("Веса: torchvision ResNet18_Weights.DEFAULT (ImageNet)")
    except Exception as e:                      # нет интернета: берём локальный чекпоинт из кэша torch
        files = glob.glob(os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18*.pth"))
        if not files:
            raise RuntimeError("Нет весов ResNet18: подключитесь к интернету") from e
        m = torchvision.models.resnet18()
        m.load_state_dict(torch.load(files[0], map_location="cpu"))
        print("Веса: локальный чекпоинт", os.path.basename(files[0]))
    return m


# ---------- Метрики / геометрия признаков ----------
def cosine_stats(E, y):
    E = E.astype(np.float64)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)      # нормировка -> косинус = скалярное произведение
    S = E @ E.T
    same = (y[:, None] == y[None]) & ~np.eye(len(y), dtype=bool)
    diff = y[:, None] != y[None]
    return S[same].mean(), S[diff].mean()


def pca_svd(E):
    """PCA через SVD центрированной матрицы: Xc = U S V^T, компоненты = строки V^T."""
    Xc = E - E.mean(0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T, s ** 2 / (s ** 2).sum(), Vt


def evaluate(head_logits, y):
    pred = head_logits.argmax(1).numpy()
    return (pred == y).mean(), f1_score(y, pred, average="macro")


if __name__ == "__main__":
    theory_check()
    Xtr_c, ytr, Xva_c, yva = build_dataset()
    print(f"\nTrain {len(ytr)}, Val {len(yva)}, классов {len(CLASSES)}")
    Xtr, Xva = to_tensor(Xtr_c), to_tensor(Xva_c)
    ytr_t, yva_t = torch.tensor(ytr), torch.tensor(yva)

    base = load_resnet18().eval()
    stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool, base.layer1, base.layer2, base.layer3).eval()
    with torch.no_grad():
        F3tr, F3va = stem(Xtr), stem(Xva)                    # кэш выходов замороженной части (layer1–layer3)

    def embed(layer4):
        layer4.eval()
        with torch.no_grad():
            return [torch.flatten(base.avgpool(layer4(f)), 1) for f in (F3tr, F3va)]     # 512-мерный embedding до classifier

    # ---- 1. Frozen backbone: учится только head ----
    layer4_fr = copy.deepcopy(base.layer4)
    Etr, Eva = embed(layer4_fr)
    head = nn.Linear(512, len(CLASSES))
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for ep in range(100):
        opt.zero_grad(); nn.functional.cross_entropy(head(Etr), ytr_t).backward(); opt.step()
    with torch.no_grad():
        acc_fr, f1_fr = evaluate(head(Eva), yva)
    Eva_fr = Eva.numpy().copy()
    n_head = sum(p.numel() for p in head.parameters())
    with torch.no_grad():
        tr_fr = evaluate(head(Etr), ytr)[0]
    print(f"\nFrozen: trainable = {n_head}, acc = {acc_fr:.3f}, macro-F1 = {f1_fr:.3f} (train acc = {tr_fr:.3f})")

    # ---- 2. Fine-tuning последнего stage (layer4) с малым LR ----
    layer4_ft = copy.deepcopy(base.layer4)
    head_ft = copy.deepcopy(head)
    n_ft = sum(p.numel() for p in layer4_ft.parameters()) + n_head
    opt = torch.optim.Adam([{"params": layer4_ft.parameters(), "lr": 1e-4}, {"params": head_ft.parameters(), "lr": 1e-3}])
    for ep in range(10):
        layer4_ft.train()
        perm = torch.randperm(len(ytr_t))
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            z = head_ft(torch.flatten(base.avgpool(layer4_ft(F3tr[idx])), 1))
            nn.functional.cross_entropy(z, ytr_t[idx]).backward(); opt.step()
    Etr2, Eva2 = embed(layer4_ft)
    with torch.no_grad():
        acc_ft, f1_ft = evaluate(head_ft(Eva2), yva)
    Eva_ft = Eva2.numpy().copy()
    with torch.no_grad():
        tr_ft = evaluate(head_ft(Etr2), ytr)[0]
    print(f"Fine-tune layer4: trainable = {n_ft}, acc = {acc_ft:.3f}, macro-F1 = {f1_ft:.3f} (train acc = {tr_ft:.3f})")

    # ---- 3. Геометрия признаков ----
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (title, E, acc, f1, ntr) in zip(axs, [("Frozen backbone", Eva_fr, acc_fr, f1_fr, n_head),
                                                  ("Fine-tuned layer4", Eva_ft, acc_ft, f1_ft, n_ft)]):
        Z, energy, _ = pca_svd(E)
        Zsk = PCA(2).fit_transform(E)
        same_diff = cosine_stats(E, yva)
        # сравнение с sklearn: доля объяснённой дисперсии PC1+PC2 и модуль корреляции координат
        corr = [abs(np.corrcoef(Z[:, i], Zsk[:, i])[0, 1]) for i in range(2)]
        print(f"{title}: энергия PC1={energy[0] * 100:.1f}%, PC2={energy[1] * 100:.1f}% (PC1+PC2 = {energy[:2].sum() * 100:.1f}%); "
              f"число компонент на 90% энергии = {int(np.searchsorted(np.cumsum(energy), 0.9) + 1)}; "
              f"совпадение с sklearn |corr| = {corr[0]:.3f}, {corr[1]:.3f}; cos same/diff = {same_diff[0]:.3f} / {same_diff[1]:.3f}")
        rows.append((title, ntr, acc, f1, same_diff[0], same_diff[1], energy[:2].sum()))
        for ci, (name, *_r) in enumerate(CLASSES):
            ax.scatter(Z[yva == ci, 0], Z[yva == ci, 1], s=18, label=name)
        ax.set_title(f"{title}\nacc={acc:.3f}, PC1+PC2={energy[:2].sum() * 100:.0f}%"); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    axs[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "pca_scatter.png"), dpi=130); plt.close()

    print("\nРежим              Trainable params   Accuracy   Macro-F1   Same/Diff cosine")
    for t, ntr, acc, f1, s, d, _ in rows:
        print(f"{t:18s} {ntr:12d}      {acc:.3f}     {f1:.3f}      {s:.3f} / {d:.3f}")

    # примеры вырезок по классам
    fig, axs = plt.subplots(2, 5, figsize=(10, 4.2))
    for ci, (name, *_r) in enumerate(CLASSES):
        axs[0, ci].imshow(Xtr_c[ci * N_TRAIN]); axs[0, ci].set_title(name + " (train)", fontsize=9)
        axs[1, ci].imshow(Xva_c[ci * N_VAL]); axs[1, ci].set_title(name + " (val)", fontsize=9)
    for a in axs.ravel(): a.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "samples.png"), dpi=110)
