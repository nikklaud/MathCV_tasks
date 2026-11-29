"""Лабораторная работа №11 — CNN: размерности, параметры, receptive field, softmax/CE и градиент p − y.
Датасет: sklearn digits (1797 изображений цифр 8x8, 10 классов) — скачивать ничего не нужно."""
import os
import math
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

BASE = os.path.dirname(os.path.abspath(__file__))
torch.manual_seed(0); np.random.seed(0)


# ---------- Формулы для ручного расчёта ----------
def conv_out(h, k, s=1, p=0):
    return (h + 2 * p - k) // s + 1


def conv_params(cin, cout, k):
    return cout * (cin * k * k + 1)


def receptive_field(layers):
    """layers: список (kernel, stride). r_out = r + (k-1)*j, j_out = j*s."""
    r, j = 1, 1
    for k, s in layers:
        r += (k - 1) * j
        j *= s
    return r, j


# ---------- Вопросы 1 и 2 ----------
def theory_check():
    h = conv_out(64, 5, 2, 2)
    print(f"Q1: Conv -> {h}x{h}x16, pool -> {h // 2}x{h // 2}x16, params = {conv_params(3, 16, 5)}")
    print("Q2: receptive field (Conv3,Conv3,Pool2s2,Conv3) =", receptive_field([(3, 1), (3, 1), (2, 2), (3, 1)]))
    z = np.array([1., 2., 0.]); y = 1
    p = np.exp(z - z.max()); p /= p.sum()
    g = p.copy(); g[y] -= 1
    print(f"Q2: softmax = {p.round(4)}, CE = {-np.log(p[y]):.4f}, gradient p-y = {g.round(4)}")


# ---------- Модель ----------
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 8x8x8 -> 4x4x8
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))    # 4x4x16 -> 2x2x16
        self.fc = nn.Linear(16 * 2 * 2, 10)

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))


def manual_table():
    rows, h, c = [], 8, 1
    spec = [("Conv1 3x3, 8, p=1", "conv", 8, 3, 1, 1), ("MaxPool 2x2", "pool", None, 2, 2, 0),
            ("Conv2 3x3, 16, p=1", "conv", 16, 3, 1, 1), ("MaxPool 2x2", "pool", None, 2, 2, 0)]
    for name, kind, cout, k, s, p in spec:
        h2 = conv_out(h, k, s, p)
        if kind == "conv":
            rows.append((name, f"{h}x{h}x{c}", f"{h2}x{h2}x{cout}", conv_params(c, cout, k)))
            c = cout
        else:
            rows.append((name, f"{h}x{h}x{c}", f"{h2}x{h2}x{c}", 0))
        h = h2
    rows.append(("Linear 64->10", f"{h * h * c}", "10", h * h * c * 10 + 10))
    return rows


def stable_softmax_ce(logits, y):
    """NumPy: z - max(z) для устойчивости, затем softmax, mean CE и градиент p - y."""
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    loss = -np.log(p[np.arange(len(y)), y]).mean()
    grad = p.copy(); grad[np.arange(len(y)), y] -= 1.0
    return p, loss, grad


if __name__ == "__main__":
    theory_check()
    d = load_digits()
    X = (d.images / 16.0).astype(np.float32)[:, None]
    y = d.target
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    Xtr_t, Xva_t = torch.tensor(Xtr), torch.tensor(Xva)
    ytr_t, yva_t = torch.tensor(ytr), torch.tensor(yva)
    print(f"\nTrain {len(Xtr)}, Val {len(Xva)}")

    model = Net()
    print("\nСлой                  вход        выход       ручные params | PyTorch params")
    manual_total = 0
    for name, i, o, mp in manual_table():
        manual_total += mp
        print(f"{name:20s}  {i:10s}  {o:10s}  {mp:6d}")
    torch_total = sum(p.numel() for p in model.parameters())
    print(f"Всего: ручной расчёт = {manual_total}, sum(p.numel()) = {torch_total}")
    print("Receptive field модели (Conv3, Pool2, Conv3, Pool2):", receptive_field([(3, 1), (2, 2), (3, 1), (2, 2)]))

    # --- один batch: NumPy vs PyTorch ---
    model.eval()
    xb, yb = Xtr_t[:16], ytr_t[:16]
    logits = model(xb)
    p_np, loss_np, _ = stable_softmax_ce(logits.detach().numpy().astype(np.float64), yb.numpy())
    loss_t = nn.CrossEntropyLoss()(logits, yb)
    print(f"\nBatch(16): CE NumPy = {loss_np:.6f}, PyTorch = {loss_t.item():.6f}, |diff| = {abs(loss_np - loss_t.item()):.2e}")
    z1 = logits[:1].detach().clone().requires_grad_(True)           # один объект
    nn.CrossEntropyLoss()(z1, yb[:1]).backward()
    _, _, g_np = stable_softmax_ce(z1.detach().numpy().astype(np.float64), yb[:1].numpy())
    print("Градиент для одного объекта:\n   p - y (NumPy) =", g_np.round(5), "\n   autograd      =", z1.grad.numpy().round(5),
          f"\n   max|diff| = {np.abs(g_np - z1.grad.numpy()).max():.2e}")
    big = np.array([[1000., 1001., 999.]])
    print("Устойчивость: z=[1000,1001,999] ->", stable_softmax_ce(big, np.array([1]))[0].round(4), "(без вычитания max было бы overflow)")

    # --- обучение ---
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    crit = nn.CrossEntropyLoss()
    hist = {"tl": [], "vl": [], "ta": [], "va": []}
    for ep in range(30):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            opt.zero_grad(); crit(model(Xtr_t[idx]), ytr_t[idx]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            lt, lv = model(Xtr_t), model(Xva_t)
        hist["tl"].append(crit(lt, ytr_t).item()); hist["vl"].append(crit(lv, yva_t).item())
        hist["ta"].append((lt.argmax(1) == ytr_t).float().mean().item()); hist["va"].append((lv.argmax(1) == yva_t).float().mean().item())
        if ep % 5 == 4 or ep == 0:
            print(f"эпоха {ep + 1:2d}: train loss {hist['tl'][-1]:.3f} acc {hist['ta'][-1]:.3f} | val loss {hist['vl'][-1]:.3f} acc {hist['va'][-1]:.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(hist["tl"], label="train"); ax[0].plot(hist["vl"], label="val"); ax[0].set_title("Loss"); ax[0].set_xlabel("эпоха"); ax[0].legend()
    ax[1].plot(hist["ta"], label="train"); ax[1].plot(hist["va"], label="val"); ax[1].set_title("Accuracy"); ax[1].set_xlabel("эпоха"); ax[1].legend()
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "curves.png"), dpi=130); plt.close()

    # --- ошибки ---
    with torch.no_grad():
        pv = torch.softmax(model(Xva_t), 1)
    pred = pv.argmax(1).numpy()
    wrong = np.nonzero(pred != yva)[0]
    print(f"\nОшибок на val: {len(wrong)} из {len(yva)}")
    fig, axs = plt.subplots(1, 5, figsize=(10, 2.4))
    for a, i in zip(axs, wrong[:5]):
        a.imshow(Xva[i, 0], cmap="gray_r"); a.axis("off")
        a.set_title(f"y={yva[i]}, pred={pred[i]}\nconf={pv[i].max():.2f}", fontsize=9)
        print(f"   ошибка: истина {yva[i]}, предсказано {pred[i]}, уверенность {pv[i].max():.2f}, p(истина) = {pv[i, yva[i]]:.2f}")
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "errors.png"), dpi=130)
