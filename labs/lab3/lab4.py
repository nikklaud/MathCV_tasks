# -*- coding: utf-8 -*-
"""Лабораторная работа №4. Градиент, Canny и морфология."""
import json
import math
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMG_PATH = "photo.jpg"
OUT = "fig/"
res = {}

# ---------- Задания 1 и 2 (проверка расчётом) ----------
gx, gy = 160, 80
res["q1_mag"] = math.hypot(gx, gy)
res["q1_ang"] = math.degrees(math.atan2(gy, gx))

# I = 3x^2 + 2xy + 4y^2 ; Ix = 6x+2y ; Iy = 2x+8y ; Ixx=6 ; Iyy=8
x0, y0 = 1.0, 2.0
res["q2_Ix"] = 6 * x0 + 2 * y0
res["q2_Iy"] = 2 * x0 + 8 * y0
res["q2_lap"] = 6 + 8

# ---------- 1. Загрузка, grayscale float ----------
bgr = cv2.imread(IMG_PATH)
bgr = cv2.resize(bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
gray_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
gray = gray_u8.astype(float)
H, W = gray.shape
res["size"] = [W, H]

# ---------- 2. Центральные разности ----------
Ix = np.zeros_like(gray, dtype=float)
Iy = np.zeros_like(gray, dtype=float)
Ix[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) / 2.0
Iy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) / 2.0

# ---------- 3. Модуль и направление ----------
mag = np.hypot(Ix, Iy)
ang = np.arctan2(Iy, Ix)
res["mag_max"] = float(mag.max())
res["mag_mean"] = float(mag.mean())

# ---------- 4. Сравнение с cv2.Sobel (внутренняя область) ----------
sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3) / 8.0   # нормировка ядра Собеля
sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3) / 8.0
s_mag = np.hypot(sx, sy)
inner = (slice(1, -1), slice(1, -1))
# Sobel 3x3 = 8 * (центральная разность, сглаженная по соседним строкам),
# поэтому деление на 8 приводит его к масштабу нашего Ix.
sx_c, sy_c = sx, sy
res["sobel_mae_x"] = float(np.mean(np.abs(Ix[inner] - sx_c[inner])))
res["sobel_mae_y"] = float(np.mean(np.abs(Iy[inner] - sy_c[inner])))
res["sobel_corr_x"] = float(np.corrcoef(Ix[inner].ravel(), sx_c[inner].ravel())[0, 1])
res["sobel_corr_y"] = float(np.corrcoef(Iy[inner].ravel(), sy_c[inner].ravel())[0, 1])
res["sobel_corr_mag"] = float(np.corrcoef(mag[inner].ravel(), s_mag[inner].ravel())[0, 1])
# Точная проверка: ядро [-1,0,1]/2 через filter2D должно совпасть с нашим кодом
kx = np.array([[-0.5, 0, 0.5]])
ref_x = cv2.filter2D(gray, cv2.CV_64F, kx, borderType=cv2.BORDER_REFLECT)
ref_y = cv2.filter2D(gray, cv2.CV_64F, kx.T, borderType=cv2.BORDER_REFLECT)
res["filter2d_maxdiff_x"] = float(np.max(np.abs(Ix[inner] - ref_x[inner])))
res["filter2d_maxdiff_y"] = float(np.max(np.abs(Iy[inner] - ref_y[inner])))

# ---------- 5-6. Canny: 4 пары порогов ----------
blur = cv2.GaussianBlur(gray_u8, (5, 5), 1.4)
pairs = [(20, 60), (50, 150), (100, 200), (150, 250)]
canny_res = []
edges_list = []
for lo, hi in pairs:
    e = cv2.Canny(blur, lo, hi)
    n_edge = int(np.count_nonzero(e))
    n_comp = cv2.connectedComponents((e > 0).astype(np.uint8), connectivity=8)[0] - 1
    canny_res.append({"low": lo, "high": hi,
                      "edge_pct": round(100.0 * n_edge / e.size, 2),
                      "components": int(n_comp), "edge_px": n_edge})
    edges_list.append(e)
res["canny"] = canny_res

# ---------- 7. Бинарная маска с шумом ----------
_, mask = cv2.threshold(blur, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
mask = mask.astype(np.uint8)
rng = np.random.default_rng(42)
noise = (rng.random(mask.shape) < 0.01).astype(np.uint8)   # 1% «соль»
# делаем шум немного крупнее: одиночные точки и пары пикселей
noise = np.maximum(noise, np.roll(noise, 1, axis=1) * (rng.random(mask.shape) < 0.3))
mask_noisy = np.maximum(mask, noise)

# ---------- 8. Собственная эрозия 3x3 ----------
def my_erode(img):
    """Выход = 1, только если все 9 пикселей окна 3x3 равны 1.
    За границей считаем 1 (так же делает cv2.erode по умолчанию)."""
    p = np.pad(img, 1, mode="constant", constant_values=1)
    out = np.ones_like(img)
    for dy in range(3):
        for dx in range(3):
            out &= p[dy:dy + img.shape[0], dx:dx + img.shape[1]]
    return out

er_my = my_erode(mask_noisy)
# ---------- 9. Сравнение с cv2.erode через XOR ----------
er_cv = cv2.erode(mask_noisy, np.ones((3, 3), np.uint8))
xor = np.bitwise_xor(er_my, er_cv)
res["erode_xor_diff"] = int(xor.sum())

def comps(m):
    return int(cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1)

res["mask"] = {
    "clean_fg_pct": round(100 * mask.mean(), 2),
    "noisy_fg_pct": round(100 * mask_noisy.mean(), 2),
    "eroded_fg_pct": round(100 * er_my.mean(), 2),
    "clean_comp": comps(mask),
    "noisy_comp": comps(mask_noisy),
    "eroded_comp": comps(er_my),
}
# Дилатация после эрозии (открытие) — вернуть размер крупных объектов
opened = cv2.dilate(er_my, np.ones((3, 3), np.uint8))
res["mask"]["opened_fg_pct"] = round(100 * opened.mean(), 2)
res["mask"]["opened_comp"] = comps(opened)

# ---------- Контрольный вопрос про atan2 ----------
res["atan_demo"] = {
    "arctan(Gy/Gx), Gx=-160,Gy=80": math.degrees(math.atan(80 / -160)),
    "atan2(80,-160)": math.degrees(math.atan2(80, -160)),
}

# ---------- Рисунки ----------
plt.rcParams["font.size"] = 10
def save(name):
    plt.tight_layout(); plt.savefig(OUT + name, dpi=130); plt.close()

plt.figure(figsize=(6, 4.6)); plt.imshow(rgb); plt.axis("off"); save("orig.png")

fig, ax = plt.subplots(2, 2, figsize=(10, 7.6))
ax[0, 0].imshow(Ix, cmap="gray"); ax[0, 0].set_title("Ix (по x)")
ax[0, 1].imshow(Iy, cmap="gray"); ax[0, 1].set_title("Iy (по y)")
ax[1, 0].imshow(mag, cmap="gray"); ax[1, 0].set_title("Модуль градиента |∇I|")
im = ax[1, 1].imshow(ang, cmap="hsv"); ax[1, 1].set_title("Направление θ, рад")
plt.colorbar(im, ax=ax[1, 1], fraction=0.046)
for a in ax.ravel(): a.axis("off")
save("gradient.png")

fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
ax[0].imshow(mag[1:-1, 1:-1], cmap="gray"); ax[0].set_title("Свой |∇I|")
ax[1].imshow(s_mag[1:-1, 1:-1], cmap="gray"); ax[1].set_title("cv2.Sobel |∇I|")
d = np.abs(mag - s_mag)[1:-1, 1:-1]
ax[2].imshow(d, cmap="inferno"); ax[2].set_title("Модуль разности")
for a in ax: a.axis("off")
save("sobel_cmp.png")

fig, ax = plt.subplots(2, 2, figsize=(10, 7.6))
for a, e, r in zip(ax.ravel(), edges_list, canny_res):
    a.imshow(e, cmap="gray")
    a.set_title(f"Canny {r['low']}/{r['high']}: {r['edge_pct']}%, комп. {r['components']}")
    a.axis("off")
save("canny.png")

fig, ax = plt.subplots(2, 2, figsize=(10, 7.6))
ax[0, 0].imshow(mask, cmap="gray"); ax[0, 0].set_title("Маска (Otsu)")
ax[0, 1].imshow(mask_noisy, cmap="gray"); ax[0, 1].set_title("Маска + шум")
ax[1, 0].imshow(er_my, cmap="gray"); ax[1, 0].set_title("Своя эрозия 3×3")
ax[1, 1].imshow(opened, cmap="gray"); ax[1, 1].set_title("Эрозия + дилатация")
for a in ax.ravel(): a.axis("off")
save("morph.png")

# Крупный фрагмент для наглядности шума и эрозии
y0_, x0_, s = 600, 900, 120
fig, ax = plt.subplots(1, 2, figsize=(8, 4))
ax[0].imshow(mask_noisy[y0_:y0_ + s, x0_:x0_ + s], cmap="gray", interpolation="nearest")
ax[0].set_title("До эрозии (фрагмент)")
ax[1].imshow(er_my[y0_:y0_ + s, x0_:x0_ + s], cmap="gray", interpolation="nearest")
ax[1].set_title("После эрозии (фрагмент)")
for a in ax: a.axis("off")
save("zoom.png")

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print(json.dumps(res, ensure_ascii=False, indent=2))
