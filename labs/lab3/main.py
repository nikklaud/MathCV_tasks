import sys
import time
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAD_MODE = "reflect"



def correlate2d(gray, K, mode=PAD_MODE):
    kh, kw = K.shape
    ph, pw = kh // 2, kw // 2
    # Расширяем картинку по краям, чтобы окно у границы не вылезало за массив
    x = np.pad(gray, ((ph, ph), (pw, pw)), mode=mode).astype(float)
    out = np.zeros(gray.shape, dtype=float)
    for i in range(gray.shape[0]):
        for j in range(gray.shape[1]):
            # Вырезаем окно вокруг пикселя, умножаем на ядро и складываем
            roi = x[i:i + kh, j:j + kw]
            out[i, j] = np.sum(roi * K)
    return out


# Separable версия: вместо одного 2D ядра два коротких 1D
def correlate1d_rows(x, k, mode=PAD_MODE):
    # Фильтруем каждую строку одномерным ядром k
    p = len(k) // 2
    xp = np.pad(x, ((0, 0), (p, p)), mode=mode).astype(float)
    out = np.zeros(x.shape, dtype=float)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            out[i, j] = np.dot(xp[i, j:j + len(k)], k)
    return out


def separable_filter(gray, a, b, mode=PAD_MODE):
    # Ядро K = a·bᵀ. Сначала идём по столбцам с вектором a,
    # потом по строкам с вектором b.
    # Столбцы обрабатываем через транспонирование: так не нужна вторая функция.
    tmp = correlate1d_rows(gray.T, a, mode).T
    return correlate1d_rows(tmp, b, mode)


def psnr(ref, img):
    # Чем выше PSNR, тем ближе картинка к оригиналу
    mse = np.mean((ref.astype(float) - img.astype(float)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def timeit(fn, runs=20):
    # Прогоняем функцию несколько раз и берём среднее и разброс, как просят в задании
    t = []
    for _ in range(runs):
        s = time.perf_counter()
        fn()
        t.append((time.perf_counter() - s) * 1000)
    return np.mean(t), np.std(t)


# Вопрос 1: проверяем функцию на матрице из задания
I = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], float)
K1 = np.array([[1, 0, -1]] * 3, float)
# В центре должно получиться минус 6, как и в ручном расчёте
print("Вопрос 1, корреляция в центре:", correlate2d(I, K1, mode="reflect")[1, 1])
print("Совпадает с cv2.filter2D:", cv2.filter2D(I, -1, K1, borderType=cv2.BORDER_REFLECT_101)[1, 1])

# Вопрос 2: сепарабельность и частотная характеристика
G = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], float) / 16
print("rank(G) =", np.linalg.matrix_rank(G))  # единица значит, что ядро раскладывается
g1 = np.array([1, 2, 1]) / 4
print("G == g g^T:", np.allclose(G, np.outer(g1, g1)))  # сам разложенный вариант
h = np.array([0.5, 0.5])
H = lambda w: abs(sum(h[n] * np.exp(-1j * w * n) for n in range(2)))
# На частоте 0 фильтр пропускает всё, на π гасит полностью
print("|H(0)| =", H(0), " |H(pi)| =", round(H(np.pi), 12))

# Задание 3
path = sys.argv[1] if len(sys.argv) > 1 else None
roi = int(sys.argv[2]) if len(sys.argv) > 2 else 64  # размер куска, по умолчанию 64×64
fx = float(sys.argv[3]) if len(sys.argv) > 3 else 0.42  # где вырезать кусок: доля ширины
fy = float(sys.argv[4]) if len(sys.argv) > 4 else 0.22  # и доля высоты (по умолчанию глаз и оправа)
full = None
if path:
    big = cv2.imread(path, cv2.IMREAD_GRAYSCALE)  # твоя фотка сразу в градациях серого
    if big is None:
        sys.exit("Не получилось открыть файл, проверь путь")
    # Исходник огромный (3264×2448), а питоновские циклы медленные, поэтому ужимаем до ширины 512
    scale = 512 / big.shape[1]
    full = cv2.resize(big, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # Вырезаем кусок вокруг выбранной точки, там где есть края и детали
    cy, cx = int(full.shape[0] * fy), int(full.shape[1] * fx)
    img = full[cy - roi // 2:cy + roi // 2, cx - roi // 2:cx + roi // 2]
    cv2.imwrite("lab3_roi.png", img)
else:
    # Если файл не передали, рисуем простую тестовую картинку с плавным узором и квадратом
    yy, xx = np.mgrid[0:64, 0:64]
    img = (128 + 60 * np.sin(xx / 5) * np.cos(yy / 7)
           + 50 * ((xx > 20) & (xx < 44) & (yy > 20) & (yy < 44))).clip(0, 255).astype(np.uint8)

box1 = np.ones(3) / 3
K_box = np.outer(box1, box1)  # box фильтр тоже сепарабельный
K_gau = G

# Шаг 5: 2D и separable должны дать один и тот же результат
r2d = correlate2d(img, K_gau)
rsep = separable_filter(img, g1, g1)
maxdiff = np.max(np.abs(r2d - rsep))
print("max |2D - separable| =", maxdiff)

# Сверяемся с OpenCV. BORDER_REFLECT_101 это то же самое, что reflect в numpy
cv_g = cv2.filter2D(img.astype(float), -1, K_gau, borderType=cv2.BORDER_REFLECT_101)
print("max |own - cv2.filter2D| =", np.max(np.abs(r2d - cv_g)))
cv_gb = cv2.GaussianBlur(img.astype(float), (3, 3), 0, borderType=cv2.BORDER_REFLECT_101)
print("max |own - cv2.GaussianBlur| =", np.max(np.abs(r2d - cv_gb)))

# Шаг 6: замеряем время на 20 запусках
t2d = timeit(lambda: correlate2d(img, K_gau))
tsep = timeit(lambda: separable_filter(img, g1, g1))
tcv = timeit(lambda: cv2.filter2D(img.astype(float), -1, K_gau))
print(f"2D: {t2d[0]:.2f}±{t2d[1]:.2f} ms | separable: {tsep[0]:.2f}±{tsep[1]:.2f} ms | cv2.filter2D: {tcv[0]:.3f} ms")

# Как растёт время с размером картинки (берём твою фотку, ужатую до разных размеров).
# Здесь только 5 запусков, иначе на больших размерах питоновские циклы будут считаться долго.
if full is not None:
    print("Размер | 2D, ms | separable, ms | cv2.filter2D, ms | ускорение 2D/sep")
    for s in (64, 128, 256):
        small = cv2.resize(full, (s, s), interpolation=cv2.INTER_AREA)
        a = timeit(lambda: correlate2d(small, K_gau), runs=5)[0]
        b = timeit(lambda: separable_filter(small, g1, g1), runs=5)[0]
        c = timeit(lambda: cv2.filter2D(small.astype(float), -1, K_gau), runs=5)[0]
        print(f"{s}x{s} | {a:.1f} | {b:.1f} | {c:.3f} | {a / b:.2f}x")

# Шаг 7: портим картинку гауссовым шумом и смотрим, какой фильтр лучше чистит
rng = np.random.default_rng(0)  # фиксируем seed, чтобы результат повторялся
noisy = np.clip(img + rng.normal(0, 20, img.shape), 0, 255)
box = correlate2d(noisy, K_box)
gau = correlate2d(noisy, K_gau)
med = cv2.medianBlur(noisy.astype(np.uint8), 3)
print("PSNR noisy :", round(psnr(img, noisy), 2))
print("PSNR box   :", round(psnr(img, box), 2))
print("PSNR gauss :", round(psnr(img, gau), 2))
print("PSNR median:", round(psnr(img, med), 2))
print("PSNR 2D vs separable (vs original):", round(psnr(img, r2d), 2), round(psnr(img, rsep), 2))

# Шаги 8 и 9: спектры. fftshift переносит низкие частоты в центр,
# log1p нужен, иначе яркий центр задавит всё остальное
spec = lambda a: np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(a))))
fig, ax = plt.subplots(2, 3, figsize=(11, 7))
for a, im, t in zip(ax[0], [img, noisy, gau], ["Исходное", "С шумом", "Gaussian"]):
    a.imshow(im, cmap="gray"); a.set_title(t); a.axis("off")
for a, im, t in zip(ax[1], [img, noisy, gau], ["FFT исходного", "FFT с шумом", "FFT сглаженного"]):
    a.imshow(spec(im), cmap="magma"); a.set_title(t); a.axis("off")
plt.tight_layout()
plt.savefig("lab3_fft.png", dpi=130)
print("saved lab3_fft.png")


# Весь снимок целиком (ужатый до 512 px по ширине): оригинал, шум и три фильтра
if full is not None:
    t0 = time.perf_counter()
    f_noisy = np.clip(full + rng.normal(0, 20, full.shape), 0, 255)
    f_gau = separable_filter(f_noisy, g1, g1)  # собственная separable версия на всём кадре
    f_box = cv2.blur(f_noisy, (3, 3), borderType=cv2.BORDER_REFLECT_101)
    f_med = cv2.medianBlur(f_noisy.astype(np.uint8), 3)
    print(f"Весь кадр {full.shape[1]}x{full.shape[0]}: separable отработал за {time.perf_counter() - t0:.1f} s")
    print("PSNR всего кадра: шум", round(psnr(full, f_noisy), 2), "| box", round(psnr(full, f_box), 2),
          "| gauss", round(psnr(full, f_gau), 2), "| median", round(psnr(full, f_med), 2))
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    for a, im, t in zip(ax.ravel(), [full, f_noisy, f_gau, f_box, f_med, spec(f_gau)],
                        ["Оригинал", "С шумом", "Gaussian", "Box", "Median", "FFT после Gaussian"]):
        a.imshow(im, cmap="gray" if t != "FFT после Gaussian" else "magma"); a.set_title(t); a.axis("off")
    plt.tight_layout()
    plt.savefig("lab3_photo.png", dpi=110)