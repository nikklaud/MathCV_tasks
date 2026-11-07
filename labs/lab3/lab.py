"""
Измерение расстояния до прямоугольного эталона (карта, листок, коробка)
по одной камере. Метод подобных треугольников:

    F = P * D / W        калибровка: P пикселей при известном расстоянии D
    D = W * F / P        измерение: расстояние по ширине в пикселях

Запуск:
    python distance_rect.py                       камера, значения по умолчанию
    python distance_rect.py --width-cm 5.4        короткая сторона эталона 5,4 см
    python distance_rect.py --camera 1            другая камера
    python distance_rect.py --image photo.jpg     проверка на картинке без камеры

Клавиши (работают на любой раскладке): C или Пробел калибровка, R сброс, Q или Esc выход.
"""
import argparse
import sys
import time
from collections import deque

import cv2
import numpy as np

# Параметры по умолчанию
KNOWN_WIDTH = 15.0       # короткая сторона эталона, см
KNOWN_DISTANCE = 50.0   # расстояние при калибровке, см
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MIN_AREA = 1000         # минимальная площадь контура, пиксели
EPSILON_FACTOR = 0.02   # точность аппроксимации контура
ANGLE_TOLERANCE = 12    # допуск отклонения угла от 90 градусов
SMOOTH_FRAMES = 10      # сколько последних кадров усредняем (медиана)


# ---------- Камера ----------
def open_camera(index):
    """Открывает камеру. На macOS используем AVFoundation, он стабильнее всего."""
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    # При первом запуске macOS спрашивает разрешение, и первые кадры могут быть пустыми.
    # Поэтому ждём до 5 секунд, пока придёт нормальный кадр.
    deadline = time.time() + 5
    while time.time() < deadline:
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return cap
        time.sleep(0.1)
    cap.release()
    return None


def find_camera(preferred):
    """Пробует выбранный индекс, затем остальные от 0 до 4."""
    order = [preferred] + [i for i in range(5) if i != preferred]
    for i in order:
        cap = open_camera(i)
        if cap is not None:
            if i != preferred:
                print(f"Камера {preferred} недоступна, использую камеру {i}.")
            return cap
    return None


# ---------- Геометрия ----------
def is_rectangle(contour):
    """Возвращает 4 вершины, если контур похож на прямоугольник, иначе None."""
    if cv2.contourArea(contour) < MIN_AREA:
        return None
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None
    approx = cv2.approxPolyDP(contour, EPSILON_FACTOR * perimeter, True)
    if len(approx) != 4 or not cv2.isContourConvex(approx):
        return None

    pts = approx.reshape(4, 2).astype(np.float64)
    for i in range(4):
        v1 = pts[(i - 1) % 4] - pts[i]
        v2 = pts[(i + 1) % 4] - pts[i]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return None
        cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        if abs(np.degrees(np.arccos(cos_a)) - 90.0) > ANGLE_TOLERANCE:
            return None
    return approx


def short_side(approx):
    """Короткая сторона в пикселях: среднее двух самых коротких сторон."""
    pts = approx.reshape(4, 2).astype(np.float64)
    sides = sorted(np.linalg.norm(pts[(i + 1) % 4] - pts[i]) for i in range(4))
    return (sides[0] + sides[1]) / 2.0


def detect_rectangles(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)
    edges = cv2.Canny(blurred, 50, 150)
    # Закрытие (расширение и сужение) склеивает разрывы в линиях и не раздувает размер
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    # RETR_LIST, чтобы находить эталон и внутри других объектов
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    found = []
    for c in contours:
        approx = is_rectangle(c)
        if approx is None:
            continue
        pts = approx.reshape(4, 2)
        center = (int(pts[:, 0].mean()), int(pts[:, 1].mean()))
        found.append({
            "contour": approx,
            "width_px": short_side(approx),
            "center": center,
            "bbox": cv2.boundingRect(approx),
            "area": cv2.contourArea(approx),
        })

    # У толстой линии есть внешний и внутренний контур. Оставляем внешний (больший).
    found.sort(key=lambda r: -r["area"])
    unique = []
    for r in found:
        same = any(
            np.hypot(r["center"][0] - u["center"][0], r["center"][1] - u["center"][1]) < 8
            and abs(r["width_px"] - u["width_px"]) < 0.15 * u["width_px"]
            for u in unique
        )
        if not same:
            unique.append(r)
    return unique, edges


def select_target(rectangles, shape):
    """Выбирает прямоугольник, центр которого ближе всего к центру кадра."""
    if not rectangles:
        return None
    cx, cy = shape[1] / 2.0, shape[0] / 2.0
    return min(rectangles, key=lambda r: (r["center"][0] - cx) ** 2 + (r["center"][1] - cy) ** 2)


# ---------- Отрисовка ----------
def put(frame, text, org, color, scale=0.6):
    # Обводка чёрным делает текст читаемым на любом фоне
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def annotate(frame, rectangles, target, width_px, focal, known_width):
    h, w = frame.shape[:2]
    for r in rectangles:
        cv2.drawContours(frame, [r["contour"]], -1, (0, 255, 0), 2)
    cv2.drawMarker(frame, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 20, 1)

    if target is not None and width_px is not None:
        x, y, bw, bh = target["bbox"]
        cv2.drawContours(frame, [target["contour"]], -1, (0, 255, 255), 3)
        put(frame, f"Width: {width_px:.1f} px", (x, max(20, y - 10)), (255, 128, 0))
        if focal is not None:
            dist = known_width * focal / width_px
            put(frame, f"Distance: {dist:.1f} cm", (x, min(h - 10, y + bh + 25)), (0, 0, 255), 0.7)

    put(frame, f"Rectangles: {len(rectangles)}", (10, 30), (0, 255, 0), 0.7)
    status = "Press C or Space to calibrate" if focal is None else f"Focal length: {focal:.1f} px"
    put(frame, status, (10, h - 20), (0, 255, 255), 0.5)


# ---------- Режим по картинке (проверка без камеры) ----------
def run_image(path, known_width):
    frame = cv2.imread(path)
    if frame is None:
        sys.exit(f"Не удалось открыть {path}")
    rects, _ = detect_rectangles(frame)
    target = select_target(rects, frame.shape)
    print(f"Найдено прямоугольников: {len(rects)}")
    for i, r in enumerate(rects):
        print(f"  {i}: центр {r['center']}, короткая сторона {r['width_px']:.1f} px")
    annotate(frame, rects, target, target["width_px"] if target else None, None, known_width)
    out = "result.png"
    cv2.imwrite(out, frame)
    print(f"Результат сохранён в {out}")


# ---------- Основной цикл ----------
def run_camera(args):
    cap = find_camera(args.camera)
    if cap is None:
        print("Не удалось получить кадр с камеры.")
        if sys.platform == "darwin":
            print("Проверь: Системные настройки, Конфиденциальность и безопасность, Камера.")
            print("Включи доступ для приложения, из которого запускаешь код")
            print("(Terminal, iTerm, VS Code, PyCharm), затем полностью перезапусти его.")
            print("Если камеру держит другая программа (Zoom, Teams, Photo Booth), закрой её.")
        return

    print("=" * 50)
    print("Измерение расстояния до прямоугольника")
    print("=" * 50)
    print(f"Эталон: {args.width_cm} см, калибровка на расстоянии {args.distance_cm} см")
    print("C или Пробел: калибровка | R: сброс | Q или Esc: выход")
    print("Положи эталон в центр кадра параллельно камере.")

    focal = None
    history = deque(maxlen=SMOOTH_FRAMES)
    lost = 0
    window = "Rectangle Distance"

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Не удаётся прочитать кадр, завершаю.")
                break

            rects, edges = detect_rectangles(frame)
            target = select_target(rects, frame.shape)

            # Сглаживаем ширину медианой за последние кадры, чтобы цифры не дрожали
            if target is not None:
                history.append(target["width_px"])
                lost = 0
            else:
                lost += 1
                if lost > 15:
                    history.clear()
            width_px = float(np.median(history)) if history else None

            annotate(frame, rects, target, width_px, focal, args.width_cm)
            try:
                cv2.imshow(window, frame)
                cv2.imshow("Canny", edges)
            except cv2.error:
                print("cv2.imshow недоступен. Установлена headless версия OpenCV?")
                print("Выполни: pip uninstall -y opencv-python-headless opencv-python && pip install opencv-python")
                break

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                focal = None
                print("Калибровка сброшена.")
            elif key in (ord("c"), 32):
                if width_px is None:
                    print("Прямоугольник не найден, попробуй ещё раз.")
                    continue
                focal = width_px * args.distance_cm / args.width_cm
                print(f"Калибровка выполнена: ширина {width_px:.2f} px, фокусное расстояние {focal:.2f} px")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Расстояние до прямоугольного эталона по одной камере")
    ap.add_argument("--camera", type=int, default=0, help="индекс камеры (по умолчанию 0)")
    ap.add_argument("--width-cm", type=float, default=KNOWN_WIDTH, help="короткая сторона эталона, см")
    ap.add_argument("--distance-cm", type=float, default=KNOWN_DISTANCE, help="расстояние при калибровке, см")
    ap.add_argument("--image", help="обработать одну картинку вместо камеры")
    args = ap.parse_args()

    if args.image:
        run_image(args.image, args.width_cm)
    else:
        run_camera(args)


if __name__ == "__main__":
    main()