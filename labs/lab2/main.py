import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('png.jpg')

if image is None:
    print("Ошибка")
else:
    width = 512
    aspect_ratio = width / image.shape[1]
    height = int(image.shape[0] * aspect_ratio)
    resized = cv2.resize(image, (width, height))

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    blur_gauss = cv2.GaussianBlur(gray, (5, 5), 0)
    blur_median = cv2.medianBlur(gray, 5)

    edges = cv2.Canny(blur_gauss, 100, 200)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 10]

    contour_image = resized.copy()
    cv2.drawContours(contour_image, filtered_contours, -1, (0, 255, 0), 2)

    cv2.imwrite('contours_result.png', contour_image)
    print("Изображение с контурами сохранено как contours_result.png")

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    plt.title("Исходное изображение")
    plt.axis("off")
    
    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(contour_image, cv2.COLOR_BGR2RGB))
    plt.title(f"Найдено контуров (S > 10): {len(filtered_contours)}")
    plt.axis("off")
    
    plt.show()