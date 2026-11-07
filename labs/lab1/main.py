import cv2
import matplotlib.pyplot as plt

image = cv2.imread("example.jpg")

if image is None:
    print("Ошибка: изображение не найдено.")
else:
    cv2.imshow("Оригинал", image)
    cv2.waitKey(0)

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    cv2.imshow("Оттенки серого", gray_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(image_rgb)
    plt.title("Изображение через Matplotlib")
    plt.axis("off")
    plt.show()