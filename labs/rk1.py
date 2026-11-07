from PIL import Image, ImageOps
import numpy as np

image = Image.open("image.png")
if image is None: 
    print("Ошибка загрузки изображения")
else:
    gray = ImageOps.grayscale(image)
    pixels = np.array(gray)

    print("Средняя яркость:", pixels.mean())
    print("Минимальная яркость:", pixels.min())
    print("Максимальная яркость:", pixels.max())