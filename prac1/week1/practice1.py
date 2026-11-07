from pathlib import Path

import numpy as np

OUT = Path("output/")
OUT.mkdir(exist_ok=True)

height, widht = 240, 320
image = np.full((height,widht,3), 230, dtype=np.uint8)

print("shape" , image.shape);
print("shape" , image.ndim);
print("shape" , image.size);
print("shape" , image.dtype);
print("shape" , image.nbytes)

bytes_per_element = image.dtype.itemsize
manual_nbytes = height * widht * 3 * bytes_per_element
print("manual_nbytes", manual_nbytes)

#widht не является первой характеристикой из за формата хранения numpy где идет [height, widht, channel]
image[20:100, 30:140] = (30,50,220)
image[120:220, 180:300] = (220, 120, 30)

image[40,50] = (255,255,255)

print(image[40,50])

roi = image[20:100, 30:140].copy()
print(roi.shape)

roi[:,:,0] = 255

print("blue chanel in roi", roi[0,0,0])
print("blue chanel in image", image[20,30,0])

gradient = np.tile(np.arange(256, dtype=np.uint8), (128, 1))
negative = 255 - gradient
binary = np.where(gradient >= 128, 255, 0).astype(np.uint8)
white_pixels = np.count_nonzero(binary == 255)
print("Count of white pixels", white_pixels)
result = np.vstack((gradient, negative, binary))

output_path = OUT / "gradient_negative_binary.npy"
np.save(output_path, result)

print("Shape", result.shape)
print("File path", output_path)
