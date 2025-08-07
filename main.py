
#!pip install opencv-python

from google.colab import files
uploaded = files.upload()

import cv2
import numpy as np
from matplotlib import pyplot as plt

# Read uploaded image
image_path = list(uploaded.keys())[0]
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Convert to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

# Invert the grayscale image
inverted = 255 - gray_image

# Apply Gaussian Blur
blurred = cv2.GaussianBlur(inverted, (21, 21), 0)

# Invert the blurred image
inverted_blur = 255 - blurred

# Create the pencil sketch
sketch = cv2.divide(gray_image, inverted_blur, scale=256.0)

# Show original and sketch
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(sketch, cmap='gray')
plt.title("Pencil Sketch")
plt.axis("off")

plt.tight_layout()
plt.show()
