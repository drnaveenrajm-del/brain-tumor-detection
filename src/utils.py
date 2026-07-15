import numpy as np
from PIL import Image

def preprocess_image(image: Image.Image, image_size: int):
    image = image.convert("RGB").resize((image_size, image_size))
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)