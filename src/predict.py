import sys
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

from config import MODEL_PATH, IMG_SIZE, CLASS_NAMES
from utils import preprocess_image

if len(sys.argv) < 2:
    raise SystemExit("Usage: python src/predict.py path/to/image.jpg")

model = load_model(MODEL_PATH)
image = Image.open(sys.argv[1])
prediction = model.predict(preprocess_image(image, IMG_SIZE), verbose=0)[0]
index = int(np.argmax(prediction))

print("Prediction:", CLASS_NAMES[index])
print(f"Confidence: {prediction[index]*100:.2f}%")