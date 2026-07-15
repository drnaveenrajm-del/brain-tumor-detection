import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import TEST_DIR, MODEL_PATH, OUTPUT_DIR, IMG_SIZE, BATCH_SIZE

if not MODEL_PATH.exists():
    raise FileNotFoundError("Train the model first.")
if not TEST_DIR.exists():
    raise FileNotFoundError(f"Testing dataset not found: {TEST_DIR}")

OUTPUT_DIR.mkdir(exist_ok=True)

test_data = ImageDataGenerator(rescale=1./255).flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

model = load_model(MODEL_PATH)
loss, accuracy = model.evaluate(test_data)
predictions = model.predict(test_data)
y_pred = np.argmax(predictions, axis=1)
y_true = test_data.classes
labels = list(test_data.class_indices.keys())

print(f"Accuracy: {accuracy*100:.2f}%")
print(classification_report(y_true, y_pred, target_names=labels))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png")