from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "dataset" / "Training"
TEST_DIR = BASE_DIR / "dataset" / "Testing"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "brain_tumor_model.keras"
OUTPUT_DIR = BASE_DIR / "outputs"

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]