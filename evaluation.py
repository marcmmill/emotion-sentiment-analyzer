from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from data_utils import load_dataset
from emoji_utils import preprocess_text
import pickle, os

MAX_LEN = 40
MODEL_DIR = "model"

def evaluate_model(csv_path: str):
    model = load_model(os.path.join(MODEL_DIR, "model.keras"))
    with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "rb") as f:
        tok = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)

    texts, labels = load_dataset(csv_path)
    sequences = tok.texts_to_sequences([preprocess_text(t) for t in texts])
    X = pad_sequences(sequences, maxlen=MAX_LEN, padding="post")
    y_true = le.transform(labels)
    y_pred = np.argmax(model.predict(X), axis=1)

    print(classification_report(y_true, y_pred, target_names=le.classes_))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, xticklabels=le.classes_, yticklabels=le.classes_)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()
