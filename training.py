import os, pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
from model import build_model, LABELS, MAX_LEN
from data_utils import load_dataset
from emoji_utils import preprocess_text

MODEL_DIR = "model"

def train_model(csv_path: str, continue_training: bool = False):
    texts, labels = load_dataset(csv_path)
    le = LabelEncoder()
    tokenizer = Tokenizer(oov_token="<OOV>", filters="")

    if continue_training and os.path.exists(os.path.join(MODEL_DIR, "tokenizer.pkl")):
        with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "rb") as f:
            tokenizer = pickle.load(f)
        with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
            le = pickle.load(f)
    else:
        tokenizer.fit_on_texts(texts)

    seqs = tokenizer.texts_to_sequences([preprocess_text(t) for t in texts])
    X = pad_sequences(seqs, maxlen=MAX_LEN, padding="post") # Fixed length to 40
    y_int = le.fit_transform(labels)
    y_sent = np.eye(len(LABELS))[y_int]

    model = build_model(len(tokenizer.word_index) + 1)

    es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True) # Monitors validation loss, (3 epoch patience)
    model.fit(X, y_sent, epochs=15, validation_split=0.15, batch_size=32, callbacks=[es]) # 15 passes, 32 samples per gradient, 15% validation data

    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(os.path.join(MODEL_DIR, "model.keras"))
    with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "wb") as f:
        pickle.dump(tokenizer, f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)
