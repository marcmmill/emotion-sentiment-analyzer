from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import pickle, os
from emoji_utils import preprocess_text

MAX_LEN = 40
MODEL_DIR = "model"

# Global cache (Once in memory)
_MODEL_CACHE = {}

def _load_artifacts(force_reload=False):
    if force_reload or not _MODEL_CACHE:
        _MODEL_CACHE["model"] = load_model(os.path.join(MODEL_DIR, "model.keras"))
        with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "rb") as f:
            _MODEL_CACHE["tok"] = pickle.load(f)
        with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
            _MODEL_CACHE["le"] = pickle.load(f)
    return _MODEL_CACHE["model"], _MODEL_CACHE["tok"], _MODEL_CACHE["le"]

def reload_model():
    _load_artifacts(force_reload=True) # Needed after retrain/new model train
    print("Model reloaded successfully.")

def predict_sentence(sentence: str):
    model, tok, le = _load_artifacts()

    proc = preprocess_text(sentence)
    seq = tok.texts_to_sequences([proc])
    pad = pad_sequences(seq, maxlen=MAX_LEN, padding="post")
    sent_probs = model.predict(pad, verbose=0)[0]

    predicted_index = np.argmax(sent_probs) # argmax of softmax into human label
    predicted_label = le.inverse_transform([predicted_index])[0]
    confidence = sent_probs[predicted_index]

    print(f"Sentence: {sentence}")
    print(f"Predicted sentiment: {predicted_label} (p={confidence:.2f})")
