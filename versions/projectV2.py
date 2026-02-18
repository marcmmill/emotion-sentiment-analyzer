import logging
import os
import pickle
import random
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (Bidirectional, Dense, Dropout, Embedding,
                                     Input, LSTM)
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.regularizers import l2

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------------------------------------------------------
# Silence TensorFlow logging for cleaner CLI
# -----------------------------------------------------------------------------
logging.getLogger("tensorflow").setLevel(logging.ERROR)

# ----------------------------- CONFIG ----------------------------------------
EMBED_DIM = 128
MAX_LEN = 40
OOV_TOKEN = "<OOV>"
LABELS = ["positive", "neutral", "negative", "sarcasm"]
MODEL_DIR = "model"  # fixed path for saved artifacts

# --------------------------- EMOJI SUPPORT -----------------------------------
try:
    import emoji  # optional dependency
    EMOJI_SET = set(emoji.EMOJI_DATA.keys())
except Exception:
    # Fallback to broad Unicode emoji range if package missing or fails
    EMOJI_SET = {chr(cp) for cp in range(0x1F300, 0x1FAFF)}


def extract_emojis(text: str) -> str:
    """Return a string of all emojis in *text*."""
    return "".join(ch for ch in text if ch in EMOJI_SET)


def preprocess_text(text: str) -> str:
    """Lowercase and add spaces around emojis so tokenizer keeps them."""
    for e in extract_emojis(text):
        text = text.replace(e, f" {e} ")
    return text.lower().strip()

# ------------------------ TEMPLATE GENERATION --------------------------------

def _build_templates() -> Tuple[dict, dict, dict]:
    """Return (base_templates, sarcasm_templates, emoji_map)."""

    base_templates = {
        "positive": [
            "I love this {emoji}", "This is awesome {emoji}", "So happy {emoji}",
            "Absolutely love it", "Best day ever", "This rules {emoji}", "Feeling great", "That was amazing",
            "Perfect result", "Nice work {emoji}", "It worked!", "Totally nailed it",
            "This is what I needed", "Well done", "So proud of this", "Exactly what I hoped for",
            "Couldn't be better", "We did it", "This is lovely", "Pure joy {emoji}",
            "It's finally working", "Yesss! {emoji}", "This update rocks", "Loving this so far"
        ],
        "neutral": [
            "It works as expected {emoji}",
            "Nothing special here {emoji}",
            "It's fine {emoji}",
            "Just another day {emoji}",
            "At the office {emoji}",
            "On my way home {emoji}",
            "I have a meeting at five {emoji}",
            "The sky is blue {emoji}",
            "Reading a book {emoji}",
            "Waiting for the bus {emoji}",
            "Cooking dinner {emoji}",
            "Walking the dog {emoji}",
            "Doing some chores {emoji}",
            "Watering the plants {emoji}",
            "Writing notes {emoji}",
            "Checking email {emoji}",
            "Listening to music {emoji}",
            "Scrolling online {emoji}",
            "No big plans {emoji}",
            "Daily routine {emoji}",
            "Working on homework {emoji}",
            "Taking a break {emoji}",
            "Getting groceries {emoji}",
            "Laundry day {emoji}",
            "Regular Tuesday {emoji}",
            "Desk is messy {emoji}",
            "Weather is mild {emoji}",
            "Average score {emoji}",
            "Laptop update complete {emoji}",
            "Nothing to report {emoji}",
        ],
        "negative": [
            "I hate this {emoji}",
            "This is terrible {emoji}",
            "So disappointed {emoji}",
            "Worst day ever {emoji}",
            "I'm really upset {emoji}",
            "Feeling miserable {emoji}",
            "Absolutely horrible {emoji}",
            "This sucks {emoji}",
            "Can't stand this {emoji}",
            "Everything went wrong {emoji}",
            "Total disaster {emoji}",
            "Heartbroken right now {emoji}",
            "Frustrated beyond words {emoji}",
            "Such a bad experience {emoji}",
            "Utterly disappointed {emoji}",
            "Not my day {emoji}",
            "Completely ruined {emoji}",
            "Feeling awful {emoji}",
            "This is unbearable {emoji}",
            "Crying over this {emoji}",
            "Painful to watch {emoji}",
            "Absolutely devastated {emoji}",
            "Lost all hope {emoji}",
            "Worst outcome ever {emoji}",
            "Can't believe this {emoji}",
            "My day is ruined {emoji}",
            "I'm so mad {emoji}",
            "Nothing but problems {emoji}",
            "Such a nightmare {emoji}",
            "Regret everything {emoji}",
            "Are you stupid {emoji}",
            "Are you blind {emoji}",
            "What's wrong with you {emoji}",
            "How clueless can you be {emoji}",
            "Do you even care {emoji}",
            "Seriously, are you kidding me {emoji}",
            "Why are you like this {emoji}",
            "Are you out of your mind {emoji}",
            "Is this a joke {emoji}",
            "Can you do anything right {emoji}",
        ],
    }

    sarcasm_templates = {
        "sarcasm": [
            "Oh great {emoji}", "Just what I needed {emoji}", "Perfect timing as always",
            "Brilliant move", "Love it when this happens", "Sure, that's gonna help",
            "Yeah, right", "Classic genius moment", "Awesome, totally expected that",
            "Thanks a lot", "Couldn’t ask for anything worse", "Wow amazing job",
            "This is exactly what I didn’t want", "You really nailed it", "I’m so thrilled... not",
            "Nothing says success like this", "Another perfect day", "What a fantastic fail",
            "Spectacular disaster", "Cool, it broke again", "Nice job breaking it",
            "Love waking up to problems", "Great, more bugs", "Fantastic surprise",
            "Incredible outcome... really", "Wonderful, now it’s worse"
        ]
    }

    emoji_map = {
        "positive": ["😀", "😄", "😊", "😍", "🥳", "🤗", "👍", "🎉", "❤️", "😁"],
        "neutral": ["😐", "🤔", "😑", "🤷", "😶", "📄", "📚", "🕒", "🚌", "☕"],
        "negative": ["😢", "😞", "😡", "😭", "😠", "👎", "😖", "💔", "😫", "🤬"],
        "sarcasm": ["🙄", "😏", "🤦", "😒", "😬", "😹", "😜", "😑", "🤷", "😕"],
    }
    return base_templates, sarcasm_templates, emoji_map


def _ensure_csv(name: str) -> str:
    """Append .csv extension if missing."""
    return name if name.lower().endswith(".csv") else f"{name}.csv"


def generate_sample_dataset(base_name: str, n_samples: int = 1500, emoji_prob: float = 0.7):
    """
    Generate synthetic dataset and split into train/val.
    *base_name* is the base filename without .csv.
    """
    base_name = base_name.replace(".csv", "")
    random.seed(42)
    base, sarcasm_t, emoji_map = _build_templates()

    # Merge sarcasm into base as its own sentiment class
    base["sarcasm"] = sarcasm_t["sarcasm"]
    emoji_map["sarcasm"] = emoji_map["neutral"]

    def maybe_add_emoji(template: str, emo_list: List[str]) -> str:
        if random.random() < emoji_prob:
            return template.format(emoji=random.choice(emo_list))
        return template.replace(" {emoji}", "").replace("{emoji}", "").strip()

    rows: List[Tuple[str, str]] = []
    per_class = n_samples // len(base)  # Equal samples per class

    for label in base:
        templates = base[label]
        for _ in range(per_class):
            template = random.choice(templates)
            sentence = maybe_add_emoji(template, emoji_map[label])
            rows.append((sentence, label))

    # Shuffle and split
    random.shuffle(rows)
    split_idx = int(0.85 * len(rows))
    train_rows = rows[:split_idx]
    val_rows = rows[split_idx:]

    pd.DataFrame(train_rows, columns=["text", "label"]).to_csv(f"{base_name}_train.csv", index=False)
    pd.DataFrame(val_rows, columns=["text", "label"]).to_csv(f"{base_name}_val.csv", index=False)

    print(f"Generated {len(train_rows)} training rows -> {base_name}_train.csv")
    print(f"Generated {len(val_rows)} validation rows -> {base_name}_val.csv")



# --------------------------- DATA LOADING ---------------------------

def load_dataset(csv_path: str):
    csv_path = _ensure_csv(csv_path)
    if not Path(csv_path).is_file():
        raise FileNotFoundError(f"CSV '{csv_path}' not found.")
    df = pd.read_csv(csv_path)
    df.dropna(inplace=True)
    texts = df["text"].astype(str).apply(preprocess_text).tolist()
    labels = df["label"].astype(str).tolist()
    return texts, labels


# --------------------------- MODEL ---------------------------------

def build_model(vocab_size: int):
    inp = Input(shape=(MAX_LEN,))
    x = Embedding(vocab_size, 128, mask_zero=True)(inp)
    x = Bidirectional(LSTM(64, return_sequences=False))(x)
    x = Dropout(0.5)(x)
    out = Dense(len(LABELS), activation="softmax", name="sentiment")(x)

    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model

# --------------------------- TRAINING -------------------------------

def train_model(csv_path: str, continue_training: bool = False):
    """Train model from CSV using 4 sentiment classes (incl. sarcasm)."""
    texts, labels = load_dataset(csv_path)

    # Encode labels
    le = LabelEncoder()
    if continue_training and Path(os.path.join(MODEL_DIR, "label_encoder.pkl")).is_file():
        with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
            le = pickle.load(f)
    y_int = le.fit_transform(labels)
    y_sent = np.eye(len(LABELS))[y_int]

    # Tokenizer
    tokenizer = Tokenizer(oov_token=OOV_TOKEN, filters="")
    tok_path = os.path.join(MODEL_DIR, "tokenizer.pkl")

    if continue_training and Path(tok_path).is_file():
        with open(tok_path, "rb") as f:
            tokenizer = pickle.load(f)
    else:
        tokenizer.fit_on_texts(texts)

    seqs = tokenizer.texts_to_sequences([preprocess_text(t) for t in texts])
    X = pad_sequences(seqs, maxlen=MAX_LEN, padding="post")

    # Look for paired validation file
    val_path = csv_path.replace("_train.csv", "_val.csv")
    if csv_path.endswith("_train.csv") and Path(val_path).exists():
        print(f"Found validation file: {val_path}")
        val_texts, val_labels = load_dataset(val_path)
        seqs_val = tokenizer.texts_to_sequences([preprocess_text(t) for t in val_texts])
        X_val = pad_sequences(seqs_val, maxlen=MAX_LEN, padding="post")
        y_val_int = le.transform(val_labels)
        y_sent_val = np.eye(len(LABELS))[y_val_int]
        X_train, y_sent_train = X, y_sent
    else:
        # fallback to 85/15 split
        try:
            X_train, X_val, y_sent_train, y_sent_val = train_test_split(
                X, y_sent, test_size=0.15, random_state=42,
                stratify=y_int if len(set(y_int)) > 1 else None,
            )
        except ValueError:
            X_train, X_val, y_sent_train, y_sent_val = train_test_split(
                X, y_sent, test_size=0.15, random_state=42, stratify=None
            )

    # Build or load model
    if continue_training and Path(os.path.join(MODEL_DIR, "model.h5")).is_file():
        model = load_model(os.path.join(MODEL_DIR, "model.h5"))
    else:
        model = build_model(len(tokenizer.word_index) + 1)

    # Train model
    es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    history = model.fit(
        X_train,
        y_sent_train,
        validation_data=(X_val, y_sent_val),
        epochs=15,
        batch_size=32,
        callbacks=[es],
    )

    # Save artifacts
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(os.path.join(MODEL_DIR, "model.h5"))
    with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "wb") as f:
        pickle.dump(tokenizer, f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)
    print("Model and artifacts saved to", MODEL_DIR)

    # === Plot training history ===
    def plot_training_history(history):
        plt.figure(figsize=(12, 5))

        # Accuracy
        plt.subplot(1, 2, 1)
        plt.plot(history.history["accuracy"], label="Train Acc")
        plt.plot(history.history["val_accuracy"], label="Val Acc")
        plt.title("Model Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True)

        # Loss
        plt.subplot(1, 2, 2)
        plt.plot(history.history["loss"], label="Train Loss")
        plt.plot(history.history["val_loss"], label="Val Loss")
        plt.title("Model Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.show()

    plot_training_history(history)



# --------------------------- TRAINING -----------------------------
def evaluate_model(csv_path: str):
    """Evaluate model using macro F1-score and confusion matrix."""
    csv_path = _ensure_csv(csv_path)
    if not Path(csv_path).is_file():
        print(f"CSV file '{csv_path}' not found.")
        return

    print("Loading model and tokenizer...")
    model, tok, le = _load_artifacts()

    texts, labels = load_dataset(csv_path)
    sequences = tok.texts_to_sequences([preprocess_text(t) for t in texts])
    X = pad_sequences(sequences, maxlen=MAX_LEN, padding="post")
    y_true = le.transform(labels)

    print("Generating predictions...")
    y_pred_probs = model.predict(X, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\n--- Sentiment Classification Report ---")
    print(classification_report(y_true, y_pred, target_names=le.classes_, digits=3))

    print("\n--- Confusion Matrix ---")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)

    acc = accuracy_score(y_true, y_pred)
    print(f"\nOverall Accuracy: {acc:.3f}")

    # Plot confusion matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_,
                yticklabels=le.classes_)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix - Sentiment")
    plt.tight_layout()
    plt.show()




# --------------------------- PREDICTION -----------------------------
_MODEL_CACHE = {}

def _load_artifacts():
    if not _MODEL_CACHE:
        _MODEL_CACHE["model"] = load_model(os.path.join(MODEL_DIR, "model.h5"))
        with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "rb") as f:
            _MODEL_CACHE["tok"] = pickle.load(f)
        with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
            _MODEL_CACHE["le"] = pickle.load(f)
    return _MODEL_CACHE["model"], _MODEL_CACHE["tok"], _MODEL_CACHE["le"]


def predict_sentence(sentence: str):
    model, tok, le = _load_artifacts()
    proc = preprocess_text(sentence)
    seq = tok.texts_to_sequences([proc])
    pad = pad_sequences(seq, maxlen=MAX_LEN, padding="post")
    sent_probs = model.predict(pad, verbose=0)[0]

    predicted_index = np.argmax(sent_probs)
    predicted_label = le.inverse_transform([predicted_index])[0]
    confidence = sent_probs[predicted_index]

    print(f"Sentence: {sentence}")
    print(f"Predicted sentiment: {predicted_label} (p={confidence:.2f})")


# --------------------------- CLI HELPERS ---------------------------

def safe_int(prompt: str, default: int) -> int:
    val = input(prompt).strip()
    if not val:
        return default
    try:
        return int(val)
    except ValueError:
        print("Invalid number; using default.")
        return default

# --------------------------- CLI MENU -----------------------------
def menu() -> None:
    while True:
        print("\n=== Emoji Sentiment & Sarcasm Analyzer ===")
        print("1. Generate sample dataset")
        print("2. Train model from CSV")
        print("3. Predict / Collect sentences")
        print("4. Evaluate model from CSV")
        print("5. Exit")

        choice = input("Select an option: ").strip()

        # ---------- OPTION 1: Generate CSV ----------
        if choice == "1":
            base = input("Base filename (e.g., 'dataset'): ").strip() or "dataset"
            n = safe_int("Number of total samples (default 1500): ", 1500)
            try:
                generate_sample_dataset(base, n_samples=n)
            except Exception as e:
                print("Error generating dataset:", e)

        # ---------- OPTION 2: Train ----------
        elif choice == "2":
            csv_files = list(Path(".").glob("*.csv"))
            if not csv_files:
                print("No CSV files found in the current directory.")
            else:
                print("Available CSV files:")
                for i, f in enumerate(csv_files, start=1):
                    print(f"{i}. {f.name}")
                selection = safe_int("Select a file by number (default 1): ", 1)
                if selection < 1 or selection > len(csv_files):
                    print("Invalid selection, defaulting to first file.")
                    selection = 1
                csv_path = csv_files[selection - 1].as_posix()
                mode = input("(F)resh training or (C)ontinue? [F/C]: ").strip().lower()
                try:
                    train_model(csv_path, continue_training=(mode == "c"))
                except Exception as e:
                    print("Training failed:", e)

        # ---------- OPTION 3: Predict / Collect ----------
        elif choice == "3":
            print("\n-- Prediction Mode --")
            print("1. Normal prediction")
            print("2. Collect labelled sentences for new CSV")
            sub = input("Select 1 or 2: ").strip()

            # ----- 3.1 Normal prediction -----
            if sub == "1":
                while True:
                    sent = input("Sentence (blank or '5' to menu): ").strip()
                    if not sent or sent == "5":
                        break
                    try:
                        predict_sentence(sent)
                    except Exception as e:
                        print("Prediction error:", e)

            # ----- 3.2 Data‑collection mode -----
            elif sub == "2":
                target_csv = _ensure_csv(
                    input("CSV to append/save (default user_data.csv): ").strip() or "user_data.csv"
                )
                print("Enter sentences (blank to stop). Label: 1=positive, 2=neutral, 3=negative, 4=sarcasm")
                while True:
                    sent = input("Sentence: ").strip()
                    if not sent:
                        break
                    label_code = input("Label (1=positive, 2=neutral, 3=negative, 4=sarcasm): ").strip()
                    if label_code not in {"1", "2", "3", "4"}:
                        print("Invalid label; skipping.")
                        continue
                    label = LABELS[int(label_code) - 1]
                    pd.DataFrame([[sent, label]], columns=["text", "label"]).to_csv(
                        target_csv,
                        mode="a",
                        index=False,
                        header=not Path(target_csv).is_file(),
                    )
                    print("Saved.")
            else:
                print("Invalid sub‑option.")

        # ---------- OPTION 4: Evaluate model ----------
        elif choice == "4":
            csv_files = list(Path(".").glob("*.csv"))
            if not csv_files:
                print("No CSV files found in the current directory.")
            else:
                print("Available CSV files:")
                for i, f in enumerate(csv_files, start=1):
                    print(f"{i}. {f.name}")
                selection = safe_int("Select a file by number (default 1): ", 1)
                if selection < 1 or selection > len(csv_files):
                    print("Invalid selection, defaulting to first file.")
                    selection = 1
                csv_path = csv_files[selection - 1].as_posix()
                try:
                    evaluate_model(csv_path)
                except Exception as e:
                    print("Evaluation failed:", e)

        # ---------- OPTION 5: Exit ----------
        elif choice == "5":
            print("Goodbye!")
            break
        else:
            print("Invalid option. Please enter 1‑5.")

# ------------------------------------------------------------------
if __name__ == "__main__":
    menu()
