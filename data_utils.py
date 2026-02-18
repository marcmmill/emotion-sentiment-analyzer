import pandas as pd
from pathlib import Path
from emoji_utils import preprocess_text

def _ensure_csv(name: str) -> str:
    return name if name.lower().endswith(".csv") else f"{name}.csv"

def load_dataset(csv_path: str):
    csv_path = _ensure_csv(csv_path)
    df = pd.read_csv(csv_path)
    df.dropna(inplace=True)
    texts = df["text"].astype(str).apply(preprocess_text).tolist()
    labels = df["label"].astype(str).tolist()
    return texts, labels
