from tensorflow.keras.layers import Input, Embedding, Bidirectional, LSTM, Dropout, Dense
from tensorflow.keras.models import Model
from typing import List

MAX_LEN = 40 # 40 tokens per sentence
LABELS = ["positive", "neutral", "negative", "sarcasm"]

def build_model(vocab_size: int):
    inp = Input(shape=(MAX_LEN,))
    x = Embedding(vocab_size, 128, mask_zero=True)(inp) # 128 dim embedding
    x = Bidirectional(LSTM(64))(x) # Process text forward and backwards, good for sarcasm (context)
    x = Dropout(0.5)(x) # Prevents overfitting, drops 50% of LSTM outputs at each train step
    out = Dense(len(LABELS), activation="softmax")(x) # Softmax to output prob distribution for the 4 classes

    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model
