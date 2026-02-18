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

def _build_templates():
    positive = [
        "I absolutely love this {emoji}", "This is great {emoji}", "So happy about the results {emoji}",
        "This made my day {emoji}", "Perfect experience {emoji}", "I’m thrilled with this {emoji}",
        "Highly recommend this {emoji}", "Feeling amazing about this {emoji}", "Best thing ever {emoji}",
        "Can't stop smiling {emoji}", "Totally worth it {emoji}", "This is fantastic {emoji}",
        "Such a positive experience {emoji}", "What a win {emoji}", "Great work {emoji}",
        "Exactly what I needed {emoji}", "This exceeded my expectations {emoji}", "A+ service {emoji}",
        "Everything was flawless {emoji}", "I’m beyond satisfied {emoji}", "Impressive results {emoji}",
        "Wonderful job {emoji}", "Flawless {emoji}", "Five stars {emoji}", "Absolutely perfect {emoji}",
        "You nailed it {emoji}", "Excellent outcome {emoji}", "I’m delighted {emoji}", "Well done {emoji}",
        "Superb effort {emoji}", "Couldn’t be happier {emoji}", "This rocks {emoji}", "Dream come true {emoji}",
        "This blew me away {emoji}", "Couldn’t ask for more {emoji}", "Perfectly executed {emoji}",
        "So grateful {emoji}", "Made my whole week {emoji}", "Pure excellence {emoji}", "A true masterpiece {emoji}",
        "Joyful beyond words {emoji}", "Magic in a product {emoji}", "Great experience overall {emoji}",
        "I’m seriously impressed {emoji}", "Just incredible {emoji}", "In love with this {emoji}",
        "The best decision I made {emoji}", "Would give 6 stars {emoji}", "Mind-blowing {emoji}",
        "This rules {emoji}", "Truly special {emoji}", "I adore this {emoji}", "Stunning work {emoji}",
        "High quality and smooth {emoji}", "Major win {emoji}", "Chef’s kiss {emoji}", "Really enjoyed it {emoji}",
        "My go-to from now on {emoji}", "Well above expectations {emoji}", "Everything I wanted {emoji}",
        "Totally nailed it {emoji}", "I’m amazed {emoji}", "Massive props {emoji}", "Fantastic decision {emoji}",
        "You’ve outdone yourselves {emoji}", "Brightened my day {emoji}", "Just what I hoped for {emoji}",
        "Perfect timing {emoji}", "Made things so easy {emoji}", "Solid 10/10 {emoji}", "Couldn’t stop smiling {emoji}",
        "Love it more each day {emoji}", "One of the best {emoji}", "Delivered perfectly {emoji}",
        "So glad I chose this {emoji}", "Beyond expectations {emoji}", "Unbelievably good {emoji}",
        "Worked like a charm {emoji}", "Loving the results {emoji}", "Such a treat {emoji}",
        "Amazing product {emoji}", "Super pleased {emoji}", "Pure joy using this {emoji}",
        "Rock-solid {emoji}", "Next-level experience {emoji}", "Game changer {emoji}",
        "Truly enjoyable {emoji}", "Big fan of this {emoji}", "Fantastic surprise {emoji}",
        "It’s flawless {emoji}", "Exceeds all standards {emoji}", "Satisfying and smooth {emoji}",
        "Delightful result {emoji}", "Absolute beauty {emoji}", "Easy and efficient {emoji}",
        "Terrific output {emoji}", "All-around wonderful {emoji}", "Such a great vibe {emoji}",
        "So worth the hype {emoji}", "Brilliant {emoji}", "Major upgrade {emoji}",
        "So satisfying {emoji}", "Grinning ear to ear {emoji}," "You look amazing {emoji}", "You look great today {emoji}", "I love it {emoji}",
        "This looks lovely {emoji}", "I would love to see it {emoji}", "I love this {emoji}", "It doesn't get any better than this! {emoji}", "I would love to {emoji}",
        "Wow, great job!", "Awesome job", "You did great!", "Wow, you are good", "Wow, that was awesome", "Wow, that was amazing", "Great job! That was perfect", "You look good today"
    ]

    neutral = [
        "It works as expected {emoji}", "Nothing special here {emoji}", "It's fine {emoji}",
        "Seems okay so far {emoji}", "It's decent {emoji}", "No strong opinion {emoji}",
        "Average experience {emoji}", "Met expectations {emoji}", "Basic functionality {emoji}",
        "Not bad, not great {emoji}", "Somewhere in the middle {emoji}", "I guess it's alright {emoji}",
        "Typical result {emoji}", "Can't complain {emoji}", "Standard performance {emoji}",
        "As advertised {emoji}", "It’ll do {emoji}", "Acceptable {emoji}", "Functional {emoji}",
        "It's there {emoji}", "Meh {emoji}", "Passable performance {emoji}", "Not much to say {emoji}",
        "Neither good nor bad {emoji}", "It exists {emoji}", "Mediocre but works {emoji}",
        "Serviceable {emoji}", "Fair enough {emoji}", "Plain and simple {emoji}",
        "Just average {emoji}", "Middle ground {emoji}", "Meets the bare minimum {emoji}",
        "Okay but forgettable {emoji}", "Kind of neutral {emoji}", "Right down the middle {emoji}",
        "Meets the spec {emoji}", "It'll work for now {emoji}", "Mildly acceptable {emoji}",
        "Just another day {emoji}", "No real excitement {emoji}", "Standard output {emoji}",
        "Nothing extraordinary {emoji}", "Routine outcome {emoji}", "Neutral reaction {emoji}",
        "Satisfactory {emoji}", "It passed {emoji}", "Does what it says {emoji}",
        "Worked like it should {emoji}", "Expected outcome {emoji}", "Met the mark {emoji}",
        "Typical response {emoji}", "Undramatic {emoji}", "Kind of expected {emoji}",
        "Felt pretty average {emoji}", "Falls right in line {emoji}", "Checked all boxes {emoji}",
        "Worked, I guess {emoji}", "Very mid {emoji}", "Can't say much {emoji}",
        "Totally average {emoji}", "Checks out {emoji}", "Neutral vibes only {emoji}",
        "Nothing noteworthy {emoji}", "No issues but no praise {emoji}", "On par {emoji}",
        "Serviceable result {emoji}", "Standard issue {emoji}", "Just a tool {emoji}",
        "Straightforward {emoji}", "Does the job {emoji}", "No complaints yet {emoji}",
        "Neither exciting nor disappointing {emoji}", "Everything expected, nothing more {emoji}",
        "Not impressive, not terrible {emoji}", "Fills the role {emoji}", "Average quality {emoji}",
        "Meets the description {emoji}", "Right on the fence {emoji}", "Baseline performance {emoji}",
        "Middle-of-the-road {emoji}", "Unremarkable {emoji}", "Zero surprises {emoji}",
        "Ordinary experience {emoji}", "Low-key acceptable {emoji}", "Working fine {emoji}",
        "Fine for everyday use {emoji}", "Common result {emoji}", "Everything worked {emoji}",
        "Wasn’t moved either way {emoji}", "Uninspiring {emoji}", "Mildly adequate {emoji}",
        "It’s okayish {emoji}", "Fine for now {emoji}", "Worked, nothing more {emoji}",
        "Pretty standard {emoji}", "I can live with it {emoji}", "Nothing to write home about {emoji}",
        "No fireworks {emoji}", "No strong feelings {emoji}", "Fits the mold {emoji}",
        "Meets expectations, barely {emoji}", "Checks the basic boxes {emoji}",
        "Did the minimum {emoji}", "Neutral as it gets {emoji}", "As neutral as possible {emoji}", "That was mid {emoji}",
        "I'm impartial to it {emoji}", "Middle of the pack {emoji}", "5/10 {emoji}", "Decent", "Alright", "Mid", "Meh"
    ]

    negative = [
        "I hate this {emoji}", "This is terrible {emoji}", "So disappointed {emoji}",
        "Worst experience ever {emoji}", "Completely useless {emoji}", "Not happy at all {emoji}",
        "Total disaster {emoji}", "Absolute garbage {emoji}", "This ruined my day {emoji}",
        "Terrible results {emoji}", "Utter waste of time {emoji}", "I regret this {emoji}",
        "Frustrating experience {emoji}", "Didn't meet expectations {emoji}", "I want a refund {emoji}",
        "Just awful {emoji}", "Very poor {emoji}", "No stars {emoji}", "Do not recommend {emoji}",
        "Wouldn't buy again {emoji}", "This sucks {emoji}", "Broken and buggy {emoji}",
        "Highly disappointed {emoji}", "Let down big time {emoji}", "A complete fail {emoji}",
        "Extremely unsatisfied {emoji}", "Lacking quality {emoji}", "Major issues {emoji}",
        "I expected more {emoji}", "This is broken {emoji}", "Painfully bad {emoji}",
        "So buggy {emoji}", "The worst {emoji}", "It barely worked {emoji}",
        "Unreliable {emoji}", "Poorly made {emoji}", "Completely flawed {emoji}",
        "Deeply disappointed {emoji}", "Unacceptable {emoji}", "Far below expectations {emoji}",
        "I’m angry about this {emoji}", "Nothing worked {emoji}", "Everything failed {emoji}",
        "Too many problems {emoji}", "Barely functional {emoji}", "Awful customer service {emoji}",
        "I regret trying this {emoji}", "Massive headache {emoji}", "Too frustrating {emoji}",
        "Total mess {emoji}", "Huge waste of money {emoji}", "Unusable {emoji}",
        "Horrendous quality {emoji}", "Doesn’t work properly {emoji}", "Inferior experience {emoji}",
        "Constant glitches {emoji}", "Stressful experience {emoji}", "One of the worst {emoji}",
        "Took forever to fix {emoji}", "Confusing and broken {emoji}", "Can’t believe how bad it is {emoji}",
        "Lost all my data {emoji}", "Support was useless {emoji}", "Crash after crash {emoji}",
        "Leaves a bad taste {emoji}", "Never again {emoji}", "Can’t recommend {emoji}",
        "Biggest mistake {emoji}", "Wasted my time {emoji}", "Low effort product {emoji}",
        "So disappointing {emoji}", "Riddled with issues {emoji}", "Such a letdown {emoji}",
        "No improvement {emoji}", "Doesn’t meet standards {emoji}", "Makes things worse {emoji}",
        "So many problems {emoji}", "Poor experience overall {emoji}", "Worst I’ve seen {emoji}",
        "Below expectations {emoji}", "No good {emoji}", "Severely flawed {emoji}",
        "Not usable {emoji}", "So slow {emoji}", "Too many bugs {emoji}", "Doesn't work as promised {emoji}",
        "Completely broken {emoji}", "Unnecessarily complicated {emoji}", "Feels unfinished {emoji}",
        "Doesn't deserve any stars {emoji}", "Just plain bad {emoji}", "Total failure {emoji}",
        "Disastrous result {emoji}", "Extremely glitchy {emoji}", "No value at all {emoji}",
        "Impossible to use {emoji}", "Crashed instantly {emoji}", "Gave up using it {emoji}",
        "A nightmare {emoji}", "Worse than nothing {emoji}", "Made things harder {emoji}",
        "The definition of terrible {emoji}", "Unfixable mess {emoji}", "Worse every time {emoji}",
        "You're awful at this {emoji}", "This is not good at all {emoji}", "I can't believe how bad this is {emoji}",
        "You're really not good {emoji}", "Do better {emoji}", "Such poor quality {emoji}",
        "Not acceptable at all {emoji}", "Pathetic work {emoji}", "You're so bad at this {emoji}",
        "That was painful to watch {emoji}", "You clearly have no idea {emoji}", "This is a joke, right? {emoji}",
        "You're terrible at this {emoji}", "This is just embarrassing {emoji}",
        "Who thought this was a good idea? {emoji}",
        "This makes no sense {emoji}", "Try harder next time {emoji}", "This is the worst attempt {emoji}",
        "Even a child could do better {emoji}", "Absolutely pathetic {emoji}", "Yikes, this is bad {emoji}",
        "Completely unacceptable {emoji}", "How is this even usable? {emoji}", "Massive disappointment {emoji}",
        "This is bottom-tier {emoji}", "Stop trying if this is the result {emoji}", "This made things worse {emoji}",
        "Who approved this mess? {emoji}", "This is insulting {emoji}", "I expected trash and got worse {emoji}",
        "Terrible execution {emoji}", "Fails at the basics {emoji}", "Zero effort went into this {emoji}",
        "Was this done with eyes closed? {emoji}", "This shouldn't exist {emoji}",
        "I'm shocked by how bad this is {emoji}",
        "Burn it and start over {emoji}", "This is a disgrace {emoji}", "Hate this {emoji}", "Terrible {emoji}", "0/10 that was terrible! {emoji}",
        "What a horrendous ending {emoji}", "This needs alot of work, it isn't good at all {emoji}", "That is bad {emoji}", "What a joke {emoji}", "This sucks {emoji}",
        "Bad", "Terrible", "What were you even thinking! {emoji}", "That was a disgrace"
    ]

    sarcasm = [
        "Oh great, just what I needed {emoji}", "Lovely... more problems {emoji}", "Wow, I’m so thrilled {emoji}",
        "Yay... another disaster {emoji}", "Couldn’t be happier... {emoji}", "Fantastic, more delays {emoji}",
        "Because why not make it worse {emoji}", "Sure, this helps a lot {emoji}",
        "Perfect, exactly what I didn’t want {emoji}",
        "So helpful... not {emoji}", "Brilliant job... seriously {emoji}", "That was amazing... totally {emoji}",
        "Nothing like another mistake {emoji}", "I just love redoing everything {emoji}",
        "Exactly how I imagined failure {emoji}",
        "Awesome... just awesome {emoji}", "Delightfully useless {emoji}", "Because things weren’t bad enough {emoji}",
        "Oh joy, more bugs {emoji}", "My favorite kind of problem {emoji}", "Just fantastic timing {emoji}",
        "Wonderful surprise... again {emoji}", "A+ effort... not {emoji}", "This couldn’t possibly be worse {emoji}",
        "I’m speechless... in the worst way {emoji}", "Everything’s on fire and I’m fine {emoji}",
        "Love it when things break {emoji}",
        "Because fixing it once wasn’t enough {emoji}", "That’s not frustrating at all {emoji}",
        "Sooo efficient... {emoji}",
        "Wow, how helpful... {emoji}", "Sure, that makes total sense {emoji}", "Best update ever... not {emoji}",
        "Really nailed it this time {emoji}", "Oh fabulous, more errors {emoji}",
        "Thanks, I totally needed that {emoji}",
        "Everything’s going perfectly... {emoji}", "What a treat {emoji}", "Exactly how I wanted my day to go {emoji}",
        "No complaints... except all of them {emoji}", "Can’t wait to do that again {emoji}",
        "Love the inconsistency {emoji}", "My faith in technology is restored... not {emoji}",
        "Just what I was looking for... said no one ever {emoji}", "Why do it right the first time? {emoji}",
        "More surprises? Yes please {emoji}", "Nothing screams quality like this {emoji}",
        "This is going well... if you like pain {emoji}", "Didn’t see that bug coming... oh wait {emoji}",
        "Smooth sailing... straight into a wall {emoji}", "Couldn't ask for a worse experience {emoji}",
        "Flawless failure as always {emoji}", "You're really outdoing yourself {emoji}",
        "Gotta love these surprises {emoji}", "Fantastic... if you're into disasters {emoji}",
        "This is totally fine... really {emoji}", "Another masterpiece of disaster {emoji}",
        "My favorite type of broken {emoji}", "Such elegance in failure {emoji}",
        "This went from bad to amazing... at being bad {emoji}", "Top-tier chaos {emoji}",
        "Living the dream, obviously {emoji}", "I love when my patience is tested {emoji}",
        "Exactly how I like wasting time {emoji}", "Couldn't be more thrilled {emoji}",
        "Yep, that's exactly what I asked for {emoji}", "Please, give me more of this joy {emoji}",
        "What a clever feature... not {emoji}", "Yup, works like a charm... a cursed one {emoji}",
        "Every moment is magical... {emoji}", "That's the third time it crashed... yay {emoji}",
        "Super intuitive... if you're psychic {emoji}", "Just delightful as usual {emoji}",
        "Everything’s perfect... in opposite land {emoji}", "At least it's consistently bad {emoji}",
        "Quality work, sarcasm intended {emoji}", "Keep up the stellar mess {emoji}",
        "Genius design, for chaos {emoji}", "Oh no, don’t improve it, this is great {emoji}",
        "Perfect mess {emoji}", "My compliments to the chaos team {emoji}",
        "What an experience... emotionally damaging {emoji}", "Thrilled beyond repair {emoji}",
        "This must be a joke... right? {emoji}", "Yup, just my luck {emoji}", "Almost worked! (It didn’t) {emoji}",
        "Wow, blew my expectations... straight to the floor {emoji}", "Bravo! Disaster achieved {emoji}",
        "So user-friendly... not even I can use it {emoji}", "Yay, another crash {emoji}",
        "I love surprises... especially failures {emoji}", "Well done... for a trainwreck {emoji}",
        "Never change... seriously, please do {emoji}", "Nothing like starting over again {emoji}",
        "Appreciate the challenge... not {emoji}", "What’s next, blue screen? {emoji}",
        "Truly a revolutionary glitch {emoji}", "Iconic instability {emoji}",
        "Everything’s broken. Just as planned {emoji}"
    ]

    emoji_map = {
        "positive": ["😊", "👍", "🎉", "😁", "❤️", "✨", "🥳", "🌟", "✅"],
        "neutral": ["😐", "🤔", "😶", "📄", "📎", "⌛"],
        "negative": ["😠", "👎", "💀", "😤", "😡", "😭", "🤯", "❌"],
        "sarcasm": ["🙄", "😒", "😬", "😏", "🤷", "😂", "🙃"]
    }

    return {
        "positive": positive,
        "neutral": neutral,
        "negative": negative
    }, {
        "sarcasm": sarcasm
    }, emoji_map



def _ensure_csv(name: str) -> str:
    """Append .csv extension if missing."""
    return name if name.lower().endswith(".csv") else f"{name}.csv"


def generate_sample_dataset(base_name: str, n_samples: int = 1500, emoji_prob: float = 0.4):
    """Generate synthetic dataset and split into train/val."""
    base_name = base_name.replace(".csv", "")
    random.seed(42)

    base_train, sarcasm_train, emoji_map = _build_templates()
    base_val, sarcasm_val, _ = _build_templates()  # separate templates

    base_train["sarcasm"] = sarcasm_train["sarcasm"]
    base_val["sarcasm"] = sarcasm_val["sarcasm"]
    emoji_map["sarcasm"] = emoji_map["neutral"]

    def maybe_add_emoji(template: str, em_list: List[str]) -> str:
        if random.random() < emoji_prob:
            return template.format(emoji=random.choice(em_list))
        return template.replace(" {emoji}", "").replace("{emoji}", "").strip()

    def add_noise(text: str) -> str:
        # Common slang
        chat_noise = ["lol", "smh", "idk", "lmao", "tbh", "like...", "fr", "uhh", "kinda"]
        # Common typos to inject
        typo_map = {
            "awesome": "awsome", "definitely": "definately", "really": "realy",
            "because": "becuz", "perfect": "purfect", "great": "graet",
            "happy": "hapy", "cool": "coool", "hate": "haet", "love": "luv"
        }

        # Randomly insert slang
        if random.random() < 0.3:
            insert = random.choice(chat_noise)
            text += " " + insert

        # Randomly add punctuation
        if random.random() < 0.3:
            text += random.choice(["!!", "...", "???", "!?!", "."])

        # Randomly replace words with typos
        for word, typo in typo_map.items():
            if random.random() < 0.3 and word in text.lower():
                text = text.replace(word, typo)

        return text

    def generate_rows(template_dict, is_train: bool = False) -> List[Tuple[str, str]]:
        rows = []
        class_count = n_samples // len(template_dict)
        for label, templates in template_dict.items():
            for _ in range(class_count):
                template = random.choice(templates)
                sent = maybe_add_emoji(template, emoji_map[label])
                if is_train:
                    sent = add_noise(sent)
                rows.append((sent, label))
        return rows

    train_rows = generate_rows(base_train, is_train=True)
    val_rows = generate_rows(base_val, is_train=False)
    random.shuffle(train_rows)
    random.shuffle(val_rows)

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
    if len(texts) < 10:
        print(f"Not enough data to train (found {len(texts)} rows). Please collect more samples.")
        return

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



# --------------------------- VALIDATION -----------------------------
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
            csv_files = list(Path(".").glob("*.csv")) # csv_files = [f for f in Path(".").glob("*_train.csv")]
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
                    print("Emojis to try:\n"
                          "Positive: 😊, 👍, 🎉, 😁, ❤️, ✨, 🥳, 🌟\n"
                          "Neutral: 😐, 🤔, 😶, 📄, 📎, ⌛\n"
                          "Negative: 😠, 👎, 💀, 😤, 😡, 😭, 🤯\n"
                          "Sarcasm: 🙄, 😒, 😬, 😏, 🤷, 😂")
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
                    print("Emojis to try:\n"
                          "Positive: 😊, 👍, 🎉, 😁, ❤️, ✨, 🥳, 🌟\n"
                          "Neutral: 😐, 🤔, 😶, 📄, 📎, ⌛\n"
                          "Negative: 😠, 👎, 💀, 😤, 😡, 😭, 🤯\n"
                          "Sarcasm: 🙄, 😒, 😬, 😏, 🤷, 😂")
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
            csv_files = [f for f in Path(".").glob("*_val.csv")]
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
