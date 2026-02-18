import pandas as pd
from pathlib import Path
from templates import generate_sample_dataset
from training import train_model
from prediction import predict_sentence
from evaluation import evaluate_model
from data_utils import _ensure_csv

LABELS = ["positive", "neutral", "negative", "sarcasm"]

def safe_int(prompt: str, default: int) -> int:
    val = input(prompt).strip()
    try:
        return int(val)
    except ValueError:
        print("Invalid number; using default.")
        return default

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
            csv_files = list(Path(".").glob("*_train.csv"))
            if not csv_files:
                print("No training CSV files found in the current directory.")
            else:
                print("Available training CSV files:")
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
                    from prediction import reload_model
                    reload_model()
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

            # ----- 3.2 Data-collection mode -----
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
                    print(f"Saved to {target_csv}")
            else:
                print("Invalid sub-option.")

        # ---------- OPTION 4: Evaluate model ----------
        elif choice == "4":
            csv_files = list(Path(".").glob("*_val.csv"))
            if not csv_files:
                print("No validation CSV files found in the current directory.")
            else:
                print("Available validation CSV files:")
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
            print("Invalid option. Please enter 1-5.")
