try:
    import emoji
    EMOJI_SET = set(emoji.EMOJI_DATA.keys())
except Exception:
    EMOJI_SET = {chr(cp) for cp in range(0x1F300, 0x1FAFF)}

def extract_emojis(text: str) -> str:
    return "".join(ch for ch in text if ch in EMOJI_SET)

def preprocess_text(text: str) -> str:
    for e in extract_emojis(text):
        text = text.replace(e, f" {e} ")
    return text.lower().strip()
