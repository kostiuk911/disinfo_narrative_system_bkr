import re
from collections import Counter
from src.stopwords_uk import UKRAINIAN_STOPWORDS

def clean_for_display(text):
    text = str(text).replace("’", "'").replace("ʼ", "'").replace("`", "'")
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+|#", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def tokenize_uk(text):
    raw = re.findall(r"[a-zа-яіїєґ0-9'-]{2,}", str(text).lower(), flags=re.IGNORECASE)
    out = []
    for token in raw:
        token = token.strip("-'")
        if token and len(token) > 2 and not token.isdigit() and token not in UKRAINIAN_STOPWORDS:
            out.append(token)
    return out

def clean_for_analysis(text):
    text = clean_for_display(text).lower()
    text = re.sub(r"[^a-zа-яіїєґ0-9' -]+", " ", text, flags=re.IGNORECASE)
    return " ".join(tokenize_uk(text))

def extract_keywords(texts, top_n=12):
    if isinstance(texts, str):
        texts = [texts]
    tokens = []
    for text in texts:
        tokens.extend(tokenize_uk(text))
    return ", ".join([w for w, _ in Counter(tokens).most_common(top_n)])

def root_match(token, root):
    token, root = token.lower().strip(), root.lower().strip()
    return token == root if len(root) <= 3 else token.startswith(root) or root in token
