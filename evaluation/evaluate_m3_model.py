"""Evaluate the saved Milestone 3 BERT model (model/) and a TF-IDF baseline on identical chunks.

Data prep (cleaning, 450/50 chunking, chunk labelling) and threshold tuning are copied from
notebooks/milestone3_task2a_detections.ipynb so the numbers match what the pipeline produces.

Usage (from repo root):  .venv/Scripts/python evaluation/evaluate_m3_model.py
Outputs: outputs/pipeline/eval/{summary.csv, per_category_test.csv, thresholds.json}
"""
import json, re, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore", message="unknown class")

REPO = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO / "model"
OUT = REPO / "outputs" / "pipeline" / "eval"
OUT.mkdir(parents=True, exist_ok=True)
CHUNK_SIZE, OVERLAP, MAX_LENGTH, BETA = 450, 50, 512, 1.0
STEP = CHUNK_SIZE - OVERLAP
SPLITS = ["train", "val", "test"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clean(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


contracts = {s: pd.read_csv(REPO / "notebooks" / f"{s}_contracts.csv") for s in SPLITS}
annotations = {s: pd.read_csv(REPO / "notebooks" / f"{s}_annotations.csv") for s in SPLITS}
for s in SPLITS:
    contracts[s]["context"] = contracts[s]["context"].fillna("").apply(clean)
with open(REPO / "data" / "CUADv1.json", encoding="utf-8") as f:
    original = {c["title"]: c["paragraphs"][0]["context"] for c in json.load(f)["data"]}
cleaned = {t: c for s in SPLITS for t, c in zip(contracts[s]["contract_title"], contracts[s]["context"])}

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)


def chunk_split(df):
    rows = []
    for _, row in df.iterrows():
        text = row["context"]
        enc = tokenizer(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        n = 0
        for start in range(0, len(ids), STEP):
            window = ids[start:start + CHUNK_SIZE]
            mt = tokenizer.decode(window, skip_special_tokens=True)
            mt = tokenizer.decode(tokenizer.encode(mt, add_special_tokens=False, truncation=True,
                                                   max_length=CHUNK_SIZE), skip_special_tokens=True)
            end = min(start + CHUNK_SIZE, len(ids))
            rows.append({"contract_title": row["contract_title"], "chunk_id": n,
                         "char_start": offs[start][0], "char_end": offs[end - 1][1], "model_text": mt})
            n += 1
            if start + CHUNK_SIZE >= len(ids):
                break
    return pd.DataFrame(rows)


def label_chunks(df, anns_df):
    df = df.reset_index(drop=True)
    labels = [[] for _ in range(len(df))]
    for title, idx in df.groupby("contract_title").groups.items():
        text, clauses = cleaned[title], []
        anns = anns_df[anns_df["contract_title"] == title].drop_duplicates(
            subset=["category", "answer_start", "clause_text"])
        for _, a in anns.iterrows():
            clause = clean(str(a["clause_text"]))
            expected = len(clean(original[title][:int(a["answer_start"])]))
            st = text.find(clause, max(0, expected - 3), expected + len(clause) + 4)
            if clause and st != -1:
                clauses.append((a["category"], st, st + len(clause)))
        for i in idx:
            cs, ce = df.at[i, "char_start"], df.at[i, "char_end"]
            labels[i] = sorted({c for c, s, e in clauses if s < ce and e > cs})
    df["categories"] = labels
    return df


print("Chunking and labelling...", flush=True)
chunks = {s: label_chunks(chunk_split(contracts[s]), annotations[s]) for s in SPLITS}
mlb = MultiLabelBinarizer()
y = {"train": mlb.fit_transform(chunks["train"]["categories"])}
LABELS = list(mlb.classes_)
for s in ["val", "test"]:
    y[s] = mlb.transform(chunks[s]["categories"])
saved = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))
assert saved == LABELS, "Saved model label order differs from the data's label order."
for s in SPLITS:
    print(f"  {s}: {len(contracts[s])} contracts, {len(chunks[s])} chunks", flush=True)

# ---------------- BERT predictions ----------------
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE).eval()


@torch.no_grad()
def predict(texts, bs=16):
    out = []
    texts = list(texts)
    for i in range(0, len(texts), bs):
        enc = tokenizer(texts[i:i + bs], truncation=True, padding="max_length",
                        max_length=MAX_LENGTH, return_tensors="pt").to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            logits = model(**enc).logits
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out)


print(f"Running BERT on {DEVICE}...", flush=True)
probs = {s: predict(chunks[s]["model_text"]) for s in ["val", "test"]}

# Per-category thresholds tuned on val (identical to notebook cell 16).
CANDS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def f_beta(tp, fp, fn, b):
    d = (1 + b * b) * tp + b * b * fn + fp
    return (1 + b * b) * tp / d if d else 0.0


thresholds = {}
for j, lab in enumerate(LABELS):
    t = y["val"][:, j] == 1
    if t.sum() == 0:
        thresholds[lab] = 0.5
        continue
    sc = [f_beta(((probs["val"][:, j] >= c) & t).sum(), ((probs["val"][:, j] >= c) & ~t).sum(),
                 ((probs["val"][:, j] < c) & t).sum(), BETA) for c in CANDS]
    thresholds[lab] = float(CANDS[int(np.argmax(sc))]) if max(sc) > 0 else 0.5
(OUT / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
thr = np.array([thresholds[l] for l in LABELS])

# ---------------- TF-IDF baseline on the same chunks ----------------
print("Training TF-IDF baseline on the same chunks...", flush=True)
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
Xtr = tfidf.fit_transform(chunks["train"]["model_text"])
clf = OneVsRestClassifier(LogisticRegression(class_weight="balanced", solver="liblinear",
                                             max_iter=1000, C=1.0), n_jobs=1)  # n_jobs>1 crashes on Windows memmap
clf.fit(Xtr, y["train"])
base_pred = {s: clf.predict(tfidf.transform(chunks[s]["model_text"])) for s in ["val", "test"]}


# ---------------- Metrics ----------------
def contract_recall(pred, truth, titles):
    has = pd.DataFrame(truth, index=titles).groupby(level=0).max().values.astype(bool)
    found = pd.DataFrame(pred, index=titles).groupby(level=0).max().values.astype(bool)
    return (has & found).sum() / max(has.sum(), 1)


def summarize(name, split, pred):
    t = y[split]
    return {"model": name, "split": split,
            "micro_f1": f1_score(t, pred, average="micro", zero_division=0),
            "macro_f1": f1_score(t, pred, average="macro", zero_division=0),
            "micro_precision": precision_score(t, pred, average="micro", zero_division=0),
            "micro_recall": recall_score(t, pred, average="micro", zero_division=0),
            "contract_recall": contract_recall(pred, t, chunks[split]["contract_title"].values)}


rows = []
for s in ["val", "test"]:
    rows.append(summarize("TF-IDF + LogReg", s, base_pred[s]))
    rows.append(summarize("BERT weighted @0.5", s, (probs[s] >= 0.5).astype(int)))
    rows.append(summarize("BERT weighted @tuned", s, (probs[s] >= thr).astype(int)))
summary = pd.DataFrame(rows).round(3)
summary.to_csv(OUT / "summary.csv", index=False)

pt, bt, tt = (probs["test"] >= thr).astype(int), base_pred["test"], y["test"]
per = pd.DataFrame({
    "category": LABELS, "test_support": tt.sum(axis=0),
    "bert_f1": f1_score(tt, pt, average=None, zero_division=0),
    "bert_precision": precision_score(tt, pt, average=None, zero_division=0),
    "bert_recall": recall_score(tt, pt, average=None, zero_division=0),
    "tfidf_f1": f1_score(tt, bt, average=None, zero_division=0),
    "threshold": thr}).round(3).sort_values("test_support", ascending=False)
per.to_csv(OUT / "per_category_test.csv", index=False)

pd.set_option("display.width", 200)
print("\n=== SUMMARY (val thresholds tuned on val -> val@tuned is optimistic) ===")
print(summary.to_string(index=False))
print("\n=== PER CATEGORY, TEST (BERT @tuned vs TF-IDF) ===")
print(per.to_string(index=False))
print("\nSaved to", OUT)
