# try1.py — Kannada Folk Accuracy Tool (final with `compare` command)
# Usage highlights:
#  python try1.py eval   --xlsx "FolkDatasetUpdated.xlsx" --out "translation_accuracy_clean.csv"
#  python try1.py score  --xlsx "FolkDatasetUpdated.xlsx" --query "harvest goddess"
#  python try1.py compare --ai "AI translation text" --expert "Expert meaning text"
# ---------------------------------------------------

import argparse
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# Helpers & config
# ----------------------------
EN_STOP = set("""a an the and or to of for in on at from by with as is are was were be been being
this that these those it its if then than so such not no into over under out up down off about across
between within without more most much many few each other another same own also very can may might
should would could will shall have has had do does did which who whom whose when where why how""".split())

def clean_text(s: str) -> str:
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    s = str(s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = "\n".join(line.strip() for line in s.splitlines())
    return s.strip()

def chrf_proxy(hyp: str, ref: str, min_n=3, max_n=6) -> float:
    hyp, ref = str(hyp).strip(), str(ref).strip()
    if not hyp or not ref:
        return 0.0
    def ngram_counts(s, n):
        return Counter([s[i:i+n] for i in range(len(s)-n+1)]) if len(s) >= n else Counter()
    total_prec = total_rec = count = 0.0
    for n in range(min_n, max_n+1):
        h = ngram_counts(hyp, n); r = ngram_counts(ref, n)
        overlap = sum((h & r).values())
        prec = overlap / (sum(h.values()) or 1)
        rec = overlap / (sum(r.values()) or 1)
        total_prec += prec
        total_rec += rec
        count += 1
    return float((total_prec + total_rec) / (2 * count)) if count else 0.0

def jaccard_wordset(a: str, b: str) -> float:
    A = set(re.findall(r"\w+", str(a).lower()))
    B = set(re.findall(r"\w+", str(b).lower()))
    if not A and not B:
        return 0.0
    return len(A & B) / max(1, len(A | B))

# ----------------------------
# Minimal robust loader for Sheet2
# ----------------------------
def _norm(s: str) -> str:
    if s is None:
        return ""
    s = str(s)
    s = s.replace("\u200b", "").replace("\xa0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _keyify(s: str) -> str:
    s = _norm(s).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

EXPECTED_CANON = {
    "song name": "song_name",
    "original kannada lyrics": "source_kn_lyrics",
    "translation of lyrics using ai": "ai_en_from_lyrics",
    "transcription of manual expert audio": "manual_kn_transcription",
    "translation of transcribed manual audio google translate": "google_en_from_manual",
}

def _make_colmap(actual_cols) -> Dict[str,str]:
    km = {}
    for c in actual_cols:
        k = _keyify(c)
        k = k.replace("transcribed", "transcription")
        k = k.replace("(google translate)", " google translate")
        k = _keyify(k)
        if k in EXPECTED_CANON:
            km[c] = EXPECTED_CANON[k]
            continue
        for exp_key, std in EXPECTED_CANON.items():
            if k.startswith(exp_key[:20]):
                km[c] = std
                break
    return km

def load_sheet2(xlsx_path: str) -> pd.DataFrame:
    xls = pd.ExcelFile(xlsx_path)
    target_sheet = "Sheet2" if "Sheet2" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(xlsx_path, sheet_name=target_sheet)
    colmap = _make_colmap(df.columns)
    new_cols = {c: colmap.get(c, _keyify(c)) for c in df.columns}
    df = df.rename(columns=new_cols)
    # alias fallback (ensure canonical names exist)
    alias_to_std = {
        "song name": "song_name",
        "original kannada lyrics": "source_kn_lyrics",
        "translation of lyrics using ai": "ai_en_from_lyrics",
        "transcription of manual expert audio": "manual_kn_transcription",
        "translation of transcribed manual audio google translate": "google_en_from_manual",
    }
    second = {}
    for c in list(df.columns):
        k = _keyify(c)
        if k in alias_to_std and c != alias_to_std[k]:
            second[c] = alias_to_std[k]
    if second:
        df = df.rename(columns=second)
    required = {"song_name","source_kn_lyrics","ai_en_from_lyrics","manual_kn_transcription","google_en_from_manual"}
    missing = [c for c in required if c not in df.columns]
    if missing:
        found_list = ", ".join(map(str, df.columns))
        raise RuntimeError("Missing required columns: " + ", ".join(missing) + "\nFound columns: " + found_list)
    df["song_name"] = df["song_name"].map(clean_text)
    df["ai_text"] = df["ai_en_from_lyrics"].map(clean_text)
    df["expert_text_en"] = df["google_en_from_manual"].map(clean_text)
    df["kn_text"] = (df["source_kn_lyrics"].fillna("") + "\n" + df["manual_kn_transcription"].fillna("")).map(clean_text)
    return df

# ----------------------------
# Small model utilities
# ----------------------------
def compute_tfidf_cosines(ai_list, ex_list):
    cosines = []
    for a,e in zip(ai_list, ex_list):
        try:
            vec = TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=1)
            X = vec.fit_transform([a, e])
            cos = float(cosine_similarity(X[0], X[1])[0,0])
        except Exception:
            cos = 0.0
        cosines.append(cos)
    return cosines

# ----------------------------
# CLI
# ----------------------------
def main():
    ap = argparse.ArgumentParser(description="Kannada Folk Accuracy Tool")
    subp = ap.add_subparsers(dest="cmd", required=True)

    # build (kept minimal for compatibility)
    b = subp.add_parser("build", help="(optional) build glossary")
    b.add_argument("--xlsx", required=True, help="Path to FolkDatasetUpdated.xlsx")
    b.add_argument("--save_glossary", default=None, help="Path to save glossary CSV")

    # score (user input vs songs)
    s = subp.add_parser("score", help="Score user input against all songs")
    s.add_argument("--xlsx", required=True)
    s.add_argument("--query", required=True)
    s.add_argument("--topk", type=int, default=10)

    # eval (compare AI vs Expert from sheet and save clean report)
    e = subp.add_parser("eval", help="Evaluate AI vs Expert meaning and produce clean report")
    e.add_argument("--xlsx", required=True)
    e.add_argument("--out", default="translation_accuracy_clean.csv", help="Output CSV path for per-song metrics")

    # compare (NEW) — compare any two texts provided by user (standalone)
    c = subp.add_parser("compare", help="Compare two texts (AI translation vs Expert meaning) directly")
    c.add_argument("--ai", required=True, help="AI-generated English translation text (wrap in quotes)")
    c.add_argument("--expert", required=True, help="Expert English meaning text (wrap in quotes)")
    c.add_argument("--save", default=None, help="Optional path to save a small CSV with the 3 metrics")

    args = ap.parse_args()

    if args.cmd == "build":
        df = load_sheet2(args.xlsx)
        print("Build: songs loaded:", len(df))
        if args.save_glossary:
            # simple glossary from ai+expert combined tokens
            corpus = (df["ai_text"].fillna("") + "\n" + df["expert_text_en"].fillna("")).tolist()
            vec = TfidfVectorizer(lowercase=True, ngram_range=(1,1), max_features=500)
            vec.fit_transform(corpus)
            vocab = vec.get_feature_names_out()
            pd.DataFrame({"term":vocab}).to_csv(args.save_glossary, index=False, encoding="utf-8-sig")
            print("Saved glossary to", args.save_glossary)

    elif args.cmd == "score":
        df = load_sheet2(args.xlsx)
        model_corpus = (df["ai_text"].fillna("") + "\n" + df["expert_text_en"].fillna("")).tolist()
        vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=1)
        X = vectorizer.fit_transform(model_corpus)
        q = args.query
        qv = vectorizer.transform([q])
        sims = cosine_similarity(qv, X)[0]
        rows = []
        for i, (_, row) in enumerate(df.iterrows()):
            rows.append({"song_name": row.get("song_name",""), "score": round(float(sims[i]),4)})
        res = pd.DataFrame(rows).sort_values("score", ascending=False).head(args.topk)
        print(res.to_string(index=False))

    elif args.cmd == "eval":
        df = load_sheet2(args.xlsx)
        ai_nonempty = df["ai_text"].astype(str).map(lambda s: bool(s.strip())).sum()
        ex_nonempty = df["expert_text_en"].astype(str).map(lambda s: bool(s.strip())).sum()
        print(f"Rows with AI english (ai_text) non-empty: {ai_nonempty}")
        print(f"Rows with Expert english (expert_text_en) non-empty: {ex_nonempty}")
        if ex_nonempty == 0:
            print("No expert English found. Fill 'Translation of Transcribed Manual Audio(google translate)' with English text.")
            return
        # filter valid pairs
        sub = df[(df["ai_text"].astype(str).str.strip().str.len()>0) & (df["expert_text_en"].astype(str).str.strip().str.len()>0)].copy()
        if sub.empty:
            print("No valid AI–Expert pairs found after filtering.")
            return
        sub["tfidf_cosine"] = compute_tfidf_cosines(sub["ai_text"].tolist(), sub["expert_text_en"].tolist())
        sub["chrf_proxy"] = [chrf_proxy(a,e) for a,e in zip(sub["ai_text"], sub["expert_text_en"])]
        sub["jaccard_wordset"] = [jaccard_wordset(a,e) for a,e in zip(sub["ai_text"], sub["expert_text_en"])]
        final_cols = ["song_name","ai_text","expert_text_en","tfidf_cosine","chrf_proxy","jaccard_wordset"]
        clean_report = sub[final_cols].copy()
        # tidy text columns
        for col in ["song_name","ai_text","expert_text_en"]:
            clean_report[col] = clean_report[col].map(clean_text)
        out_path = Path(args.out)
        clean_report.to_csv(out_path, index=False, encoding="utf-8-sig")
        try:
            xlsx_out = out_path.with_suffix(".xlsx")
            with pd.ExcelWriter(xlsx_out, engine="openpyxl") as writer:
                clean_report.to_excel(writer, sheet_name="report", index=False)
            print("Excel report saved:", xlsx_out)
        except Exception:
            pass
        print("Saved clean CSV:", out_path)
        print("Pairs evaluated:", len(clean_report))
        print("Mean metrics:")
        print(clean_report[["tfidf_cosine","chrf_proxy","jaccard_wordset"]].mean().to_string())

    elif args.cmd == "compare":
        ai_text = clean_text(args.ai)
        ex_text = clean_text(args.expert)
        if not ai_text or not ex_text:
            print("Both --ai and --expert must be non-empty.")
            return
        # compute TF-IDF cosine
        try:
            vec = TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=1)
            X = vec.fit_transform([ai_text, ex_text])
            tfidf_cos = float(cosine_similarity(X[0], X[1])[0,0])
        except Exception:
            tfidf_cos = 0.0
        chrf = chrf_proxy(ai_text, ex_text)
        jacc = jaccard_wordset(ai_text, ex_text)
        tfidf_cos = round(tfidf_cos, 6)
        chrf = round(chrf, 6)
        jacc = round(jacc, 6)
        print("Comparison results:")
        print(f" TF-IDF Cosine : {tfidf_cos}")
        print(f" chrF Proxy    : {chrf}")
        print(f" Jaccard words : {jacc}")
        if args.save:
            out = Path(args.save)
            out.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([{
                "ai_text": ai_text,
                "expert_text_en": ex_text,
                "tfidf_cosine": tfidf_cos,
                "chrf_proxy": chrf,
                "jaccard_wordset": jacc
            }]).to_csv(out, index=False, encoding="utf-8-sig")
            print("Saved comparison to", out)

if __name__ == "__main__":
    main()
