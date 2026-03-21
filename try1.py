# try1.py — Kannada Folk Accuracy Tool (glossary-aware eval + compare)
# Commands:
#   python try1.py eval --xlsx "FolkDatasetUpdated.xlsx" --out "translation_accuracy_clean.xlsx" --glossary_out "folk_glossary.csv"
#   python try1.py compare --ai "AI text" --expert "Expert text" --glossary "folk_glossary.csv"
#   python try1.py score --xlsx "FolkDatasetUpdated.xlsx" --query "harvest goddess"
#   python try1.py build --xlsx "FolkDatasetUpdated.xlsx" --save_glossary "folk_glossary.csv"
# ---------------------------------------------------

import argparse, math, re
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
    if s is None or (isinstance(s, float) and math.isnan(s)): return ""
    s = str(s).replace("\r\n","\n").replace("\r","\n")
    s = s.replace("\u200b","").replace("\ufeff","").replace("\xa0"," ")
    s = re.sub(r"[ \t]+"," ", s)
    s = "\n".join(line.strip() for line in s.splitlines())
    return s.strip()

def chrf_proxy(hyp: str, ref: str, min_n=3, max_n=6) -> float:
    hyp, ref = str(hyp).strip(), str(ref).strip()
    if not hyp or not ref: return 0.0
    def ngram_counts(s, n): return Counter([s[i:i+n] for i in range(len(s)-n+1)]) if len(s)>=n else Counter()
    total_prec = total_rec = count = 0.0
    for n in range(min_n, max_n+1):
        h = ngram_counts(hyp, n); r = ngram_counts(ref, n)
        overlap = sum((h & r).values())
        prec = overlap / (sum(h.values()) or 1)
        rec  = overlap / (sum(r.values()) or 1)
        total_prec += prec; total_rec += rec; count += 1
    return float((total_prec + total_rec) / (2 * count)) if count else 0.0

def jaccard_wordset(a: str, b: str) -> float:
    # \w is unicode-aware; OK for EN+KN
    A = set(re.findall(r"\w+", str(a).lower()))
    B = set(re.findall(r"\w+", str(b).lower()))
    if not A and not B: return 0.0
    return len(A & B) / max(1, len(A | B))

# ----------------------------
# Kannada & English tokenizers for glossary
# ----------------------------
WORD_RE_EN = re.compile(r"[A-Za-z']+")
WORD_RE_KN = re.compile(r"[\u0C80-\u0CFF]+")

def tokenize_en(text: str) -> List[str]:
    if text is None: return []
    return [t.lower() for t in WORD_RE_EN.findall(str(text)) if t.strip() and t.lower() not in EN_STOP]

def tokenize_kn(text: str) -> List[str]:
    if text is None: return []
    return [t for t in WORD_RE_KN.findall(str(text)) if t.strip()]

def _top_terms(series: pd.Series, tok_fn, lang: str, top_k: int = 400) -> pd.DataFrame:
    counter = Counter(); docfreq = defaultdict(int); total_docs = 0
    for txt in series.fillna(""):
        total_docs += 1
        toks = tok_fn(clean_text(txt))
        if not toks: continue
        counter.update(toks)
        for t in set(toks): docfreq[t] += 1
    if not counter:
        return pd.DataFrame(columns=["term","freq","docfreq","idf_like","lang","weight"])
    rows = []
    for term, freq in counter.most_common(top_k * 10):
        dfreq = docfreq.get(term, 1)
        idf_like = float(np.log((1 + max(1, total_docs)) / (1 + dfreq)) + 1.0)
        rows.append({"term":term, "freq":freq, "docfreq":dfreq, "idf_like":idf_like})
    g = pd.DataFrame(rows).sort_values(["freq","docfreq"], ascending=[False, False]).head(top_k).reset_index(drop=True)
    max_freq = max(1, g["freq"].max()) if not g.empty else 1
    g["lang"] = lang
    g["weight"] = g["idf_like"] * (1.0 + g["freq"] / max_freq)
    return g[["term","freq","docfreq","idf_like","lang","weight"]]

# ----------------------------
# Loader for Sheet2
# ----------------------------
def _norm(s: str) -> str:
    if s is None: return ""
    s = str(s).replace("\u200b","").replace("\xa0"," ")
    s = re.sub(r"\s+"," ", s).strip()
    return s

def _keyify(s: str) -> str:
    s = _norm(s).lower()
    s = re.sub(r"[^a-z0-9]+"," ", s)
    s = re.sub(r"\s+"," ", s).strip()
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
        k = _keyify(c).replace("transcribed","transcription").replace("(google translate)"," google translate")
        k = _keyify(k)
        if k in EXPECTED_CANON:
            km[c] = EXPECTED_CANON[k]; continue
        for exp_key, std in EXPECTED_CANON.items():
            if k.startswith(exp_key[:20]): km[c] = std; break
    return km

def load_sheet2(xlsx_path: str) -> pd.DataFrame:
    xls = pd.ExcelFile(xlsx_path)
    target_sheet = "Sheet5" if "Sheet5" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(xlsx_path, sheet_name=target_sheet)
    colmap = _make_colmap(df.columns)
    df = df.rename(columns={c: colmap.get(c, _keyify(c)) for c in df.columns})
    alias_to_std = {
        "song title":"song_name","original kannada lyrics":"source_kn_lyrics",
        "translation of lyrics using ai":"ai_en_from_lyrics",
        "transcription of manual expert audio":"manual_kn_transcription",
        "translation of transcribed manual audio(google translate)":"google_en_from_manual",
    }
    second = {}
    for c in list(df.columns):
        k = _keyify(c)
        if k in alias_to_std and c != alias_to_std[k]:
            second[c] = alias_to_std[k]
    if second: df = df.rename(columns=second)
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
# Metrics utils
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
# Glossary coverage (weighted recall against EXPERT terms)
# ----------------------------
def weighted_glossary_recall(ai_text: str, expert_text: str, gloss_df: pd.DataFrame) -> float:
    if gloss_df is None or gloss_df.empty: return 0.0
    # Split by language to preserve scripts
    kn_terms = set(tokenize_kn(expert_text))
    en_terms = set(tokenize_en(expert_text))
    ai_kn = set(tokenize_kn(ai_text))
    ai_en = set(tokenize_en(ai_text))

    # Keep only terms that appear in the glossary
    g_kn = gloss_df[gloss_df["lang"]=="kn"]; w_kn = {r.term: r.weight for r in g_kn.itertuples()}
    g_en = gloss_df[gloss_df["lang"]=="en"]; w_en = {r.term: r.weight for r in g_en.itertuples()}

    ref_kn = [t for t in kn_terms if t in w_kn]
    ref_en = [t for t in en_terms if t in w_en]

    def recall(ref_terms, ai_terms, weights):
        if not ref_terms: return 0.0
        num = sum(weights[t] for t in ref_terms if t in ai_terms)
        den = sum(weights[t] for t in ref_terms)
        return float(num) / float(den) if den>0 else 0.0

    r_kn = recall(ref_kn, ai_kn, w_kn)
    r_en = recall(ref_en, ai_en, w_en)
    return 0.5 * r_kn + 0.5 * r_en

# ----------------------------
# CLI
# ----------------------------
def main():
    ap = argparse.ArgumentParser(description="Kannada Folk Accuracy Tool (glossary-aware)")
    subp = ap.add_subparsers(dest="cmd", required=True)

    # build — manual glossary export (optional)
    b = subp.add_parser("build", help="Build and save glossary (KN+EN)")
    b.add_argument("--xlsx", required=True)
    b.add_argument("--save_glossary", required=True)

    # score — user query vs songs (unchanged)
    s = subp.add_parser("score", help="Score user input against all songs")
    s.add_argument("--xlsx", required=True)
    s.add_argument("--query", required=True)
    s.add_argument("--topk", type=int, default=10)

    # eval — now ALSO builds & saves glossary
    e = subp.add_parser("eval", help="Evaluate AI vs Expert; also builds & saves glossary")
    e.add_argument("--xlsx", required=True)
    e.add_argument("--out", required=True, help="Output CSV/XLSX for per-song metrics")
    e.add_argument("--glossary_out", default="folk_glossary.csv", help="Path to save glossary CSV")

    # compare — now uses glossary for coverage + composite
    c = subp.add_parser("compare", help="Compare two texts (AI vs Expert) using glossary-aware composite")
    c.add_argument("--ai", required=True)
    c.add_argument("--expert", required=True)
    c.add_argument("--glossary", default="folk_glossary.csv")
    c.add_argument("--save", default=None)
    # weights for composite
    c.add_argument("--w_tfidf", type=float, default=0.5)
    c.add_argument("--w_chrf", type=float, default=0.15)
    c.add_argument("--w_jacc", type=float, default=0.15)
    c.add_argument("--w_gloss", type=float, default=0.20)

    args = ap.parse_args()

    if args.cmd == "build":
        df = load_sheet2(args.xlsx)
        kn_series = (df["source_kn_lyrics"].fillna("") + "\n" + df["manual_kn_transcription"].fillna("")).map(clean_text)
        en_series = (df["ai_text"].fillna("") + "\n" + df["expert_text_en"].fillna("")).map(clean_text)
        kn_gloss = _top_terms(kn_series, tokenize_kn, "kn", top_k=400)
        en_gloss = _top_terms(en_series, tokenize_en, "en", top_k=400)
        gloss = pd.concat([kn_gloss, en_gloss], ignore_index=True).drop_duplicates(subset=["term","lang"])
        Path(args.save_glossary).parent.mkdir(parents=True, exist_ok=True)
        gloss.to_csv(args.save_glossary, index=False, encoding="utf-8-sig")
        print(f"Glossary saved: {args.save_glossary} | KN:{len(kn_gloss)} EN:{len(en_gloss)} TOTAL:{len(gloss)}")

    elif args.cmd == "score":
        df = load_sheet2(args.xlsx)
        model_corpus = (df["ai_text"].fillna("") + "\n" + df["expert_text_en"].fillna("")).tolist()
        vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=1)
        X = vectorizer.fit_transform(model_corpus)
        qv = vectorizer.transform([args.query])
        sims = cosine_similarity(qv, X)[0]
        rows = [{"song_name": row.get("song_name",""), "score": round(float(sims[i]),4)}
                for i,(_,row) in enumerate(df.iterrows())]
        print(pd.DataFrame(rows).sort_values("score", ascending=False).head(args.topk).to_string(index=False))

    elif args.cmd == "eval":
        df = load_sheet2(args.xlsx)

        # 1) Build & save glossary automatically
        kn_series = (df["source_kn_lyrics"].fillna("") + "\n" + df["manual_kn_transcription"].fillna("")).map(clean_text)
        en_series = (df["ai_text"].fillna("") + "\n" + df["expert_text_en"].fillna("")).map(clean_text)
        kn_gloss = _top_terms(kn_series, tokenize_kn, "kn", top_k=400)
        en_gloss = _top_terms(en_series, tokenize_en, "en", top_k=400)
        gloss = pd.concat([kn_gloss, en_gloss], ignore_index=True).drop_duplicates(subset=["term","lang"])
        Path(args.glossary_out).parent.mkdir(parents=True, exist_ok=True)
        gloss.to_csv(args.glossary_out, index=False, encoding="utf-8-sig")
        print(f"Glossary saved: {args.glossary_out} | KN:{len(kn_gloss)} EN:{len(en_gloss)} TOTAL:{len(gloss)}")

        # 2) Accuracy metrics per pair
        sub = df[(df["ai_text"].astype(str).str.strip().str.len()>0) &
                 (df["expert_text_en"].astype(str).str.strip().str.len()>0)].copy()
        if sub.empty:
            print("No valid AI–Expert pairs found."); return
        sub["tfidf_cosine"]   = compute_tfidf_cosines(sub["ai_text"].tolist(), sub["expert_text_en"].tolist())
        sub["chrf_proxy"]     = [chrf_proxy(a,e) for a,e in zip(sub["ai_text"], sub["expert_text_en"])]
        sub["jaccard_wordset"]= [jaccard_wordset(a,e) for a,e in zip(sub["ai_text"], sub["expert_text_en"])]

        # 3) Glossary coverage column (weighted recall of EXPERT terms found in AI)
        def _cov(ai, ex): return weighted_glossary_recall(ai, ex, gloss)
        sub["glossary_coverage"] = [ _cov(a,e) for a,e in zip(sub["ai_text"], sub["expert_text_en"]) ]

        # Save clean report (and xlsx if extension is .xlsx)
        final_cols = ["song_name","ai_text","expert_text_en","tfidf_cosine","chrf_proxy","jaccard_wordset","glossary_coverage"]
        out_path = Path(args.out)
        if out_path.suffix.lower()==".xlsx":
            with pd.ExcelWriter(out_path, engine="openpyxl") as w:
                sub[final_cols].to_excel(w, sheet_name="report", index=False)
            print(f"Excel report saved: {out_path}")
        else:
            sub[final_cols].to_csv(out_path, index=False, encoding="utf-8-sig")
            print(f"CSV report saved: {out_path}")

        print("Pairs evaluated:", len(sub))
        print("Mean metrics:\n", sub[["tfidf_cosine","chrf_proxy","jaccard_wordset","glossary_coverage"]].mean().to_string())

    elif args.cmd == "compare":
        ai_text = clean_text(args.ai); ex_text = clean_text(args.expert)
        if not ai_text or not ex_text:
            print("Both --ai and --expert must be non-empty."); return

        # Base metrics
        try:
            vec = TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=1)
            X = vec.fit_transform([ai_text, ex_text])
            tfidf_cos = float(cosine_similarity(X[0], X[1])[0,0])
        except Exception: tfidf_cos = 0.0
        chrf = chrf_proxy(ai_text, ex_text)
        jacc = jaccard_wordset(ai_text, ex_text)

        # Glossary coverage (load if present)
        gloss_df = None
        p = Path(args.glossary)
        if p.exists():
            try:
                gloss_df = pd.read_csv(p, encoding="utf-8-sig")
            except Exception:
                gloss_df = None
        cov = weighted_glossary_recall(ai_text, ex_text, gloss_df)

        # Composite (weights can be tuned)
        comp = (args.w_tfidf * tfidf_cos) + (args.w_chrf * chrf) + (args.w_jacc * jacc) + (args.w_gloss * cov)

        tfidf_cos = round(tfidf_cos, 6); chrf = round(chrf, 6); jacc = round(jacc, 6); cov = round(cov, 6); comp = round(comp, 6)
        print("Comparison results (glossary-aware):")
        print(f" TF-IDF Cosine     : {tfidf_cos}")
        print(f" chrF Proxy        : {chrf}")
        print(f" Jaccard wordset   : {jacc}")
        print(f" Glossary coverage : {cov}   (weighted recall vs expert)")
        print(f" Composite score   : {comp}  (w_tfidf={args.w_tfidf}, w_chrf={args.w_chrf}, w_jacc={args.w_jacc}, w_gloss={args.w_gloss})")

        if args.save:
            out = Path(args.save); out.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([{
                "ai_text": ai_text, "expert_text_en": ex_text,
                "tfidf_cosine": tfidf_cos, "chrf_proxy": chrf, "jaccard_wordset": jacc,
                "glossary_coverage": cov, "composite": comp
            }]).to_csv(out, index=False, encoding="utf-8-sig")
            print("Saved comparison to", out)

if __name__ == "__main__":
    main()
