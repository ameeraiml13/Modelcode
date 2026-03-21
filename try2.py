# try2.py — Glossary-aware Cultural Translation Evaluator (3-input, single score)
# ------------------------------------------------------------------------------
# What’s new vs previous:
#  • Sentence-level KN↔EN mapping (not whole-row), with greedy alignment
#  • PMI-based association weights (specific > generic)
#  • Filters to reduce noise (min lengths / min frequency)
#  • Same clean, single-score accuracy for eval/compare
#
# Commands:
#   Build glossary + map only:
#     python try2.py build --xlsx "FolkDatasetUpdated.xlsx" --glossary_out "folk_glossary.csv" --map_out "folk_map.csv"
#
#   Evaluate whole sheet (single-score report + builds glossary/map):
#     python try2.py eval --xlsx "FolkDatasetUpdated.xlsx" --out "translation_accuracy_clean.xlsx" --glossary_out "folk_glossary.csv" --map_out "folk_map.csv"
#
#   Compare one song (3 inputs; multiline-safe via *_file):
#     python try2.py compare --kn_file "kn.txt" --ai_file "ai.txt" --expert_file "expert.txt" --map "folk_map.csv" --save "comparison_result.xlsx"
#     # or pass --kn/--ai/--expert inline (single line)
# ------------------------------------------------------------------------------

import argparse, math, re, pathlib
from collections import Counter, defaultdict
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
Path=pathlib.Path
# ----------------------------
# Cleaning / tokenizers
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

WORD_RE_EN = re.compile(r"[A-Za-z']+")
WORD_RE_KN = re.compile(r"[\u0C80-\u0CFF]+")

def tokenize_en(text: str) -> List[str]:
    if text is None: return []
    return [t.lower() for t in WORD_RE_EN.findall(str(text)) if t and t.lower() not in EN_STOP]

def tokenize_kn(text: str) -> List[str]:
    if text is None: return []
    return [t for t in WORD_RE_KN.findall(str(text)) if t]

# ----------------------------
# Sheet loader (robust headers)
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
    target = "Sheet2" if "Sheet2" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(xlsx_path, sheet_name=target)
    df = df.rename(columns={c: _make_colmap(df.columns).get(c, _keyify(c)) for c in df.columns})

    # ensure canonical names exist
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
        if k in alias_to_std and c != alias_to_std[k]: second[c] = alias_to_std[k]
    if second: df = df.rename(columns=second)

    required = {"song_name","source_kn_lyrics","ai_en_from_lyrics","manual_kn_transcription","google_en_from_manual"}
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError("Missing columns: " + ", ".join(missing))

    df["song_name"]       = df["song_name"].map(clean_text)
    df["kn_text"]         = (df["source_kn_lyrics"].fillna("") + "\n" + df["manual_kn_transcription"].fillna("")).map(clean_text)
    df["ai_text"]         = df["ai_en_from_lyrics"].map(clean_text)
    df["expert_text_en"]  = df["google_en_from_manual"].map(clean_text)
    return df

# ----------------------------
# Metrics (semantic / lexical)
# ----------------------------
def tfidf_cosine(a: str, b: str) -> float:
    a, b = clean_text(a), clean_text(b)
    if not a or not b: return 0.0
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=1)
    X = vec.fit_transform([a, b])
    return float(cosine_similarity(X[0], X[1])[0,0])

def jaccard_wordset(a: str, b: str) -> float:
    A = set(tokenize_en(a)); B = set(tokenize_en(b))
    if not A and not B: return 0.0
    return len(A & B) / max(1, len(A | B))

def chrf_proxy(hyp: str, ref: str, min_n=3, max_n=6) -> float:
    hyp, ref = clean_text(hyp), clean_text(ref)
    if not hyp or not ref:
        return 0.0
    def ngram_counts(s, n):
        return Counter([s[i:i+n] for i in range(len(s)-n+1)]) if len(s) >= n else Counter()
    total_prec = total_rec = count = 0.0
    for n in range(min_n, max_n+1):
        h = ngram_counts(hyp, n); r = ngram_counts(ref, n)
        overlap = sum((h & r).values())
        prec = overlap / (sum(h.values()) or 1)
        rec  = overlap / (sum(r.values()) or 1)
        total_prec += prec; total_rec += rec; count += 1
    return float((total_prec + total_rec) / (2 * count)) if count else 0.0


# ----------------------------
# Glossary
# ----------------------------
def _top_terms(series: pd.Series, tok_fn, lang: str, top_k: int = 500) -> pd.DataFrame:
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
    maxf = max(1, g["freq"].max()) if not g.empty else 1
    g["lang"] = lang
    g["weight"] = g["idf_like"] * (1.0 + g["freq"]/maxf)
    return g[["term","freq","docfreq","idf_like","lang","weight"]]

# ----------------------------
# Sentence helpers & alignment
# ----------------------------
def _split_sentences(text: str) -> List[str]:
    text = clean_text(text)
    parts = re.split(r'[.!?;\n]+', text)
    return [p.strip() for p in parts if p.strip()]

def _sent_tokens_en(s: str) -> set:
    return set(tokenize_en(s))

def _sent_tokens_kn(s: str) -> set:
    return set(tokenize_kn(s))

def _greedy_align_kn_to_en(kn_sents: List[str], en_sents: List[str]) -> List[Tuple[set, set]]:
    """
    For each Kannada sentence, pick the English sentence with maximum token overlap (Jaccard)
    against ALL English sentences. Greedy, no reuse penalty (dataset is small).
    Returns list of (kn_tokens_set, en_tokens_set) pairs.
    """
    en_tok = [ _sent_tokens_en(s) for s in en_sents ]
    pairs = []
    for ks in kn_sents:
        kt = _sent_tokens_kn(ks)
        if not kt: 
            continue
        best_j = 0.0; best_et = set()
        for et in en_tok:
            if not et: 
                continue
            j = len(et & {x.lower() for x in tokenize_en(" ".join(kt))}) / max(1, len(et | {x.lower() for x in tokenize_en(" ".join(kt))}))
            if j > best_j:
                best_j, best_et = j, et
        # fallback: if nothing matched, just take union of all EN tokens for weak alignment
        if not best_et and en_tok:
            best_et = set().union(*en_tok)
        if best_et:
            pairs.append((kt, best_et))
    return pairs

# ----------------------------
# Bilingual mapping (sentence-level + PMI)
# ----------------------------
def build_bilingual_map(df: pd.DataFrame, top_k_each=8,
                        min_kn_len=2, min_en_len=2, min_freq=2) -> pd.DataFrame:
    """
    Build KN→EN association using sentence-level greedy alignment + PMI.
    Returns: kn_term, en_term, freq, pmi, assoc_weight
    """
    kn_df = Counter()  # sentence DF for KN
    en_df = Counter()  # sentence DF for EN
    co_df = Counter()  # co-DF for (KN, EN)
    S = 0              # number of aligned sentence pairs counted

    for _, row in df.iterrows():
        kn_sents = _split_sentences(row.get("kn_text",""))
        en_sents = _split_sentences((row.get("ai_text","") or "") + " " + (row.get("expert_text_en","") or ""))
        if not kn_sents or not en_sents:
            continue

        pairs = _greedy_align_kn_to_en(kn_sents, en_sents)
        for kt, et in pairs:
            # length filters
            kt = {t for t in kt if len(t) >= min_kn_len}
            et = {t for t in et if len(t) >= min_en_len}
            if not kt or not et:
                continue
            S += 1
            for k in kt: kn_df[k] += 1
            for e in et: en_df[e] += 1
            for k in kt:
                for e in et:
                    co_df[(k, e)] += 1

    if S == 0 or not co_df:
        return pd.DataFrame(columns=["kn_term","en_term","freq","pmi","assoc_weight"])

    rows = []
    for (kt, et), f_xy in co_df.items():
        if f_xy < min_freq:
            continue
        f_x = kn_df[kt]
        f_y = en_df[et]
        # add-one smoothing
        p_xy = (f_xy + 1) / (S + 1)
        p_x  = (f_x  + 1) / (S + 1)
        p_y  = (f_y  + 1) / (S + 1)
        pmi = math.log(p_xy / (p_x * p_y))
        rows.append({"kn_term": kt, "en_term": et, "freq": f_xy, "pmi": pmi})

    if not rows:
        return pd.DataFrame(columns=["kn_term","en_term","freq","pmi","assoc_weight"])

    m = pd.DataFrame(rows)
    # assoc_weight: combine normalized PMI (70%) + frequency strength (30%)
    pmi_min, pmi_max = m["pmi"].min(), m["pmi"].max()
    m["assoc_weight"] = (m["pmi"] - pmi_min) / (pmi_max - pmi_min + 1e-9)
    m["assoc_weight"] = 0.7 * m["assoc_weight"] + 0.3 * (m["freq"] / (m["freq"].max() or 1))

    # top-K per Kannada term
    m = m.sort_values(["kn_term","assoc_weight"], ascending=[True, False])
    m = m.groupby("kn_term").head(top_k_each).reset_index(drop=True)
    return m[["kn_term","en_term","freq","pmi","assoc_weight"]]

# ----------------------------
# Cultural recall (KN→EN map checked vs Expert, and matched by AI)
# ----------------------------
def cultural_recall(kn_input: str, ai_en: str, ex_en: str, map_df: pd.DataFrame, top_per_kn=3) -> float:
    if map_df is None or map_df.empty: return 0.0
    ai_set = set(tokenize_en(ai_en))
    ex_set = set(tokenize_en(ex_en))
    kn_terms = set(tokenize_kn(kn_input))
    if not kn_terms: return 0.0

    m = map_df[map_df["kn_term"].isin(kn_terms)].copy()
    if m.empty: return 0.0
    # take top-N expected EN per KN
    m = m.sort_values(["kn_term","assoc_weight"], ascending=[True, False])
    m = m.groupby("kn_term").head(top_per_kn)

    # Only EN terms that appear in the EXPERT meaning are considered "relevant"
    m = m[m["en_term"].isin(ex_set)]
    if m.empty: return 0.0

    den = m["assoc_weight"].sum()
    if den <= 0: return 0.0
    num = m[m["en_term"].isin(ai_set)]["assoc_weight"].sum()
    return float(num) / float(den)

# ----------------------------
# Final single accuracy
# ----------------------------
def final_accuracy(kn_text: str, ai_text: str, expert_text: str,
                   weights: Tuple[float,float,float], map_df: pd.DataFrame) -> float:
    w_sem, w_lex, w_cult = weights   # e.g., (0.5, 0.2, 0.3)
    sem = tfidf_cosine(ai_text, expert_text)
    lex = jaccard_wordset(ai_text, expert_text)
    cult = cultural_recall(kn_text, ai_text, expert_text, map_df)
    return float(w_sem*sem + w_lex*lex + w_cult*cult)

# ----------------------------
# CLI
# ----------------------------
def main():
    ap = argparse.ArgumentParser(description="Kannada Folk Cultural Translation Evaluator (sentence-level mapping, single score)")
    subp = ap.add_subparsers(dest="cmd", required=True)

    # build
    b = subp.add_parser("build", help="Build glossary + KN→EN map")
    b.add_argument("--xlsx", required=True)
    b.add_argument("--glossary_out", required=True)
    b.add_argument("--map_out", required=True)
    b.add_argument("--min_freq", type=int, default=2)
    b.add_argument("--top_k_each", type=int, default=8)

    # eval
    e = subp.add_parser("eval", help="Evaluate all rows (single score) and build glossary/map")
    e.add_argument("--xlsx", required=True)
    e.add_argument("--out", required=True)  # .xlsx or .csv
    e.add_argument("--glossary_out", default="folk_glossary.csv")
    e.add_argument("--map_out", default="folk_map.csv")
    e.add_argument("--min_freq", type=int, default=2)
    e.add_argument("--top_k_each", type=int, default=8)
    e.add_argument("--w_sem", type=float, default=0.5)
    e.add_argument("--w_lex", type=float, default=0.2)
    e.add_argument("--w_cult", type=float, default=0.3)

    # compare (manual 3-input)
    # --- inside main(), parser setup ---
    c = subp.add_parser("compare", help="Compare one song with Kannada + AI EN + Expert EN")
    c.add_argument("--kn", required=True, help="Kannada text OR path to a .txt file")
    c.add_argument("--ai", required=True, help="AI English text OR path to a .txt file")
    c.add_argument("--expert", required=True, help="Expert English text OR path to a .txt file")
    c.add_argument("--glossary", default=None, help="Path to glossary CSV (optional)")
    c.add_argument("--map", default=None, help="Path to Kannada–English map CSV (optional)")
    c.add_argument("--save", default=None, help="Optional output path (.csv or .xlsx)")
    c.add_argument("--w_sem", type=float, default=0.5)
    c.add_argument("--w_lex", type=float, default=0.2)
    c.add_argument("--w_cult", type=float, default=0.3)

    


    args = ap.parse_args()

    if args.cmd == "build":
        df = load_sheet2(args.xlsx)
        # Glossaries (optional; useful for reporting)
        kn_gloss = _top_terms(df["kn_text"], tokenize_kn, "kn", top_k=500)
        en_gloss = _top_terms((df["ai_text"].fillna("") + " " + df["expert_text_en"].fillna("")),
                              tokenize_en, "en", top_k=500)
        gloss = pd.concat([kn_gloss, en_gloss], ignore_index=True).drop_duplicates(subset=["term","lang"])
        # Sentence-level mapping
        mapping = build_bilingual_map(df, top_k_each=args.top_k_each, min_freq=args.min_freq)

        Path(args.glossary_out).parent.mkdir(parents=True, exist_ok=True)
        gloss.to_csv(args.glossary_out, index=False, encoding="utf-8-sig")
        Path(args.map_out).parent.mkdir(parents=True, exist_ok=True)
        mapping.to_csv(args.map_out, index=False, encoding="utf-8-sig")

        print(f"Glossary saved: {args.glossary_out}  |  KN terms: {len(kn_gloss)}  EN terms: {len(en_gloss)}  TOTAL: {len(gloss)}")
        print(f"KN→EN map saved: {args.map_out}  |  rows: {len(mapping)}")

    elif args.cmd == "eval":
     df = load_sheet2(args.xlsx)

    # Build & save glossary + map (unchanged behavior)
     kn_gloss = _top_terms(df["kn_text"], tokenize_kn, "kn", top_k=500)
     en_gloss = _top_terms((df["ai_text"].fillna("") + " " + df["expert_text_en"].fillna("")),
                          tokenize_en, "en", top_k=500)
     gloss = pd.concat([kn_gloss, en_gloss], ignore_index=True).drop_duplicates(subset=["term","lang"])
     mapping = build_bilingual_map(df, top_k_each=args.top_k_each, min_freq=args.min_freq)

     Path(args.glossary_out).parent.mkdir(parents=True, exist_ok=True)
     gloss.to_csv(args.glossary_out, index=False, encoding="utf-8-sig")
     Path(args.map_out).parent.mkdir(parents=True, exist_ok=True)
     mapping.to_csv(args.map_out, index=False, encoding="utf-8-sig")
     print(f"Glossary saved: {args.glossary_out} | Map saved: {args.map_out}")

    # Keep only rows having all three inputs
     sub = df[(df["ai_text"].str.strip().str.len()>0) &
             (df["expert_text_en"].str.strip().str.len()>0) &
             (df["kn_text"].str.strip().str.len()>0)].copy()
     if sub.empty:
        print("No valid rows with KN + AI + Expert."); 
        return

    # --- compute previous 3 metrics ---
     sub["tfidf_cosine"]    = [tfidf_cosine(a, e) for a, e in zip(sub["ai_text"], sub["expert_text_en"])]
     sub["chrf_proxy"]      = [chrf_proxy(a, e)   for a, e in zip(sub["ai_text"], sub["expert_text_en"])]
     sub["jaccard_wordset"] = [jaccard_wordset(a, e) for a, e in zip(sub["ai_text"], sub["expert_text_en"])]

    # --- single final accuracy (semantic + lexical + cultural) ---
     w = (args.w_sem, args.w_lex, args.w_cult)
     sub["final_accuracy"] = [
        final_accuracy(kn, a, e, w, mapping) 
        for kn, a, e in zip(sub["kn_text"], sub["ai_text"], sub["expert_text_en"])
     ]

    # --- clean report with requested columns ---
     final_cols = [
        "song_name",
        "ai_text",
        "expert_text_en",
        "tfidf_cosine",
        "chrf_proxy",
        "jaccard_wordset",
        "final_accuracy",
     ]
     outp = Path(args.out)
     if outp.suffix.lower()==".xlsx":
        with pd.ExcelWriter(outp, engine="openpyxl") as wri:
            sub[final_cols].to_excel(wri, sheet_name="report", index=False)
        print(f"Excel report saved: {outp}")
     else:
        sub[final_cols].to_csv(outp, index=False, encoding="utf-8-sig")
        print(f"CSV report saved: {outp}")

     print("Pairs evaluated:", len(sub))
     print("Mean metrics:\n", sub[["tfidf_cosine","chrf_proxy","jaccard_wordset","final_accuracy"]].mean().to_string())

    elif args.cmd == "compare":
    # Accept either raw text or a path; if path exists, read file
     def _as_text(value: str) -> str:
        from pathlib import Path
        if not value:
            return ""
        p = Path(value)
        if p.exists() and p.is_file():
            try:
                return p.read_text(encoding="utf-8")
            except Exception:
                # fallback encoding
                return p.read_text(errors="ignore")
        return value

    kn = clean_text(_as_text(args.kn))
    ai = clean_text(_as_text(args.ai))
    ex = clean_text(_as_text(args.expert))

    if not (kn and ai and ex):
        print("Need all three inputs (Kannada, AI EN, Expert EN). Each may be raw text or a path to a .txt file.")
        return

    # Load map if present (improves cultural recall)
    map_df = None
    if args.map:
        try:
            from pathlib import Path
            if Path(args.map).exists():
                map_df = pd.read_csv(args.map, encoding="utf-8-sig")
        except Exception:
            map_df = None

    # Optional: load glossary (not required for final score, kept for display if you want)
    gloss_df = None
    if args.glossary:
        try:
            from pathlib import Path
            if Path(args.glossary).exists():
                gloss_df = pd.read_csv(args.glossary, encoding="utf-8-sig")
        except Exception:
            gloss_df = None

    # Show the three base metrics too
    sem = tfidf_cosine(ai, ex)
    lex = jaccard_wordset(ai, ex)

    # chrF helper (ensure function exists in your file; if not, add it as earlier)
    try:
        cfr = chrf_proxy(ai, ex)
    except NameError:
        # minimal inline chrF proxy if you didn't paste the function yet
        from collections import Counter
        def _chrf(hyp, ref, min_n=3, max_n=6):
            hyp, ref = clean_text(hyp), clean_text(ref)
            if not hyp or not ref: return 0.0
            def ngram_counts(s, n):
                return Counter([s[i:i+n] for i in range(len(s)-n+1)]) if len(s) >= n else Counter()
            tp = tr = 0.0; cnt = 0
            for n in range(min_n, max_n+1):
                h = ngram_counts(hyp, n); r = ngram_counts(ref, n)
                overlap = sum((h & r).values())
                prec = overlap / (sum(h.values()) or 1)
                rec  = overlap / (sum(r.values()) or 1)
                tp += prec; tr += rec; cnt += 1
            return float((tp+tr)/(2*cnt)) if cnt else 0.0
        cfr = _chrf(ai, ex)

    # Cultural recall via map
    acc_final = final_accuracy(kn, ai, ex, (args.w_sem, args.w_lex, args.w_cult), map_df)

    print("Comparison results:")
    print(f" TF-IDF Cosine : {sem:.6f}")
    print(f" chrF Proxy    : {cfr:.6f}")
    print(f" Jaccard words : {lex:.6f}")
    print(f" Final Accuracy: {acc_final:.6f}")

    # Save if requested
    if args.save:
        out = Path(args.save); out.parent.mkdir(parents=True, exist_ok=True)
        row = pd.DataFrame([{
            "song_name": kn,
            "ai_text": ai,
            "expert_text_en": ex,
            "tfidf_cosine": sem,
            "chrf_proxy": cfr,
            "jaccard_wordset": lex,
            "final_accuracy": acc_final
        }])
        if out.suffix.lower() == ".xlsx":
            with pd.ExcelWriter(out, engine="openpyxl") as wri:
                row.to_excel(wri, sheet_name="compare", index=False)
        else:
            row.to_csv(out, index=False, encoding="utf-8-sig")
        print("Saved comparison to", out)


if __name__ == "__main__":
    main()
