"""Entity-level metrics for verdict generation. ROUGE rewards boilerplate; these cannot be faked by a generic verdict.
Used by the notebook, and runnable alone:  python -m app.metrics   (scores outputs/test_predictions.csv)"""
import re
from pathlib import Path

import numpy as np

NAME_PAT = r"menyatakan terdakwa\s+(?:tersebut\s+)?(?:di\s?atas\s+)?(?:bernama\s+)?(.+?)\s+(?:tersebut|telah|tidak|terbukti|bersalah|oleh|melakukan)\b"
OFFENSE_PAT = r"melakukan tindak pidana\s+(.+?)(?:\s+\d+\s+menjatuhkan|\s+menjatuhkan|\s+sebagaimana|\s+dalam dakwaan|$)"
STOP = {"tersebut", "diatas", "di", "atas", "bernama", "terdakwa", "dan", "i", "ii", "iii", "iv", "v", "als", "alias",
        "bin", "binti", "bt", "telah", "tidak", "terbukti", "oleh", "para", "yang",
        "sebagaimana", "dakwaan", "didakwakan", "primair", "subsidair"}


def name_of(t):
    m = re.search(NAME_PAT, t)
    return m.group(1).strip() if m else ""


def name_tokens(t):
    return [x for x in re.findall(r"[a-z]+", name_of(t).lower()) if len(x) > 1 and x not in STOP]


def offense_tokens(t):
    m = re.search(OFFENSE_PAT, t)
    return [w for w in re.findall(r"[a-z]+", m.group(1))[:12] if len(w) > 2 and w not in STOP] if m else []


def offense_of(t):
    """Offense wording as written (first 12 words), for display."""
    m = re.search(OFFENSE_PAT, t)
    words = m.group(1).split()[:12] if m else []
    return "" if not words or words[0] in {"sebagaimana", "yang", "dalam"} else " ".join(words)


def outcome_of(t):
    if re.search(r"\btidak terbukti\b|\bmembebaskan\b|\bbebas\b", t): return "acquit"
    if re.search(r"\blepas dari (?:segala )?tuntutan\b|\bonslag\b", t): return "release"
    if re.search(r"\bterbukti\b", t): return "guilty"
    return None


def months_of(t):
    seg = re.search(r"penjara selama\s+(.{0,60})", t)
    t = seg.group(1) if seg else t
    y = re.search(r"(\d+)\s+(?:\w+\s+)?tahun", t); mo = re.search(r"(\d+)\s+(?:\w+\s+)?bulan", t)
    return None if not (y or mo) else (12 * int(y.group(1)) if y else 0) + (int(mo.group(1)) if mo else 0)


def _f1(a, b):
    a, b = set(a), set(b); hit = len(a & b)
    if not hit: return 0.0
    p, r = hit / len(a), hit / len(b); return 2 * p * r / (p + r)


def name_f1(pred, ref): return _f1(name_tokens(pred), name_tokens(ref))
def offense_f1(pred, ref): return _f1(offense_tokens(pred), offense_tokens(ref))


def entity_acc(preds, refs):
    nan = float("nan"); mean = lambda x: float(np.mean(x)) if len(x) else nan
    ok = [i for i, r in enumerate(refs) if name_tokens(r)]
    nf = [name_f1(preds[i], refs[i]) for i in ok]
    oc = [i for i, r in enumerate(refs) if outcome_of(r)]
    of = [i for i, r in enumerate(refs) if offense_tokens(r)]
    s_ok = [i for i, r in enumerate(refs) if months_of(r) is not None]
    both = [i for i in s_ok if months_of(preds[i]) is not None]
    err = {i: abs(months_of(preds[i]) - months_of(refs[i])) for i in both}
    return dict(
        name_acc=mean([x >= 0.8 for x in nf]), name_f1=mean(nf),
        outcome_acc=mean([outcome_of(preds[i]) == outcome_of(refs[i]) for i in oc]),
        offense_f1=mean([offense_f1(preds[i], refs[i]) for i in of]),
        sentence_acc=mean([months_of(preds[i]) == months_of(refs[i]) for i in s_ok]),
        sentence_within6m=mean([i in err and err[i] <= 6 for i in s_ok]),
        sentence_mae_months=mean(list(err.values())),
    )


if __name__ == "__main__":
    import pandas as pd
    path = Path(__file__).resolve().parent.parent / "outputs" / "test_predictions.csv"
    p = pd.read_csv(path).fillna("")
    for k, v in entity_acc(p.fine_tuned.tolist(), p.reference.tolist()).items():
        print(f"{k:22s} {v:.3f}")
