"""Shared preprocessing + inference for training (notebook) and serving (web demo).
Keeping this in ONE place guarantees the demo feeds the model exactly what it saw in training."""
import json
import re
import time
from pathlib import Path

from bs4 import BeautifulSoup

from app.metrics import NAME_PAT, months_of, name_of, offense_of, outcome_of

# Sections of an Indonesian court decision (chronological order)
SECTIONS = [
    "kepala_putusan", "identitas", "riwayat_penahanan", "riwayat_perkara",
    "riwayat_dakwaan", "fakta", "fakta_hukum", "riwayat_tuntutan",
    "pertimbangan_hukum", "amar_putusan", "penutup",
]
# Tags that, if present, hold a human-written summary (used as the target when available)
REFERENCE_TAGS = ["ringkasan", "ringkasan_putusan", "abstrak"]

# (section, word budget). Every section gets a slice of the model input, so the model sees the
# whole case instead of only the first N tokens. 'fakta' is used when 'fakta_hukum' is empty.
SOURCE_BUDGET = {
    "identitas": 60,
    "riwayat_dakwaan": 150,
    "fakta_hukum": 150,
    "riwayat_tuntutan": 80,
    "pertimbangan_hukum": 250,
}


# For these sections the important facts (who, what charge, what demand) come first: keep the head only.
HEAD_ONLY = {"identitas", "riwayat_dakwaan", "riwayat_tuntutan"}


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def trim(text: str, n_words: int) -> str:
    """Keep the first 2/3 and last 1/3 of the budget (conclusions usually sit at the end)."""
    words = text.split()
    if len(words) <= n_words:
        return text
    head = int(n_words * 2 / 3)
    tail = n_words - head
    return " ".join(words[:head]) + " ... " + " ".join(words[-tail:])


def normalize_like_dataset(text: str) -> str:
    """indo-law text is lowercase with punctuation removed; mimic that for pasted plain text."""
    return clean_text(re.sub(r"[^\w\s]", " ", text.lower()))


def _join_spaced_letters(m):
    letters = m.group(0).replace(" ", "")
    return letters if 4 <= len(letters) <= 14 else m.group(0)   # names only; leave long garbage runs alone


def clean_summary(text: str) -> str:
    """Tidy model output: drop the stitched tail, re-join letter-spaced names, drop a dangling item number."""
    text = text.split("...")[0].strip()          # old training targets were head + ' ... ' + tail
    text = re.sub(r"\b(?:[a-z] )+[a-z]\b", _join_spaced_letters, text)   # 'i r i a l a n i' -> 'irialani'
    return re.sub(r"\s+\d+\s*$", "", text)



_NUM = r"(?:satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh|sebelas)"
_LOW = {"als", "alias", "bin", "binti", "bt", "dan", "di"}


def _title_name(name: str) -> str:
    return " ".join(w if w in _LOW else w.capitalize() for w in name.split())


def _tidy_item(t: str) -> str:
    t = re.sub(rf"\b(\d+)\s+({_NUM}(?:\s+(?:belas|puluh)(?:\s+{_NUM})?)?)\s+(tahun|bulan|hari)\b", r"\1 (\2) \3", t)
    t = re.sub(r"\brp\s+(\d{1,3}(?:\s\d{3})*)\s+((?:[a-z]+\s){1,6}?)rupiah\b",
               lambda m: f"Rp{m.group(1).replace(' ', '.')} ({m.group(2).strip()} rupiah)", t)
    t = re.sub(r"\brp\s+(\d{1,3}(?:\s\d{3})+)\b", lambda m: "Rp" + m.group(1).replace(" ", "."), t)
    m = re.search(NAME_PAT, t)
    if m:
        t = t[:m.start(1)] + _title_name(m.group(1)) + t[m.end(1):]
    return t[:1].upper() + t[1:]


def split_items(text: str) -> list:
    """'mengadili 1 menyatakan ... 2 menjatuhkan ...' -> ['menyatakan ...', 'menjatuhkan ...'].
    A number only starts a new item if it is the next one in sequence AND is followed by a verb."""
    t = re.sub(r"^\s*mengadili\s*:?\s*", "", text.strip())
    starts, pos, n = [], 0, 1
    while True:
        m = re.compile(rf"(?:(?<=\s)|^){n}\s+(?=me[a-z]+)").search(t, pos)
        if not m:
            break
        starts.append((m.start(), m.end())); pos = m.end(); n += 1
    if not starts:
        return [t] if t else []
    items = [t[:starts[0][0]].strip()] if t[:starts[0][0]].strip() else []
    for k, (_, end) in enumerate(starts):
        nxt = starts[k + 1][0] if k + 1 < len(starts) else len(t)
        items.append(t[end:nxt].strip())
    return [i for i in items if i]


def key_facts(text: str) -> dict:
    facts = {}
    if name_of(text):
        facts["defendant"] = _title_name(name_of(text))
    oc = outcome_of(text)
    if oc:
        facts["outcome"] = {"guilty": "Guilty (terbukti bersalah)", "acquit": "Acquitted (tidak terbukti)",
                            "release": "Released from charges (lepas)"}[oc]
    if offense_of(text):
        facts["offense"] = offense_of(text).capitalize()
    mo = months_of(text)
    if mo:
        y, m = divmod(mo, 12)
        facts["term"] = " ".join(x for x in [f"{y} tahun" if y else "", f"{m} bulan" if m else ""] if x)
    return facts


def format_verdict(text: str) -> dict:
    items = [_tidy_item(i) for i in split_items(text)]
    items = [i + (";" if k < len(items) - 1 else ".") if not i.endswith((".", ";")) else i for k, i in enumerate(items)]
    return {"heading": "Mengadili", "items": items, "key_facts": key_facts(text)}


def plain_text_to_sections(text: str) -> dict:
    """Best-effort sectioning of pasted full text, so it looks like the training input.
    Removes the verdict (the model was trained WITHOUT seeing it) and splits on typical phrases."""
    t = normalize_like_dataset(text)
    t = re.sub(r"\bm e n g a d i l i\b", "mengadili", t)      # PDF text often letter-spaces this heading
    verdict = list(re.finditer(r"\bmengadili\b(?=\s+(?:\d+|menyatakan|dalam|menolak|membebaskan|mengabulkan)\b)", t))
    if verdict:
        t = t[:verdict[-1].start()]
    def find(pattern, start=0):
        m = re.search(pattern, t[start:])
        return start + m.start() if m else None
    i_dak = find(r"\bdidakwa\b")
    if i_dak is None:
        return {}
    i_dak = t.rfind(" menimbang", 0, i_dak) + 1 if t.rfind(" menimbang", 0, i_dak) >= 0 else i_dak
    i_tun = find(r"\bpenuntut umum\b.{0,300}?\bmenuntut\b", i_dak)
    i_fak = find(r"\bfakta hukum\b|\bdiperoleh fakta\b", i_tun or i_dak)
    if i_fak is not None:
        i_fak = t.rfind(" menimbang", 0, i_fak) + 1 if t.rfind(" menimbang", 0, i_fak) >= 0 else i_fak
    i_per = find(r"\bmenimbang bahwa (?:terdakwa )?(?:telah )?didakwa\b", i_fak) if i_fak is not None else None
    i_id = find(r"\bnama lengkap\b") or 0
    marks = [("identitas", i_id), ("riwayat_dakwaan", i_dak), ("riwayat_tuntutan", i_tun),
             ("fakta_hukum", i_fak), ("pertimbangan_hukum", i_per if i_per is not None else (i_fak or i_tun or i_dak))]
    marks = [(n, i) for n, i in marks if i is not None]
    marks.sort(key=lambda x: x[1])
    secs = {}
    for k, (name, i) in enumerate(marks):
        j = marks[k + 1][1] if k + 1 < len(marks) else len(t)
        secs[name] = t[i:j].strip()
    return secs


def looks_like_xml(text: str) -> bool:
    return text.lstrip().startswith("<")


def parse_xml_string(xml: str) -> dict:
    soup = BeautifulSoup(xml, "xml")
    root = soup.find("putusan")
    sections = {}
    for name in SECTIONS:
        # skip tags nested inside another section tag, otherwise their text is counted twice
        tags = [t for t in soup.find_all(name)
                if not any(p.name in SECTIONS for p in t.parents)]
        sections[name] = " ".join(clean_text(t.get_text(" ")) for t in tags)
    reference = ""
    for name in REFERENCE_TAGS:
        tag = soup.find(name)
        if tag:
            reference = clean_text(tag.get_text(" "))
            break
    return {
        "metadata": dict(root.attrs) if root else {},
        "sections": sections,
        "reference": reference,
        "raw_text": clean_text(soup.get_text(" ")),
    }


def build_source(sections: dict, budget: dict = None) -> str:
    budget = budget or SOURCE_BUDGET
    parts = []
    for name, n in budget.items():
        text = sections.get(name, "")
        if not text and name == "fakta_hukum":
            text = sections.get("fakta", "")
        if text:
            body = " ".join(text.split()[:n]) if name in HEAD_ONLY else trim(text, n)
            parts.append(f"[{name.replace('_', ' ').upper()}] {body}")
    return "\n".join(parts)


class Summarizer:
    def __init__(self, model_dir: str, device: str = None):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        if not Path(model_dir).exists():  # not a local folder -> treat as a Hugging Face Hub repo id
            from huggingface_hub import snapshot_download
            model_dir = snapshot_download(model_dir)
        self.dir = Path(model_dir)
        self.cfg = json.loads((self.dir / "pipeline_config.json").read_text(encoding="utf-8"))
        self.tok = AutoTokenizer.from_pretrained(self.dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.dir).eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def prepare(self, text: str):
        """XML decision -> budgeted multi-section source. Plain text -> head/tail trim."""
        meta = {}
        if looks_like_xml(text):
            doc = parse_xml_string(text)
            meta = doc["metadata"]
            exclude = set(self.cfg.get("exclude_sections", []))
            secs = {k: v for k, v in doc["sections"].items() if k not in exclude}
            if any(secs.values()):
                return build_source(secs, self.cfg["source_budget"]), meta, True
            text = doc["raw_text"]
        secs = plain_text_to_sections(text)
        exclude = set(self.cfg.get("exclude_sections", []))
        secs = {k: v for k, v in secs.items() if k not in exclude}
        if sum(1 for k in ("riwayat_dakwaan", "riwayat_tuntutan", "pertimbangan_hukum") if secs.get(k)) >= 2:
            return build_source(secs, self.cfg["source_budget"]), meta, True
        total = sum(self.cfg["source_budget"].values())
        return trim(normalize_like_dataset(text), total), meta, False

    def summarize(self, text: str, num_beams: int = None, max_new_tokens: int = None) -> dict:
        t0 = time.time()
        source, meta, structured = self.prepare(text)
        enc = self.tok(source, max_length=self.cfg["max_source_len"], truncation=True,
                       return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(
                **enc,
                num_beams=num_beams or self.cfg["num_beams"],
                max_new_tokens=max_new_tokens or self.cfg["max_new_tokens"],
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        summary = clean_summary(self.tok.decode(out[0], skip_special_tokens=True).strip())
        return {
            "summary": summary,
            **format_verdict(summary),
            "input_words": len(text.split()),
            "model_input_words": len(source.split()),
            "structured_xml": structured,
            "metadata": meta,
            "seconds": round(time.time() - t0, 2),
        }
