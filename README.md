# Court Verdict Generation (Indonesian)

Deep Learning project, BINUS University. We fine-tune an Indonesian T5 model to **generate the verdict (*amar putusan*) of a criminal court decision from the rest of the case file**, and ship it as a small local web demo.

| | |
|---|---|
| **Task** | Legal judgment prediction as text generation: case file without its verdict → verdict wording |
| **Input** | Charges, facts, prosecutor's demand and judges' reasoning (indo-law XML, or pasted text) |
| **Output** | The verdict: who is convicted or acquitted, of what, and (usually) the prison term |
| **Model** | `LazarusNLP/IndoNanoT5-base-IndoSum` (T5, about 248M parameters, Indonesian-only vocabulary), fine-tuned on court decisions |
| **Metrics** | ROUGE, plus entity metrics ROUGE cannot fake: defendant name, outcome, offense, prison term |
| **Demo** | FastAPI backend and a single-page web UI |

**Team**
- Albert Christian Yang - 2802436976
- Alvaro Chandra - 2802427536
- Johan Hendrawan - 2802434586

---

<<<<<<< HEAD
## 1. Why verdict generation (and not summarization)

Our first plan was to summarize decisions. The dataset we use (indo-law) was built for classifying punishment and **contains no human-written summaries**, so a summarizer would have nothing to learn from and nothing to be scored against. The verdict, however, is in every document, and it is the dataset's own ground truth. So the task is:

- **Input:** the case file with the **`amar_putusan` section removed**. If it stayed in, the model could simply copy the answer.
- **Target:** the first 500 words of the real `amar_putusan` (the `target` reference text).
- **Evaluation:** compare the generated verdict with the real one.

## 2. Dataset: indo-law
=======
## 1. Dataset: indo-law
>>>>>>> 3ae9b4dae9cf0f55fca55e4787899442fda7317d

From the University of Indonesia IR-NLP group: <https://github.com/ir-nlp-csui/indo-law>

| Property | Value |
|---|---|
| Documents | 22,630 general criminal case decisions |
| Format | XML, one file per decision, in the `dataset/` folder |
| Text | Clean text extracted from PDFs on the [Indonesian Supreme Court decision site](https://putusan3.mahkamahagung.go.id/). **Lowercase, punctuation removed.** |
| Annotation | 11 sections tagged inside a root `<putusan>` element |

**Sections:** `kepala_putusan`, `identitas` (defendant), `riwayat_penahanan`, `riwayat_perkara`, `riwayat_tuntutan` (prosecutor's demand), `riwayat_dakwaan` (indictment), `fakta`, `fakta_hukum`, `pertimbangan_hukum` (judges' reasoning), `amar_putusan` (verdict), `penutup`.

### Getting the data
```bash
git clone https://github.com/ir-nlp-csui/indo-law.git
# copy its dataset/ folder into the root of this project
```
> **Do not commit the dataset to this repo.** The authors do not allow public re-sharing of a copy without permission. `dataset/` and `*.xml` are in `.gitignore`.

## 2. Pipeline

```mermaid
flowchart LR
  A[indo-law XML] --> B[Parse sections]
  B --> C["Input: full key sections, WITHOUT amar_putusan"]
  B --> D["Target: first 500 words of amar_putusan"]
  C --> E[Dedupe + 80/10/10 split]
  D --> E
  E --> F[Baselines]
  E --> G[Fine-tune IndoNanoT5-IndoSum]
  G --> H[Evaluate on held-out test set]
  F --> H
  H --> I[Export model + metrics + report]
  I --> J[FastAPI + web demo]
```

Everything lives in **`main.ipynb`** (repo root), run top to bottom.

**Input sections (no budget, no cap).** The model reads these sections **in full**, with no word budget and no source token limit: `identitas`, `riwayat_dakwaan`, `fakta_hukum` (falls back to `fakta`), `riwayat_tuntutan`, `pertimbangan_hukum`. No `QUICK_TEST` cap: the notebook trains on the full dataset.

**Training**

| Setting | Value |
|---|---|
| Base model | `LazarusNLP/IndoNanoT5-base-IndoSum` (IndoNanoT5, already fine-tuned for Indonesian news summarization) |
| Max source / target length | no cap / 1024 tokens (target: 500 words) |
| Epochs, effective batch size | 20 with early stopping (patience 3), 16 (1 per step, 16 accumulation steps) |
| Optimizer, learning rate | Fused AdamW, 3e-4 (weight decay 0.01) |
| Precision | bf16 if supported, else fp32 (T5-family models overflow in fp16) |
| Generation | 4 beams, no repeated trigrams, up to 1024 new tokens |
| Split, seed | 80/10/10, 42 |
| Quick test | `QUICK_TEST = False` — full dataset |

## 3. Evaluation

Every system is scored on the same held-out test decisions (first 200 of the test split):

| System | What it is |
|---|---|
| Lead-100 / Tail-100 | First / last 100 words of the model input |
| Constant typical verdict | One fixed, typical verdict for every case: how much you score **without reading the case** |
| No legal tuning | The IndoSum checkpoint before fine-tuning on decisions |
| **Fine-tuned** | Our model |

**Why ROUGE alone is not enough.** Verdicts are formulaic ("mengadili: 1. menyatakan terdakwa … terbukti …"), so a model that never reads the case can still score well. The constant-verdict row measures exactly that. Entity metrics cannot be faked that way:

| Metric | Meaning |
|---|---|
| ROUGE-1 / 2 / L / Lsum | Word overlap with the real verdict (95% bootstrap CI on ROUGE-L) |
| **Name acc** | Defendant name matches (at least 80% of the name words; tolerant of *als/alias/bin* and spelling variants) |
| **Outcome acc** | Same result: guilty, acquitted or released |
| **Offense F1** | Word overlap on the offense named after "melakukan tindak pidana" |
| **Term ±6 mo / exact / MAE** | Prison term within 6 months, exactly right, and mean error in months |
| Length ratio, compression, repetition, novel-unigram % | Output health checks |

Run the entity metrics alone on saved predictions: `python -m app.metrics`.

### Results

Results below are from an earlier quick run (about 3,000 documents, 200 test decisions). The notebook is now configured for the full run (20 epochs, early stopping, 500-word target, no input cap); update this table after that run. `outputs/report.md` has the auto-generated table with all columns.

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Name acc | Sentence exact |
|---|---|---|---|---|---|
| Lead-100 | 0.172 | 0.067 | 0.122 | 0.000 | 0.000 |
| Tail-100 | 0.249 | 0.081 | 0.166 | 0.188 | 0.013 |
| Constant typical verdict | 0.534 | 0.376 | 0.486 | 0.000 | 0.076 |
| No legal tuning | 0.174 | 0.062 | 0.126 | 0.018 | 0.000 |
| **Fine-tuned** | **0.633** | **0.509** | **0.601** | **0.665** | 0.114 |

How to read it: a fixed generic verdict already reaches ROUGE-L 0.486, so the real gain from the model is about 0.11 ROUGE-L. The clearer evidence is the name accuracy of 66.5% against 0% for the constant verdict. Prison-term accuracy is still weak.

## 4. Repository structure

```
.
├── main.ipynb                 # full pipeline: inspect, parse, EDA, train, evaluate, export
├── requirements.txt
├── app/
│   ├── summarizer.py          # preprocessing + inference, shared by notebook and server
│   ├── metrics.py             # entity metrics (name, outcome, offense, prison term)
│   ├── server.py              # FastAPI: /api/summarize, /api/metrics, /api/health
│   └── static/index.html      # demo page
├── dataset/                   # indo-law XML files (you download this, not committed)
├── data/processed/            # train/val/test .jsonl (generated, not committed)
├── models/court-summarizer/   # exported model (generated, not committed)
└── outputs/                   # report.md, metrics.json, figures/ (generated)
```
`/api/summarize` keeps its old name; it returns the predicted verdict in the `summary` field.

## 5. How to run

**Requirements:** Python 3.11. An 8 GB GPU (e.g. RTX 4060) is enough; use `GRAD_CKPT = True` and `BATCH = 1` if memory runs out.

```bat
:: 1. environment (uv)
uv venv
uv pip install -r requirements.txt
uv pip install torch --torch-backend=cu128     :: CUDA build of PyTorch

:: 2. dataset: put indo-law's dataset\ folder in the project root (section 2)

:: 3. train + evaluate + export: open main.ipynb and Run All

:: 4. live demo, from the project root
.venv\Scripts\python.exe -m uvicorn app.server:app --port 8000
:: open http://localhost:8000
```
Close the notebook kernel before starting the server so the GPU is free.

## 6. Live demo

Paste a case or upload an XML file and press **Generate verdict**. The page shows a **key facts** box (defendant, outcome, offense, prison term, each read from the generated text), the verdict as a **numbered list** (*Mengadili: 1. … 2. …*), how many words the model read, and the model's test scores. The list is formatting only: the model still writes one paragraph, which `app/summarizer.py` splits at its own item numbers. The API response keeps `summary` (paragraph) and adds `items` and `key_facts`.

```bash
curl -X POST http://localhost:8000/api/summarize \
  -H "Content-Type: application/json" \
  -d '{"text": "<case text or XML>", "num_beams": 4}'
```

- XML input is split into its full key sections exactly as in training.
- Pasted plain text is split on typical phrases ("didakwa", "menuntut", "fakta hukum"), **any verdict block is removed** (also the letter-spaced `M E N G A D I L I`), then lowercased and stripped of punctuation to match the dataset.
- The model is about 1 GB; CPU inference takes a few seconds per case. It is too large for Vercel's serverless limits, so we run the demo locally.

## 7. Limitations and responsible use

- **Not legal advice.** The output is a statistical imitation of past decisions. It must not be used to decide, predict or advise on a real case.
- **ROUGE flatters the model.** The constant-verdict baseline shows how much of the score is boilerplate. Cite the entity metrics next to it.
- **Prison terms are unreliable.** The sentence is decided in the verdict, which the model never sees. Exact accuracy is about 11%.
- **Names come from the case text.** The model can copy a name it sees but can also invent a plausible one. Check against the source.
- **Narrow scope.** General criminal cases from one source and one time span; the model learns that court's habits and biases.
- **Output style follows the data.** Lowercase, no punctuation, and some letter-spaced names from PDF extraction.
- **Results shown are from a quick run** (about 3,000 documents, 200 test cases), so differences of a few points are within noise.

## 8. References

- Dataset: Nuranti, E. Q., Yulianti, E., & Husin, H. S. (2022). *Predicting the Category and the Length of Punishment in Indonesian Courts Based on Previous Court Decision Documents.* Computers, 11(6), 88. <https://www.mdpi.com/2073-431X/11/6/88>
- Dataset repository: <https://github.com/ir-nlp-csui/indo-law>
- Base model: LazarusNLP, *IndoNanoT5-base-IndoSum* (Apache 2.0), a summarization fine-tune of *IndoNanoT5-base* (pre-trained on the Indonesian portion of CulturaX). <https://huggingface.co/LazarusNLP/IndoNanoT5-base-IndoSum>
- IndoSum: Kurniawan, K. & Louvan, S. (2018). *IndoSum: A New Benchmark Dataset for Indonesian Text Summarization.* IALP 2018.
- T5: Raffel, C. et al. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.* JMLR 21(140). <https://arxiv.org/abs/1910.10683>
- Related task: Xiao, C. et al. (2018). *CAIL2018: A Large-Scale Legal Dataset for Judgment Prediction.* arXiv:1807.02478.
