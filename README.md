# Court Decision Summarization (Indonesian)

Deep Learning project, BINUS University. We fine-tune a multilingual seq2seq model (mT5) to write a short summary of an Indonesian criminal court decision (*putusan*), and ship it as a small web demo.

| | |
|---|---|
| **Input** | One court decision, as an XML file from the indo-law dataset or as pasted text |
| **Output** | A short summary (about 100 words) |
| **Model** | `csebuetnlp/mT5_multilingual_XLSum` (mT5-base, about 580M parameters), fine-tuned |
| **Metrics** | ROUGE-1/2/L/Lsum with confidence intervals, plus length, compression, repetition and abstractiveness (BERTScore optional) |
| **Demo** | FastAPI backend and a single-page web UI |

**Team**
- Albert Christian Yang - 2802436976
- Alvaro Chandra - 2802427536
- Johan Hendrawan - 2802434586

---

## 1. The problem

Indonesian court decisions are long, often thousands of words. A reader has to get through the charges, the evidence, the prosecution's demand and the judges' reasoning before reaching the verdict. This project tests whether a fine-tuned language model can compress a decision into a few sentences that capture the outcome.

## 2. Dataset: indo-law

We use the **indo-law** dataset from the University of Indonesia IR-NLP group: <https://github.com/ir-nlp-csui/indo-law>

| Property | Value |
|---|---|
| Documents | 22,630 general criminal case decisions |
| Format | XML, one file per decision, in the `dataset/` folder |
| Text | Clean text extracted from PDFs published on the [Indonesian Supreme Court decision site](https://putusan3.mahkamahagung.go.id/). **Lowercase, punctuation removed.** |
| Annotation | 11 sections tagged inside a root `<putusan>` element |

**The 11 sections** (in document order): `kepala_putusan` (opener), `identitas` (defendant identity), `riwayat_penahanan`, `riwayat_perkara`, `riwayat_tuntutan` (prosecution demand), `riwayat_dakwaan` (indictment), `fakta`, `fakta_hukum` (legal facts), `pertimbangan_hukum` (legal considerations), `amar_putusan` (verdict), `penutup` (closing).

**Metadata** on the `<putusan>` tag: `id`, `amar`, `amar_lainnya`, `klasifikasi`, `sub_klasifikasi`, `lama_hukuman`, `lembaga_peradilan`, `provinsi`, `status`, `url`. We do not use these for training.

### Getting the data

```bash
git clone https://github.com/ir-nlp-csui/indo-law.git
# copy the dataset/ folder into the root of this project
```

> **Do not commit the dataset to this repo.** The dataset authors do not allow public re-sharing of a copy without their permission. `dataset/` and `*.xml` are in `.gitignore` for this reason.

### An important note: what counts as the "summary"?

indo-law was built for classifying punishment, **so it has no human-written summaries**. A summarizer needs a target, so we use a proxy:

- **Target:** the `amar_putusan` section (the operative verdict), trimmed to 100 words.
- **Input:** the other sections. `amar_putusan` is **removed from the input** so the model cannot copy the answer.

In practice the model learns to write the verdict-style conclusion from the case facts and reasoning. If a future dataset version includes a summary tag (`ringkasan`, `ringkasan_putusan` or `abstrak`), the notebook detects it and uses it automatically.

## 3. Pipeline

```mermaid
flowchart LR
  A[indo-law XML] --> B[Parse sections]
  B --> C[Build input: per-section word budgets]
  B --> D[Target: amar_putusan]
  C --> E[Dedupe + 80/10/10 split]
  D --> E
  E --> F[Baselines: Lead-N, Tail-N, zero-shot]
  E --> G[Fine-tune mT5]
  G --> H[Evaluate on test set]
  F --> H
  H --> I[Export model + metrics + report]
  I --> J[FastAPI + web demo]
```

All of it lives in **`main.ipynb`**, run top to bottom.

**Why a per-section budget?** The median decision is far longer than the model's 1,024-token window. Taking the first 1,024 tokens would only show the defendant's identity. Instead each key section contributes a fixed number of words, so the model sees the whole case:

| Section | Word budget |
|---|---|
| `identitas` | 60 |
| `riwayat_dakwaan` | 150 |
| `fakta_hukum` (falls back to `fakta`) | 150 |
| `riwayat_tuntutan` | 80 |
| `pertimbangan_hukum` | 250 |

Within each budget we keep the first two thirds and the last third of the text, because conclusions tend to sit at the end.

**Training setup**

| Setting | Value |
|---|---|
| Base model | `csebuetnlp/mT5_multilingual_XLSum` (already trained for Indonesian news summarization) |
| Max input / target length | 1024 / 192 tokens |
| Epochs, effective batch size | 3, 16 (2 per step, 8 accumulation steps) |
| Optimizer, learning rate | Adafactor, 3e-4 |
| Precision | bf16 if supported, else fp32. mT5 overflows in fp16. |
| Generation | 4 beams, no repeated trigrams, up to 160 new tokens |
| Split, seed | 80/10/10, 42 |
| Model selection | Best validation loss |

## 4. Evaluation

Every system is scored on the same held-out test documents (first 200 of the test split):

| System | What it is |
|---|---|
| Lead-100 | First 100 words of the model input |
| Tail-100 | Last 100 words of the model input |
| Zero-shot | The base model with no fine-tuning |
| **Fine-tuned** | Our model |

Metrics reported:
- **ROUGE-1 / ROUGE-2 / ROUGE-L / ROUGE-Lsum** (precision, recall, F1). ROUGE-L also gets a 95% bootstrap confidence interval.
- **Length ratio**: summary length divided by reference length.
- **Compression**: summary length divided by input length.
- **Repetition**: share of repeated trigrams.
- **Novel-unigram %**: how abstractive the output is compared with the input.
- **BERTScore** (optional, set `USE_BERTSCORE = True`).

### Results

Results depend on your run and are not hard-coded here. After running the notebook, the full table and plots are in:
- `outputs/report.md`: auto-generated report with the results table and examples
- `outputs/metrics.json`: raw numbers (the demo page reads this)
- `outputs/figures/`: loss curve, ROUGE comparison and per-document score distribution
- `outputs/test_predictions.csv`: every prediction next to its reference

Paste the final table here once you have it:

| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Lead-100 | | | |
| Tail-100 | | | |
| Zero-shot | | | |
| Fine-tuned | | | |

## 5. Repository structure

```
.
├── main.ipynb                 # full pipeline: inspect, parse, EDA, train, evaluate, export
├── requirements.txt
├── vercel.json                # optional: only for the split Vercel + Hugging Face deployment
├── app/
│   ├── summarizer.py          # preprocessing + inference, shared by notebook and server
│   ├── server.py              # FastAPI: /api/summarize, /api/metrics, /api/health
│   └── static/index.html      # demo page
├── deploy/                    # optional Hugging Face Space (Docker) files
├── dataset/                   # indo-law XML files (you download this, not committed)
├── data/processed/            # train/val/test .jsonl (generated, not committed)
├── models/court-summarizer/   # exported model (generated, not committed)
└── outputs/                   # report.md, metrics.json, figures/ (generated)
```

`app/summarizer.py` exists so that training and the demo preprocess text in exactly the same way.

## 6. How to run

**Requirements:** Python 3.11. A GPU with about 16 GB of memory is recommended for training. For a smaller GPU set `MODEL_NAME = "google/mt5-small"` in the notebook. For a quick dry run set `MAX_DOCS = 1500`.

```bash
# 1. environment
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. dataset: put indo-law's dataset/ folder in the project root (see section 2)

# 3. train + evaluate + export
jupyter notebook main.ipynb        # Run All

# 4. live demo
uvicorn app.server:app --port 8000
# open http://localhost:8000
```

Free the GPU first by closing the notebook kernel before starting the server.

## 7. Live demo

Open the page, then paste a decision or upload an XML file and press **Summarize**. The page shows the summary, how many words the model actually read, and the model's test scores.

API example:

```bash
curl -X POST http://localhost:8000/api/summarize \
  -H "Content-Type: application/json" \
  -d '{"text": "<paste decision text or XML here>", "num_beams": 4}'
```

Response fields: `summary`, `input_words`, `model_input_words`, `structured_xml`, `metadata`, `seconds`.

Notes:
- XML input is split into sections and budgeted exactly as in training.
- Plain pasted text is lowercased and stripped of punctuation to match the dataset's style, then trimmed to the same total length.
- The model is about 2.3 GB, so CPU inference takes several seconds per document.
- Vercel cannot host the model (size and timeout limits). We run the demo locally. `deploy/` and `vercel.json` show how to split it into a Vercel front end and a Hugging Face Space backend.

## 8. Limitations

- **The target is a proxy.** The model is trained to write the verdict, not a human-written summary. Scores against `amar_putusan` look better than scores against free-form summaries would, because verdicts are very formulaic. For a stronger evaluation, write reference summaries for about 30 test decisions by hand and score those too.
- **ROUGE measures word overlap, not legal correctness.** A summary can score well and still get a detail wrong, such as a name, an article number or a sentence length.
- **Output style follows the data.** Summaries come out lowercase with no punctuation.
- **Long decisions are excerpted.** The model reads section excerpts, not the full text.
- **Scope.** Training covers general criminal cases from one source. Other case types may not work well.
- **Not legal advice.** Generated summaries are a reading aid and must be checked by a person against the original document.

## 9. References

- Dataset: Nuranti, E. Q., Yulianti, E., & Husin, H. S. (2022). *Predicting the Category and the Length of Punishment in Indonesian Courts Based on Previous Court Decision Documents.* Computers, 11(6), 88. <https://www.mdpi.com/2073-431X/11/6/88>
- Dataset repository: <https://github.com/ir-nlp-csui/indo-law>
- Base model: Hasan, T. et al. (2021). *XL-Sum: Large-Scale Multilingual Abstractive Summarization for 44 Languages.* Findings of ACL 2021. <https://huggingface.co/csebuetnlp/mT5_multilingual_XLSum>
- mT5: Xue, L. et al. (2021). *mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer.* NAACL 2021.
