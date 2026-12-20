# Court Verdict Generation - Results

**Base model:** `LazarusNLP/IndoNanoT5-base-IndoSum` | **Device:** cuda | **Seed:** 42

## Data
- Decisions parsed: 3000 (failed: 0); kept after filtering/dedupe: 2975
- Split: train 2380 / val 297 / test 298 (metrics on first 200 test docs)
- Input: per-section word budgets {'identitas': 60, 'riwayat_dakwaan': 150, 'fakta_hukum': 150, 'riwayat_tuntutan': 80, 'pertimbangan_hukum': 250}; max 1024 tokens
- Target: Task: generate the verdict (amar putusan) from the case file without it. Verdicts are formulaic, so ROUGE alone is optimistic; entity metrics (name, outcome, offense, prison term) are the honest check.

## Training
Epochs 3, effective batch 16, lr 0.0003, adamw_torch_fused, bf16. Final train loss: 0.9421.

## Test results
| system | R1-F | R2-F | RL-F | RL 95% CI | RLsum-F | len ratio | compression | repetition | novel uni % | name acc | outcome acc | offense F1 | sentence ±6m | sentence exact |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Lead-100 | 0.175 | 0.068 | 0.123 | [0.115, 0.130] | 0.123 | 1.448 | 0.197 | 0.031 | 0.0 | 0.0 | 0.0 | 0.001 | 0.0 | 0.0 |
| Tail-100 | 0.275 | 0.111 | 0.193 | [0.176, 0.210] | 0.193 | 1.448 | 0.197 | 0.025 | 0.0 | 0.317 | 0.282 | 0.188 | 0.077 | 0.038 |
| Constant typical verdict | 0.534 | 0.376 | 0.486 | [0.463, 0.507] | 0.486 | 1.013 | 0.138 | 0.0 | 43.93 | 0.0 | 0.925 | 0.133 | 0.288 | 0.077 |
| IndoSum model, no legal tuning | 0.186 | 0.066 | 0.131 | [0.122, 0.142] | 0.131 | 1.09 | 0.147 | 0.0 | 5.783 | 0.024 | 0.04 | 0.029 | 0.013 | 0.0 |
| Fine-tuned | 0.654 | 0.533 | 0.623 | [0.593, 0.651] | 0.623 | 0.978 | 0.133 | 0.0 | 27.722 | 0.862 | 0.908 | 0.564 | 0.474 | 0.179 |

![ROUGE](figures/rouge.png)
![Loss](figures/loss.png)

## Example (best ROUGE-L)
**Reference:** mengadili 1 menyatakan terdakwa dede aprianto alias rian alias oji bin saleh terbukti secara sah dan meyakinkan bersalah melakukan tindak pidana pencurian dengan kekerasan sebagaimana dalam dawaan primer 2 menjatuhkan pidana kepada terdakwa oleh karena itu dengan pidana penjara selama 2 dua tahun 3 menetapkan masa penangkapan dan penahanan yang telah dijalani terdakwa dikurangkan seluruhnya dari p

**Prediction:** mengadili 1 menyatakan terdakwa dede aprianto alias rian alias oji bin saleh terbukti secara sah dan meyakinkan bersalah melakukan tindak pidana pencurian dengan kekerasan dalam keadaan memberatkan 2 menjatuhkan pidana kepada terdakwa dede oleh karena itu dengan pidana penjara selama 2 dua tahun 3 menetapkan masa penangkapan dan penahanan yang telah dijalani terdakwa dikurangkan seluruhnya dari pi

## Limitations
- Task: generate the verdict (amar putusan) from the case file without it. Verdicts are formulaic, so ROUGE alone is optimistic; entity metrics (name, outcome, offense, prison term) are the honest check.
- Generated verdicts are statistical predictions from past decisions, not legal advice and not a basis for real decisions.
- ROUGE rewards boilerplate (see the Constant typical verdict row); trust the name / outcome / offense / prison-term columns more.
- Prison-term accuracy is the weakest part: the sentence is decided in the verdict, which the model never sees.
- Long decisions are reduced to section excerpts (see budgets) before the model reads them.
