# MedSentiX

**Hybrid BioBERT-BiLSTM for aspect-level drug review sentiment analysis, with SHAP explainability.**

Patient-written drug reviews contain real-world evidence about how well a medication works, what side effects it causes, how easy it is to use, and how satisfied patients are. Most existing models use general-purpose language models, output a single sentiment label per review, and offer no explanation for their predictions. MedSentiX addresses all three gaps in one framework.

> Research project, AIUB. Manuscript in preparation.

## Highlights

- **Domain-specific encoder:** BioBERT (pre-trained on PubMed) instead of general-purpose BERT
- **Aspect-aware modeling:** a guided 4-head attention layer, one head per clinical dimension (efficacy, side effects, ease of use, overall satisfaction)
- **Explainable:** SHAP explanations at global, per-review and per-attention-head level
- **Honest evaluation:** 7 baselines trained on identical splits and preprocessing, compared against prior work on matched dataset combinations
- **Class imbalance handled:** weighted cross-entropy (the Neutral class is only about 9% of Drugs.com)

## Architecture

```
Review text
   -> BioBERT encoder                 (768-d contextual embeddings)
   -> 2-layer BiLSTM                  (512-d, LayerNorm + dropout 0.3)
   -> Guided multi-head aspect attention
        4 heads, d_k = 128:
        Head 0 Efficacy | Head 1 Side effects | Head 2 Ease of use | Head 3 Satisfaction
        each head has an auxiliary classifier trained on aspect labels (lambda = 0.3)
   -> Mean pooling
   -> FC (512 -> 128, ReLU, dropout 0.3) -> 3-class softmax (Negative / Neutral / Positive)
   -> SHAP (post-hoc explainability)
```

Total loss: `L_total = L_main + lambda * sum_k L_aux^(k)`. If aspect labels are missing for a head, its auxiliary loss is switched off without affecting the others.

## Datasets

| Dataset | Reviews | Train / Val / Test | Aspect supervision |
|---|---|---|---|
| Drugs.com (UCI Drug Review) | 215,063 | 172,050 / 21,507 / 21,506 | overall rating only |
| WebMD | 362,806 | 290,245 / 36,281 / 36,280 | effectiveness, ease of use, satisfaction |
| Druglib.com | 4,143 | 3,314 / 415 / 414 | effectiveness, side effects |

- Stratified 80/10/10 split, random seed 42
- Labels: ratings converted to Negative / Neutral / Positive (Drugs.com: <=4 / 5-6 / >=7; 5-point scales: <=2 / 3 / >=4)
- Preprocessing: lowercasing, HTML entity and tag removal, URL removal, special character removal, whitespace normalization. **Negation words are deliberately kept**, since "no side effects" is a strongly positive statement.

## Training variants

The architecture and hyperparameters are identical across variants. Only the training data changes, which allows a fair comparison against prior work that used different dataset combinations.

| Variant | Training data | Guided heads |
|---|---|---|
| MedSentiX-D | Drugs.com | none |
| MedSentiX-DW | Drugs.com + WebMD | 0, 2, 3 |
| MedSentiX-DDL | Drugs.com + Druglib.com | 0, 1 |
| MedSentiX-Full | all three | all four |

## Results

All numbers are on the **Drugs.com test set** (21,506 reviews). Macro-F1 is the primary metric, and Neutral-F1 shows performance on the hardest, minority class.

| Training data | Model | Accuracy | Macro-F1 | Neutral-F1 | MCC |
|---|---|---|---|---|---|
| Drugs.com | BERT + BiLSTM | **0.8435** | **0.6747** | 0.2933 | **0.6768** |
| Drugs.com | Double BiGRU + GloVe | 0.8150 | 0.6141 | 0.1782 | 0.6252 |
| Drugs.com | **MedSentiX-D** | 0.8335 | 0.6713 | **0.2979** | 0.6657 |
| Drugs.com + WebMD | BiLSTM-CNN + GloVe | **0.8089** | 0.6065 | 0.1719 | 0.6021 |
| Drugs.com + WebMD | **MedSentiX-DW** | 0.8071 | **0.7088** | **0.4019** | **0.6736** |
| Drugs.com + Druglib | SVM + TF-IDF | 0.8004 | 0.5780 | 0.1211 | 0.5701 |
| Drugs.com + Druglib | BERT + BiLSTM | 0.8435 | 0.6747 | 0.2933 | 0.6768 |
| Drugs.com + Druglib | RoBERTa + BiLSTM | **0.8497** | 0.6429 | 0.1883 | **0.6932** |
| Drugs.com + Druglib | **MedSentiX-DDL** | 0.8381 | **0.6808** | **0.3212** | 0.6679 |

**What the results show**

- With aspect supervision (DW and DDL), MedSentiX gets the best Macro-F1 and Neutral-F1 in every comparison. MedSentiX-DW improves Macro-F1 by about 10 points over BiLSTM-CNN + GloVe (0.7088 vs 0.6065) and more than doubles Neutral-F1.
- Raw accuracy stays within about 1-1.5 points of the strongest baselines, so the gain comes from handling the minority Neutral class better, not from the majority classes.
- Without aspect supervision (MedSentiX-D), performance is comparable to BERT + BiLSTM, which suggests that most of the benefit comes from the guided aspect heads and the extra aspect-labeled data.
- MedSentiX-Full (all three datasets) is not reported yet.

> Our numbers are not directly comparable to the headline accuracies reported in the original papers (for example 0.96 or 0.92), because those use different splits, label definitions and metrics. All baselines here were re-trained under one consistent setup.

## Baselines

SVM + TF-IDF, Double BiGRU + GloVe, BiLSTM + GloVe, BiLSTM-CNN + GloVe, BERT + BiLSTM, RoBERTa + BiLSTM, and standalone BioBERT (CLS head only, which isolates the contribution of the BiLSTM and attention).

## Training configuration

| Setting | Value |
|---|---|
| Optimizer | AdamW, lr 2e-5, weight decay 0.01 |
| Scheduler | linear warmup over first 10% of steps |
| Batch size / epochs | 16 / up to 10, early stopping (patience 3, validation accuracy) |
| Max sequence length | 512 (BioBERT) |
| Class weights | Negative 1.5, Neutral 2.0, Positive 1.0 |
| GloVe baselines | Adam, lr 1e-3, GloVe.6B.100d, max length 256 |

## Repository structure

```
notebooks/   MedSentiX_full_pipeline.ipynb (the full pipeline, start here)
scripts/     supporting scripts
utils/       helper functions
models/      model code
device.py    device selection (GPU/CPU)
code_plan.md, update.md   planning and progress notes
```

## How to run

```bash
git clone https://github.com/codesbysoumik/MedSentiX.git
cd MedSentiX
pip install -r requirements.txt
```

Then open **`notebooks/MedSentiX_full_pipeline.ipynb`** and run it from top to bottom. It covers the whole pipeline: data loading and preprocessing, training, and evaluation.

You will need the three datasets: the UCI Drug Review dataset (Drugs.com), the WebMD Drug Reviews dataset, and the UCI Drug Review dataset (Druglib.com). Set their paths in the first cells of the notebook. A CUDA GPU is strongly recommended for training BioBERT.

## Notes

The project was developed in stages and later consolidated into the full pipeline notebook. Notebook outputs are not stored in the repository, so the metrics above are the final test-set results from the paper.

## Tech stack

Python, PyTorch, Hugging Face Transformers (BioBERT), scikit-learn, SHAP

## Author

**M. A. Shahriar Rahman Soumik**, Department of Computer Science, American International University-Bangladesh
