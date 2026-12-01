# Model card: privacylens-ner (version 3)

## Summary

| | |
|---|---|
| **Task** | Token classification (Named Entity Recognition) for PII detection |
| **Labels** | `PERSON`, `ORG`, `LOCATION`, `ADDRESS` (BIO scheme, 9 classes including `O`) |
| **Base model** | `distilbert-base-cased` (Apache 2.0), about 65 million parameters |
| **Fine-tuning data** | 20,000 documents from NVIDIA Nemotron-PII (CC BY 4.0, synthetic) + 350 of the team's fictional business documents + 20,000 Few-NERD Wikipedia sentences without people (CC BY-SA 4.0) |
| **Language** | English |
| **Size** | about 250 MB |
| **Trained** | 29 November 2026, 26.3 minutes on an NVIDIA RTX 3050 (8 GB) |
| **Code** | `src/train_ner.py`, run with `python scripts/02_train_model.py` |
| **Version history** | v1 (16 Nov 2026): Nemotron-PII only. v2 (26 Nov): + the team's ORG documents (`docs/DATASET_UPDATE.md`). v3 (29 Nov): + Few-NERD (`docs/DATASETS.md`) |

## Intended use

Finding names of people, organisations, places and street addresses in English documents so that a
person can review and redact them with the PrivacyLens app. It is an assistant for a human reviewer.

**Not intended for:** automatic redaction without review, legal or compliance guarantees,
non-English text, scanned documents, or identifying real people.

## Training

| Setting | Value |
|---|---|
| Training documents | 40,350 (51,818 windows): Nemotron-PII 20,000 + team's ORG documents 350 + Few-NERD 20,000 sentences |
| Window length / overlap | 256 tokens / 32 tokens |
| Batch size | 16 |
| Optimizer | AdamW, learning rate 5e-5, weight decay 0.01 |
| Schedule | linear warm-up (6% of steps), then linear decay |
| Epochs | 3 (best epoch by validation F1 is kept) |
| Precision | mixed precision (autocast) on GPU |
| Seed | 42 |
| Libraries | Python 3.14.7, torch 2.14.1+cu126, transformers 5.23.0 |

Label mapping: Nemotron-PII `first_name` + `last_name` -> PERSON, `company_name` -> ORG, `city` /
`state` / `country` / `county` -> LOCATION, `street_address` -> ADDRESS. Few-NERD
`organization-company / -education / -government / -media / -other` and `building-hospital` -> ORG,
`location-GPE` -> LOCATION; Few-NERD sentences with people are not used. The team's documents label
company names; their person names and cities were labelled by `scripts/05_prepare_org_supplement.py`.

| Epoch | Train loss | Validation loss | Validation F1 (2,000 Nemotron documents) |
|---|---|---|---|
| 1 | 0.0630 | 0.0104 | 0.9533 |
| 2 | 0.0152 | 0.0064 | 0.9608 |
| 3 | 0.0088 | 0.0078 | 0.9637 |

Version 3 was chosen over a second candidate (5,000 Few-NERD sentences) and over version 2 with
validation data only, by a rule written before the results (`docs/PROJECT_LOG.md`, Section 14.2).

## Evaluation

Strict entity-level scores (category and both boundaries must match), confidence threshold 0.5.

**Public test set: 3,000 Nemotron-PII documents from the dataset's separate test file**

| Category | Precision | Recall | F1 | Support | F1 of v2 | F1 of v1 |
|---|---|---|---|---|---|---|
| PERSON | 0.979 | 0.979 | 0.979 | 2,936 | 0.982 | 0.982 |
| ORG | 0.900 | 0.930 | 0.915 | 1,667 | 0.925 | 0.915 |
| LOCATION | 0.952 | 0.957 | 0.954 | 1,868 | 0.954 | 0.950 |
| ADDRESS | 0.975 | 0.973 | 0.974 | 475 | 0.982 | 0.971 |
| Overall (micro) | 0.952 | 0.961 | 0.957 | 6,946 | 0.961 | 0.956 |

Character-level recall: 97.0%. Baseline `dslim/distilbert-NER` on the same documents: overall F1
0.687 (PERSON 0.782, ORG 0.529, LOCATION 0.733); part of this gap is a difference in labelling
conventions (the baseline was trained on news text).

**Held-out synthetic documents (40 fictional letters, CVs, forms, chats; different style from the training data)**

| Category | Precision | Recall | F1 | Support | F1 of v2 | F1 of v1 |
|---|---|---|---|---|---|---|
| PERSON | 1.000 | 1.000 | 1.000 | 98 | 0.995 | 0.995 |
| ORG | 0.868 | 0.786 | 0.825 | 42 | 0.667 | 0.703 |
| LOCATION | 0.884 | 1.000 | 0.938 | 38 | 0.950 | 0.916 |
| ADDRESS | 1.000 | 1.000 | 1.000 | 17 | 1.000 | 1.000 |

**Few-NERD test, 3,000 Wikipedia sentences without people:** ORG F1 0.691 (precision 0.600,
recall 0.814; v2: 0.256), LOCATION F1 0.816 (v2: 0.665).

**The team's ORG documents, 4 templates never used in training (100 documents):** ORG F1 0.989
(v2: 1.000).

## Limitations and risks

- **Synthetic and Wikipedia training text.** Real documents may differ in style and names.
- **Organisations** are much better than in versions 1 and 2 (ORG F1 0.825 on the synthetic test
  documents), but still the weakest category; the model also marks some buildings, events and
  products as organisations (Few-NERD ORG precision 0.60).
- **Small trade-off:** slightly lower scores on the Nemotron-PII test set than version 2 (overall
  F1 0.957 against 0.961).
- **Lower-case text** ("sara alharbi at the riyadh office") is still not recognised.
- **Only inserted values are labelled in Nemotron-PII**, so the model may have learned to ignore
  some names that a human would mark.
- **False negatives are possible.** A missed name stays visible in the output. Always review.
- **The synthetic evaluation set is small** (40 documents, 14 templates); one training run per
  setting, so differences of a few thousandths can be chance.
- English only; no dates of birth, usernames or other categories.

## How to load

```python
from transformers import AutoModelForTokenClassification, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("models/privacylens-ner")
model = AutoModelForTokenClassification.from_pretrained("models/privacylens-ner")
```

In the project, use `src.ner_detector.detect_ner(text)` instead; it handles long texts and offsets.
