# Model card: privacylens-ner (version 4)

## Summary

| | |
|---|---|
| **Task** | Token classification (Named Entity Recognition) for PII detection |
| **Labels** | `PERSON`, `ORG`, `LOCATION`, `ADDRESS` (BIO scheme, 9 classes including `O`) |
| **Base model** | `distilbert-base-cased` (Apache 2.0), about 65 million parameters |
| **Fine-tuning data** | 20,000 documents from NVIDIA Nemotron-PII (CC BY 4.0, synthetic) + 350 of the team's fictional business documents + 20,000 Few-NERD Wikipedia sentences without people (CC BY-SA 4.0) + 4,000 template documents with real names and addresses of public organisations from AddressTable (CC BY 4.0; addresses © OpenStreetMap contributors, ODbL) |
| **Language** | English |
| **Size** | about 250 MB |
| **Trained** | 30 November 2026, 28.7 minutes on an NVIDIA RTX 3050 (8 GB) |
| **Code** | `src/train_ner.py`, run with `python scripts/02_train_model.py` |
| **Version history** | v1 (16 Nov 2026): Nemotron-PII only. v2 (26 Nov): + the team's ORG documents (`docs/DATASET_UPDATE.md`). v3 (29 Nov): + Few-NERD. v4 (30 Nov): + AddressTable (both in `docs/DATASETS.md`) |

## Intended use

Finding names of people, organisations, places and street addresses in English documents so that a
person can review and redact them with the PrivacyLens app. It is an assistant for a human reviewer.

**Not intended for:** automatic redaction without review, legal or compliance guarantees,
non-English text, scanned documents, or identifying real people.

## Training

| Setting | Value |
|---|---|
| Training documents | 44,350 (55,818 windows): Nemotron-PII 20,000 + team's ORG documents 350 + Few-NERD 20,000 sentences + AddressTable 4,000 documents |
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
AddressTable documents: organisation name -> ORG, house number + street -> ADDRESS, city / region /
country -> LOCATION (`scripts/09_prepare_addresstable.py`).

| Epoch | Train loss | Validation loss | Validation F1 (2,000 Nemotron documents) |
|---|---|---|---|
| 1 | 0.0624 | 0.0086 | 0.9548 |
| 2 | 0.0151 | 0.0082 | 0.9635 |
| 3 | 0.0085 | 0.0077 | 0.9656 |

Version 4 was chosen over version 3 with validation data only, by a rule written before the
results (`docs/PROJECT_LOG.md`, Section 16.3).

## Evaluation

Strict entity-level scores (category and both boundaries must match), confidence threshold 0.5.

**Public test set: 3,000 Nemotron-PII documents from the dataset's separate test file**

| Category | Precision | Recall | F1 | Support | F1 of v3 | F1 of v2 | F1 of v1 |
|---|---|---|---|---|---|---|---|
| PERSON | 0.982 | 0.983 | 0.983 | 2,936 | 0.979 | 0.982 | 0.982 |
| ORG | 0.899 | 0.929 | 0.914 | 1,667 | 0.915 | 0.925 | 0.915 |
| LOCATION | 0.953 | 0.959 | 0.956 | 1,868 | 0.954 | 0.954 | 0.950 |
| ADDRESS | 0.983 | 0.979 | 0.981 | 475 | 0.974 | 0.982 | 0.971 |
| Overall (micro) | 0.954 | 0.963 | 0.959 | 6,946 | 0.957 | 0.961 | 0.956 |

Character-level recall: 97.0%. Baseline `dslim/distilbert-NER` on the same documents: overall F1
0.687 (PERSON 0.782, ORG 0.529, LOCATION 0.733); part of this gap is a difference in labelling
conventions (the baseline was trained on news text).

**Held-out synthetic documents (40 fictional letters, CVs, forms, chats; different style from the training data)**

| Category | Precision | Recall | F1 | Support | F1 of v3 | F1 of v2 | F1 of v1 |
|---|---|---|---|---|---|---|---|
| PERSON | 0.990 | 0.990 | 0.990 | 98 | 1.000 | 0.995 | 0.995 |
| ORG | 0.932 | 0.976 | 0.954 | 42 | 0.825 | 0.667 | 0.703 |
| LOCATION | 0.974 | 1.000 | 0.987 | 38 | 0.938 | 0.950 | 0.916 |
| ADDRESS | 1.000 | 1.000 | 1.000 | 17 | 1.000 | 1.000 | 1.000 |

**Few-NERD test, 3,000 Wikipedia sentences without people:** ORG F1 0.678 (precision 0.580,
recall 0.817; v3: 0.691; v2: 0.256), LOCATION F1 0.819 (v3: 0.816).

**AddressTable test, 1,000 documents with organisations and templates never used in training:**
ORG F1 0.926 (v3: 0.711), ADDRESS F1 0.833 (v3: 0.599), LOCATION F1 0.978 (v3: 0.919).

**The team's ORG documents, 4 templates never used in training (100 documents):** ORG F1 0.995
(v3: 0.989).

## Limitations and risks

- **Synthetic and Wikipedia training text.** Real documents may differ in style and names.
- **Organisations** are much better than in versions 1 to 3 (ORG F1 0.954 on the synthetic test
  documents), but still the weakest category; the model also marks some buildings, events,
  products and capitalised job titles as organisations (Few-NERD ORG precision 0.58, a little lower
  than version 3's 0.60).
- **Addresses** were learned from Nemotron-PII and from real addresses in English-speaking
  countries only; Saudi address formats were checked only on a few hand-written examples.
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
