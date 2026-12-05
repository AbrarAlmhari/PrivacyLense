# AI Usage Report - PrivacyLens

Course: ARTI 303 Programming for Artificial Intelligence - Final Project

This report is required by the project guidelines (Section 3, "AI tool transparency").
It states honestly how generative AI was used. **Sections marked `TO COMPLETE` must be filled in
by the team members themselves before submission.**

---

## 1. Tools used

## 1. Tools used

| Tool | Version / model | Used for |
|---|---|---|
| Claude Code (Anthropic), desktop app | Claude Opus 5.5 | UI improvment, debugging, writing some of the tests, suggested shortcuts and best practices; organizing the documentation |
| Claude Code (Anthropic), desktop app, with the "impeccable" design skill | Claude Opus 5.5 | Reviewing and redesigning the app's interface: design reviews, the colour scheme, font, accessibility and phone fixes |
| ChatGPT (OpenAI) | `GPT-6` | Guidance and explanation of some of the concepts and methods; planning |

---

## 2. Extent of AI assistance (plain statement)

AI tools were used as assistants during this project. Every AI output was reviewed by the team before it was kept.

- **Claude Code (Claude Opus 5.5):** helped improve the user interface, debug errors, write some of the tests and organize the documentation. With the "impeccable" design skill, it was also used to review and redesign the app's interface: design reviews, the colour scheme, the font, accessibility and phone fixes.
- **ChatGPT (GPT-6):** used for guidance and for explanations of some of the concepts and methods we used, and to help with planning. It did not write code that went into the project.

The team also designed the project idea, designed mockups of how the app should look, wrote parts of the code, wrote the tests, documented the process, searched for the data and prepared it for the module (processing and cleaning), tested the app on our own phones, wrote the final report and prepared the presentation slides without AI.
---

## 3. Prompt log

## 1. Claude Code (Anthropic – Claude Opus 5.5)

Mainly used for coding, debugging, UI improvements, testing, and documentation.

1. **UI Improvements and Consistency (`app.py`)**

   "Go through the Streamlit interface in `app.py` and review how the different sections are structured. I feel like some parts of the interface could be more consistent, especially between the upload section, results tabs, risk analysis and review/redaction screen.

   I want you to look at the spacing, typography, colours, buttons, tables and how information is presented to the user. Pay attention to functions like `input_section()`, `risk_tab()`, `review_tab()` and `preview_section()`.

   Don't just make random styling changes. First understand the existing design system and how the different components are connected. I want the application to feel like one complete product rather than separate Streamlit sections put together. Also check how the layout behaves on smaller screens, especially the PDF preview and the detection review table. Please keep all existing functionality working and don't remove features just to make the interface look simpler."

2. **Debugging the PDF Redaction Process (`src/file_processor.py` / `src/redactor.py`)**

   "I'm having trouble understanding and debugging the PDF redaction process. Sometimes the detection itself is correct, but I'm concerned about whether the exact text is actually being removed from the PDF.

   Can you trace the process starting from `_load_pdf()` in `file_processor.py` all the way to `redact_pdf()` and `verify_pdf_redaction()` in `redactor.py`?

   Pay particular attention to how `char_boxes` is generated and how `detection_rectangles()` uses the original character positions to create rectangles. I also noticed that the code shrinks the rectangles vertically and slightly horizontally before applying redaction annotations. I want to make sure this doesn't leave parts of sensitive information visible.

   Check how `page.add_redact_annot()`, `apply_redactions()`, `delete_link()` and `document.tobytes(garbage=4, deflate=True)` work together. Also verify that the original PDF is never modified and that metadata is properly removed.

   Please reproduce any problems you find, fix the actual cause rather than adding workarounds, and run the relevant tests in `tests/test_pdf_redaction.py`. Make sure neighbouring text stays intact and that the final PDF doesn't contain the original sensitive text."

3. **NER Detection and Token Grouping (`src/ner_detector.py`)**

   "I want you to review the NER detection implementation because I'm concerned about how predictions are handled when a document is longer than the model's maximum input length.

   Look specifically at `predict_token_labels()`, `group_tokens_into_entities()`, `_expand_to_word_boundaries()` and `detect_with_model()` in `src/ner_detector.py`.

   The tokenizer creates overlapping windows using `max_length` and `stride`, and the code keeps the prediction with the highest probability when the same token appears in multiple windows. I want you to check whether the offsets are being preserved correctly and whether the predictions are grouped into entities without accidentally joining two different names or splitting one name into multiple detections.

   Also check how BIO labels are interpreted, especially when a token starts with `I-PERSON` without a previous `B-PERSON`, or when there is punctuation or a gap between two tokens.

   Please inspect the existing tests in `tests/test_ner_detector.py`, identify edge cases that aren't covered, and add tests for long text, overlapping windows, repeated offsets, incomplete BIO sequences and word-boundary expansion. Don't change the model's behaviour unnecessarily; I mainly want to make sure the implementation is reliable."

4. **Improving Automated Tests (`tests/`)**

   "Can you review the existing test suite and identify important cases that we haven't tested properly? I don't want tests that only check whether a function runs without errors. I want tests that actually verify that the application behaves correctly in realistic situations.

   Start with `tests/test_file_processor.py`, `tests/test_ner_detector.py`, `tests/test_risk_redaction.py` and `tests/test_pdf_redaction.py`.

   For example, I want to make sure that:
   - PDF text extraction preserves the correct relationship between character offsets and their original page coordinates.
   - A detection that spans multiple lines creates separate redaction rectangles.
   - Redacting one item doesn't accidentally remove neighbouring text.
   - Repeated occurrences of detected names are handled correctly.
   - Overlapping regex and NER detections don't produce duplicate or incorrect results.
   - Risk scoring counts unique items correctly and respects category and total limits.
   - The original document remains unchanged after exporting a redacted version.

   Please follow the testing style already used in the repository, use fictional test information only, and avoid modifying the actual application code unless you find a real bug. Run the full test suite afterwards and explain any failures."

5. **Interface Design Review Using Impeccable / Design Review**

   "Use the Impeccable / Design Review skill to properly review the PrivacyLens interface. I don't want a generic UI audit or just a list of design suggestions. I want you to inspect the actual implementation in `app.py`, understand the existing styling and then improve the parts that need attention.

   Pay attention to visual hierarchy, typography, spacing, colour contrast, component consistency, accessibility and responsive behaviour. I especially want you to review the risk score presentation, the detection table, the category explanations, the PDF preview and the upload/paste/sample tabs.

   Check whether the interface makes it clear what the user is supposed to do at each stage: upload a document, scan it, understand the results, choose what to redact, preview the changes and export the final document.

   Please preserve the application's existing identity and colour direction. Don't introduce unnecessary gradients, excessive rounded cards, random icons or decorative elements. I want it to look like a proper privacy product, not a generic Streamlit dashboard.

   After the review, implement the improvements directly and check that they don't interfere with the existing session state, tab navigation, selection logic or PDF preview."

6. **Fixing Detection and Merging Problems (`src/regex_detector.py` / `src/risk_analyzer.py` / `src/pipeline.py`)**

   "I'm trying to make sure that our detection pipeline doesn't miss sensitive information or report the same text multiple times.

   Please trace how `detect_regex()` in `regex_detector.py` and `detect_with_model()` in `ner_detector.py` produce their detections, and then follow how `scan()` in `pipeline.py` combines everything using `merge_detections()` and `propagate_detections()` from `risk_analyzer.py`.

   I noticed that regex detections have priority over NER detections when their character ranges overlap. I also noticed that the propagation function searches for exact repetitions of previously detected PERSON and ORG entities.

   Can you investigate possible edge cases? For example, what happens when a person's name is part of a longer organisation name, when two detections partially overlap, or when a repeated name appears with different punctuation or capitalisation?

   I want you to check whether the current behaviour is intentional and whether it could result in sensitive information being missed. Add tests for the cases that actually matter, and don't change the priority rules without explaining why the existing approach is problematic."

7. **Project Documentation (`README.md` / `docs/`)**

   "Go through the documentation in the project and check whether it accurately explains how the application works.

   I feel like some technical details are spread across different files, and someone trying to understand the project for the first time might struggle to follow the development and execution process.

   I want the documentation to explain the overall architecture, what each module in `src/` does, how the datasets are prepared, how the model is trained, how the detection pipeline works and how the final redaction is performed.

   Please also check that the commands, filenames and configuration references are consistent with the actual repository. Don't invent features or claim that something is supported if the code doesn't implement it. Keep the explanations understandable for someone who knows basic Python but isn't familiar with every library used in the project."
8. 
   Configuration file (config.yaml): The use of a YAML configuration file was suggested by Claude. This pattern was not covered in course slides. Claude explained that separating adjustable settings (model name, epochs, batch size, file paths) from the Python code into a dedicated config file is a standard software engineering practice, and that the project rubric's requirement for "a configuration file" is best satisfied this way. The team adopted this approach based on that explanation. The file itself (config/config.yaml) and the loader (src/config.py) were written with Claude's guidance.

---

## 2. ChatGPT (OpenAI – GPT-6)

Mainly used for understanding complicated concepts, technical explanations, investigating problems, comparing approaches and planning development.

1. **Understanding PDF Redaction (`src/file_processor.py` / `src/redactor.py`)**

   "I'm trying to understand the PDF redaction implementation in our PrivacyLens project, specifically `src/file_processor.py` and `src/redactor.py`.

   I understand the general idea of detecting sensitive text and covering it with black rectangles, but I don't fully understand how the application knows where each detected word is physically located on the PDF page.

   In `_extract_page_chars()`, we use PyMuPDF's `rawdict` output to extract individual characters and their bounding boxes. Then `_load_pdf()` creates `raw_boxes` and uses `clean_text_with_map()` to generate the final `char_boxes` list.

   What I'm struggling with is the relationship between the original extracted text, the cleaned text, the `index_map` and the character coordinates. How can we change the text during cleaning without losing the original PDF positions?

   Also, explain why `detection_rectangles()` groups characters using their page and line IDs, and why one detection can produce multiple rectangles if it spans two lines.

   Finally, I want to understand the difference between simply drawing a black rectangle over text and actually removing the underlying PDF content using `apply_redactions()`. Explain what could go wrong if we only covered the text visually, especially when someone copies the text or extracts it from the PDF afterwards."

2. **Transformer Tokenisation and BIO Labels (`src/ner_detector.py`)**

   "I'm having difficulty understanding the NER implementation in `src/ner_detector.py`. I know we're using a transformer model to identify names, organisations, locations and addresses, but I'm confused about how the model goes from a sentence to complete entities.

   Can you explain the process using an actual example? For instance, take the sentence 'Sara Al-Qahtani works at Saudi National Bank in Dammam'.

   Show me how the tokenizer divides the sentence into tokens, what the model predicts for each token, and how the BIO labelling system identifies the beginning and continuation of an entity.

   I also want to understand why we use `offset_mapping` and how those offsets allow us to connect the model's predictions back to the original sentence.

   The most confusing part for me is `predict_token_labels()`. Why do we divide longer documents into overlapping windows, and why do we keep the prediction with the highest probability when a token appears in more than one window?

   Please walk me through `predict_token_labels()` and `group_tokens_into_entities()` step by step. I want to understand what happens internally, not just what the functions return."

3. **Understanding the Detection Pipeline (`src/regex_detector.py` / `src/ner_detector.py` / `src/risk_analyzer.py` / `src/pipeline.py`)**

   "I'm trying to understand the architecture of the detection system in PrivacyLens, especially the relationship between `src/regex_detector.py`, `src/ner_detector.py`, `src/risk_analyzer.py` and `src/pipeline.py`.

   Why did we decide to use both regular expressions and an AI-based NER model instead of relying on one detection method?

   I understand that regex is useful for structured information such as emails, phone numbers, IBANs and credit card numbers, while the NER model handles names, organisations, locations and addresses. But I want to understand the actual technical reason behind separating these responsibilities.

   Also, explain the order of operations inside `scan()` in `pipeline.py`. We run regex detection, run NER detection, merge the results, propagate repeated names and then calculate the risk score.

   What would happen if we changed this order? For example, why does `merge_detections()` give regex detections priority over overlapping NER detections? And why is `propagate_detections()` applied after merging rather than before it?

   Please use examples of overlapping detections and repeated names to explain why this architecture makes sense for a privacy application."

4. **Understanding the Risk Scoring Formula (`src/risk_analyzer.py` / `config/config.yaml`)**

   "I'm trying to understand how our privacy risk score is calculated because I don't want to just say that the application gives every document a score out of 100 without being able to explain the mathematics behind it.

   In `src/risk_analyzer.py`, the `score()` function uses category weights, unique items, an extra item factor, a category cap and a total cap. The values are configured in `config/config.yaml`.

   For example, ID_LIKE has a base weight of 30, PHONE has 20, PERSON has 20, EMAIL has 15 and ORG has 10. Every additional unique item contributes 25% of the category's base weight, and each category is capped at twice its base weight.

   Can you explain the complete formula and calculate an example manually?

   Suppose a document contains:
   - Two different phone numbers, with one of them appearing twice.
   - Three different people's names.
   - One email address.
   - Two organisation names.

   Explain which detections count as unique, how `normalize_for_counting()` affects the calculation, how diminishing returns work, and how the category caps are applied.

   I also want to understand how `_level_for()` converts the final score into Low, Medium, High or Critical using the configured bands.

   Most importantly, why is this score considered a project-defined measurement rather than an official privacy standard? And why is the risk score separate from the user's decision about which detections to redact?"

5. **Dataset Preparation and Label Mapping (`src/data_preparation.py` / `config/config.yaml`)**

   "I'm struggling to understand the dataset preparation process because we use multiple datasets, and each one seems to have a different annotation structure.

   I want to understand the main pipeline in `src/data_preparation.py`, particularly `validate()`, `clean()`, `map_spans_to_entities()` and `transform()`.

   In `config/config.yaml`, the original dataset labels are mapped into four main categories: PERSON, ORG, LOCATION and ADDRESS. For example, `first_name` and `last_name` are both mapped to PERSON, while `city`, `state`, `country` and `county` are mapped to LOCATION.

   Why do we combine these labels? What happens to the labels that aren't included in `label_map`? I also noticed that we have a separate `regex_label_map` for emails, phone numbers, fax numbers and credit/debit cards. Why are these labels kept separately from the NER training labels?

   Another thing I'm confused about is `map_spans_to_entities()`. It combines adjacent PERSON annotations when the text between them is a space or empty, and it skips overlapping annotations. Can you explain why this is necessary and what could happen if the spans were mapped incorrectly?

   Please explain the whole preparation process using a small example of an annotated document, starting with the original dataset labels and ending with the final entities that are exported into JSONL."

6. **Data Cleaning, Splitting and Data Leakage (`src/data_preparation.py` / `scripts/`)**

   "I want to understand how we make sure the training and testing data are actually reliable. I'm looking at `src/data_preparation.py` and the dataset-specific preparation scripts, and there are a few things I'm not sure about.

   First, in `validate()` and `clean()`, we check whether the annotation spans are valid, remove empty or invalid documents, filter documents that exceed the configured 6000-character limit, and remove duplicates.

   Why is it important that `clean()` doesn't directly modify the text? I noticed the comments mention that editing the text could shift character offsets and invalidate the entity annotations.

   Second, explain how `transform()` separates training, validation and testing data. The code uses the dataset's existing train and test splits, then samples training and validation documents using a fixed random seed.

   I'm particularly confused about data leakage. For example, if two documents contain almost identical text or are different language versions of the same document, could having one in training and the other in testing make the model appear more accurate than it really is?

   Also, explain how the additional datasets are handled through `scripts/07_prepare_fewnerd.py`, `scripts/09_prepare_addresstable.py` and `scripts/05_prepare_org_supplement.py`.

   I want to understand the differences between these datasets, how their annotations are converted into our common format, and what limitations they introduce to the final model."

7. **Model Evaluation vs. Complete Pipeline Evaluation (`src/evaluation.py` / `scripts/04_evaluate.py`)**

   "I'm trying to understand the evaluation results displayed in the Model & data insights page in `app.py`.

   I noticed that the application shows results for the fine-tuned NER model and also for the complete detection pipeline. I'm confused about why we need two separate evaluations.

   If the NER model already has an F1 score, shouldn't that tell us how well the application detects sensitive information?

   Can you explain the difference between evaluating only the model and evaluating the complete pipeline that includes regex detection, NER detection, merging and propagation?

   Also explain precision, recall and F1-score using an example where the model misses a person's name, and another where it incorrectly identifies a normal word as a person's name.

   I want to understand why high precision isn't necessarily enough for a privacy application, especially when missing one sensitive entity could leave personal information exposed in the final document.

   Please refer to `src/evaluation.py`, `scripts/04_evaluate.py` and the evaluation section of `app.py` when explaining how these measurements are produced and displayed."

8. **Review and Redaction Workflow (`app.py`)**

   "I'm trying to understand why we designed the application so that users review the detections before exporting the redacted document instead of automatically hiding everything immediately after scanning.

   Looking at `app.py`, I noticed that `review_tab()` displays the detections, `review_table()` handles the selection, `bulk_ticks()` allows users to change multiple selections, and `preview_section()` displays the document before export.

   Can you explain how the selection state is connected to the final redaction process? For example, if the user unticks a person's name, how does that decision affect the PDF preview and the exported file?

   I also noticed that the application has a manual detection feature through `manual_add_form()`. Why is this important if we already have an AI model and regex detection?

   Another thing I want to understand is the difference between the original document preview and the redacted preview, particularly how the application uses `detection_rectangles()` to outline detected information on the original PDF.

   Explain the reasoning behind this workflow from a user experience and privacy perspective. I want to understand why giving the user control over individual detections is important, especially when the model might produce false positives or miss something entirely."

9. **Technical Planning and Comparing Implementation Approaches (`src/` / `tests/` / `docs/`)**

   "Based on the current PrivacyLens architecture, I want to understand which parts of the application are the most important to improve before considering the project complete.

   Look at the existing modules in `src/`, the test suite in `tests/`, and the limitations documented in `docs/WEAK_POINTS_AND_IMPROVEMENTS.md`.

   Help me identify the main technical weaknesses and explain which ones could have the biggest effect on the reliability of the application.

   For example, consider the limitations of text-based PDF extraction, the English-only NER model, the exact-match name propagation approach, the possibility of false positives from regex patterns, and the difference between our synthetic evaluation data and real-world documents.

   Don't just give me a generic list of improvements. Explain why each issue matters, which module is responsible for it, what would need to change, and whether the improvement would require modifying the model, the data preparation pipeline, the detection logic or the user interface.

   I want to understand the trade-offs before deciding what should be prioritised."

---

## 3. Division of AI Assistance

1. **Claude Code:** UI implementation, debugging, NER implementation, PDF redaction, automated testing, Impeccable / Design Review, and project documentation.

2. **ChatGPT:** Understanding algorithms, dataset preparation, risk scoring, comparing technical approaches, explaining evaluation metrics, and planning improvements.

---
## Corrections to AI-Generated Outputs

1. **PDF Redaction Method:** The AI initially suggested covering sensitive PDF text with black rectangles. We corrected this approach because visual overlays do not guarantee that the underlying text is removed. We instead used PyMuPDF redaction annotations and `apply_redactions()`, followed by verification of the exported document.

2. **Risk Score Interpretation:** The AI suggested automatically redacting information based on the document's risk score. We clarified that risk assessment and redaction decisions are separate processes. The risk score evaluates document sensitivity, while users retain control over which detections are redacted.

3. **NER Entity Grouping:** The AI initially treated individual token predictions as separate entities. We corrected the implementation to group BIO-tagged tokens into complete entities, handle overlapping transformer windows, and preserve accurate character offsets.

4. **UI Design:** The AI proposed an overly elaborate dashboard with excessive gradients, animations, decorative cards, and visual effects. We refined the design to prioritize usability and the actual document-processing workflow, keeping the interface professional, consistent, and functional.