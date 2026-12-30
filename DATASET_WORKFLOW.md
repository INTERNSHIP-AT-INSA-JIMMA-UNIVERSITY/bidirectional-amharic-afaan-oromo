# Dataset-specific workflow: 238,442 Amharic–Afaan Oromo pairs

## Expected project layout

Place the supplied CSV here (the XLSX is for manual inspection only):

`data/raw/amharic_afaan_oromo_combined_238442.csv`

The CSV must contain `amharic` and `oromo` columns. Do not process both the CSV and XLSX together; they are two formats of the same dataset.

## Recommended order

Run commands from the project root in the activated virtual environment.

1. Preprocess, clean exact duplicate pairs, flag suspicious rows, and create 80/10/10 splits:

   `python scripts/preprocess.py`

   If outputs already exist and you intentionally want to regenerate them:

   `python scripts/preprocess.py --overwrite`

   Punctuation is preserved. Only exact duplicate pairs are removed. Punctuation-only variants are not collapsed automatically. The script creates `data/processed/domain_annotation_template.csv`.

2. Domain labels:

   The current raw file has no domain column. The pipeline therefore assigns `Unclassified`; it does not guess a domain from keywords. The eight project labels are:

   - General
   - Agriculture
   - Health
   - Education
   - Religion
   - Business & Economy
   - Government & Public Services
   - Culture & Environment

   Fill the `domain` column in `domain_annotation_template.csv` with reviewed labels, keeping `row_id`, `amharic`, and `oromo` unchanged. Then run:

   `python scripts/apply_domain_labels.py`

   This creates `data/processed/am_or_domain_labeled.csv`. Recreate the splits from the labeled file:

   `python scripts/preprocess.py --input data/processed/am_or_domain_labeled.csv --overwrite`

   Do not report eight-domain statistics while rows remain `Unclassified`.

3. Train the shared tokenizer using only the training split:

   `python scripts/train_tokenizer.py`

4. Inspect token lengths before full training:

   `python scripts/analyze_token_lengths.py`

   `MAX_SEQUENCE_LENGTH = 256` is still provisional. The correct value must be chosen from the token-length report and available GPU memory. Do not infer it from character counts. The data loader currently reports any sequences it truncates.

5. Run EDA/domain reports if desired:

   `python scripts/eda_analysis.py`

   `python scripts/domain_analysis.py`

   `python scripts/tvt_domain_analysis.py`

6. Train the model only after the tokenizer and sequence-length setting are confirmed:

   `python -m src.train_bidirectional --epochs 50 --batch-size 32`

## Important data-quality limits

- The scripts can check missing values, exact duplicate pairs, script/format warnings, and exact sentence overlap between splits.
- They cannot prove that an Amharic sentence and its Afaan Oromo translation have the same meaning. Semantic alignment, grammar, spelling, and naturalness still require bilingual review.
- Do not delete rows merely because punctuation differs. Review punctuation-equivalent pairs separately.
- The split procedure groups pairs that reuse the same Amharic or Oromo sentence to reduce exact-sentence leakage. If it reports a very large connected component, inspect the report before accepting the split.
- The test split should remain untouched until final evaluation.
- The source and scripts were syntax-checked, and preprocessing/domain-label application were smoke-tested on a small synthetic dataset. The full 238,442-row dataset was not run here because it was not included in the uploaded ZIP files.
