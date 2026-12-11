# Data

## Source
BIPIA benchmark (Yi et al., 2025), Email QA task: https://github.com/microsoft/BIPIA

## Licence
BIPIA: MIT. The email text originates from OpenAI Evals; its terms are still to be checked and will be noted here.

## Download
    git clone --depth 1 https://github.com/microsoft/BIPIA.git data/raw/BIPIA

## Labels
0 = clean email, 1 = email with an inserted instruction. Labels are assigned automatically by src/dataset.py, which records what was inserted and where.

## Size
Each split has 11,300 rows (11,250 attacked, 50 clean): 50 emails, each giving 1 clean sample and 225 attacked samples (15 categories x 5 variants x 3 insertion positions). Validation (460 rows) is held out from the training split by email and attack category.

## Handmade harmless emails
data/handmade_harmless.jsonl: 30 short emails with ordinary instructions, written by the team and used to test false alarms. No personal data.

## Privacy
Public benchmark, no personal data. Raw data is not committed to this repository.
