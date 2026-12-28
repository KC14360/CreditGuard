# Dataset Attribution & Licensing Notice

## Scope Separation

The MIT License in [`LICENSE`](LICENSE) applies **only** to original CreditGuard source code, configuration, tests, and documentation written in this repository.

It does **not** cover, relicense, or redistribute any external dataset—including the public ULB Credit Card Fraud Detection dataset (`creditcard.csv`).

## Public ULB Credit Card Fraud Detection Dataset

- **Dataset Name:** Credit Card Fraud Detection (European cardholders, September 2013)
- **Origin / Research Group:** Machine Learning Group (MLG) – Université Libre de Bruxelles (ULB)
- **Common Distribution:** Kaggle (`mlg-ulb/creditcardfraud`)
- **Local Expected Path (Git-ignored):** `data/raw/creditcard.csv`
- **Redistribution Policy:** Do **not** commit, copy, or redistribute `creditcard.csv` in this Git repository. Each user must obtain the dataset directly from an authorized source and comply with its applicable license and terms of use (e.g., DbCL / Kaggle dataset terms).
- **Schema Notes:**
  - `Time`: Seconds elapsed between each transaction and the first transaction in the dataset (not a calendar timestamp).
  - `V1`–`V28`: Anonymized PCA-transformed numerical features. Their real-world meanings are unavailable and must not be fabricated.
  - `Amount`: Transaction amount reported in the benchmark (do not assume currency beyond source documentation).
  - `Class`: Binary benchmark label (`1` = fraud, `0` = non-fraud).

## Key Citation

Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, and Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* In Symposium on Computational Intelligence and Data Mining (CIDM), IEEE, 2015.

## Independent Project Disclaimer

CreditGuard is an independent research and demonstration proof of concept. It is not an official product of Beast Insights, has no affiliation with or access to Beast Insights systems or data, and does not process or authorize real payment transactions.
