# Tabular data used by the checkout

LibMOON's MIT license covers its software. Dataset attribution and source terms
are recorded separately below. The three CSVs are unchanged by this documentation
update. New wheels and source distributions do not include these CSV files; users
provide them separately through `data_root`. Row counts describe the raw files,
before loader filtering and splitting.

| File relative to `libmoon/problem/mtl/mtl_data` | Raw rows | Source |
|---|---:|---|
| `adult/adult.csv` | 48,842 | UCI Adult; historical mirror: [Wenruliu / Kaggle](https://www.kaggle.com/wenruliu/adult-income-dataset) |
| `credit/credit.csv` | 30,000 | UCI Default of Credit Card Clients; historical mirror: [UCI ML / Kaggle](https://www.kaggle.com/uciml/default-of-credit-card-clients-dataset) |
| `compas/compas.csv` | 7,214 | ProPublica, `compas-scores-two-years.csv` |

## Adult

Attribution: Barry Becker and Ronny Kohavi (1996), *Adult*, UCI Machine Learning
Repository, [DOI 10.24432/C5XW20](https://doi.org/10.24432/C5XW20).
The [UCI dataset page](https://archive.ics.uci.edu/dataset/2/adult) declares
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
The checkout CSV uses the mirror's column names, including `educational-num` and
`gender`. An offline audit on 2026-10-02 verified the pinned official UCI archive and
reconstructed all 48,842 rows in their recorded checkout order: adult.test precedes
adult.data; delimiter whitespace and the test-file comment are removed, and
test labels lose their terminal period. All 732,630 cells match after mapping
column names. This verifies content equivalence, not the historical download
route or CSV byte identity. The checkout file remains unchanged.

## Default of Credit Card Clients

Attribution: I-Cheng Yeh (2009), *Default of Credit Card Clients*, UCI Machine
Learning Repository, [DOI 10.24432/C55S3H](https://doi.org/10.24432/C55S3H).
The [UCI dataset page](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
declares [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
The historical mirror supplies a CSV named `UCI_Credit_Card.csv`; LibMOON stores it
as `credit/credit.csv`. Its identity is recorded in the source repository's data
receipt. An offline audit on 2026-10-02 verified the pinned official UCI archive,
read the XLS second row as headers and renamed the outcome column. All 750,000
cells (30,000 rows, 25 columns) match numerically in the same row order. CSV
numeric formatting may differ from XLS storage; the checkout CSV is unchanged.

## COMPAS

Attribution: ProPublica, [Machine Bias data and analysis](https://github.com/propublica/compas-analysis).
The checkout file is byte-identical to `compas-scores-two-years.csv` at upstream
commit `bafff5da3f2e45eca6c2d5055faad269defd135a` (verified 2026-10-02), with SHA256
`c451db85908b2f7fef1d83203bedf6b71ecda0d5af468d82ae62178f91d0cc7d`.
The inspected upstream tree does not contain a license file. Redistribution terms
remain an explicit release-review item; the project's MIT notice is not assigned
to this dataset.

## Data loaded separately

CelebA and MultiMNIST image data are obtained separately and are not among the
three tabular CSVs. Their acquisition instructions remain in their data folders.
User-supplied datasets retain their own attribution and terms.

## Rechecking UCI content equivalence

Run `python scripts/audit_bundled_uci_values.py --output <receipt.json>` from a
checkout retaining `reports/data-provenance/` with the pinned UCI archives and
reader wheel. See `docs/validation/uci-value-comparison-20261002.json` for source
hashes and comparison counts. This offline check verifies raw values and order;
it does not rerun training or prove the original mirror acquisition history.
