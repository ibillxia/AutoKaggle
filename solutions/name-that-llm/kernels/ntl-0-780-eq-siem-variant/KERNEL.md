# ntl-0-780-eq-siem-variant

- Kaggle kernel: `ibillxia/ntl-0-780-eq-siem-variant` (private), image `gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f`, machine `NvidiaTeslaT4`.
- Source: self variant of siemmebrahtu/blend-siemina-ntl-07-public (0.775 base), single-variable change: four bi-cluster reader weights set equal 0.209075 x4 (total 0.8363 unchanged; 55 cells, only one weight line differs from the siem775 original).
- Result: submitted ref 60604785, LB 0.764 (-0.016 vs team best 0.780, -0.011 vs the siem775 base). Equal-weight transplant did not transfer to the siem base; do not resubmit same bytes. Exploration record: `../../reports/EXPLORE_20261228.md`.
- Notebook as pushed: `blend-siemina-ntl-07-equal-readers.ipynb`, 691981 bytes, md5 `d4582d95e30e11ab8997ce38b0d7fe9e`, 55 cells / 52 code cells, largest code cell 450146 chars.
- Notebook vendored here in archive-stripped form (94977 bytes vs 691981 as pushed): code/markdown verbatim except 29 embedded encoded-archive strings (602955 chars total, incl. the 449805-char payload in cell 48) replaced by empty-string placeholders annotated with original length, ipynb md5 and source kernel. Outputs cleared.
- Full record: see `../../reports/FORK780EQSIEM_REPORT.md`.
