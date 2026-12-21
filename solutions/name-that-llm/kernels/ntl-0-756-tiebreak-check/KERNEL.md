# ntl-0-756-tiebreak-check

- Kaggle kernel: `ibillxia/ntl-0-756-tiebreak-check` (private), image `gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f`, machine `NvidiaTeslaT4`.
- Source: self-built variant of fork756 (lightningv08 0.756) + aik tie-break transplant.
- Mechanism: LoRA24/cl5 sibling tie-break + house-first grafted into 0.756 pipeline; rehearsal only on proxy eval fake-test, not submitted.
- Notebook as pushed: `ntl-0-756-tiebreak-check.ipynb`, 477802 bytes, md5 `40597c3c09e6e142af5b902749a684ba`, 61 cells / 58 code cells, largest code cell 39034 chars.
- The notebook itself is **not** vendored in this repo: several generations embed a ~450-516KB base64 archive cell (flash-pair / pipeline payload), so only `kernel-metadata.json` (mounts, image, sources) and this note are synced. The exact bytes are identified by the md5 above and live in the Kaggle kernel / source notebook; zero-change forks are byte-identical to their source except where the report states otherwise.
- Full record: see the matching report in `../../reports/`.
