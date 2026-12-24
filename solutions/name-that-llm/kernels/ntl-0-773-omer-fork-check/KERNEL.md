# ntl-0-773-omer-fork-check

- Kaggle kernel: `ibillxia/ntl-0-773-omer-fork-check` (private), image `gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f`, machine `NvidiaTeslaT4`.
- Source: omerfarukmerey 0.773 four bi-cluster readers (board-proven).
- Mechanism: fourth reader Gemma-4 31B NF4 w0.2652, phi4/q14 weights .14982/.12258, native-q8 off; fork edits only cell10+17 for public double-quant Mistral/Gemma copies (author copies private), v3 balanced device_map; ref 60412271.
- Notebook as pushed: `0-773-four-bi-cluster-readers-gemma-4-31b-nf4.ipynb`, 959734 bytes, md5 `a34c8bad0873b266a2955a0a70175308`, 58 cells / 51 code cells, largest code cell 481560 chars.
- The notebook itself is **not** vendored in this repo: several generations embed a ~450-516KB base64 archive cell (flash-pair / pipeline payload), so only `kernel-metadata.json` (mounts, image, sources) and this note are synced. The exact bytes are identified by the md5 above and live in the Kaggle kernel / source notebook; zero-change forks are byte-identical to their source except where the report states otherwise.
- Full record: see the matching report in `../../reports/`.
