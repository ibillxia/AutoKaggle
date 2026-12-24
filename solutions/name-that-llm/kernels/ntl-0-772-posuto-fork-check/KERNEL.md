# ntl-0-772-posuto-fork-check

- Kaggle kernel: `ibillxia/ntl-0-772-posuto-fork-check` (private), image `gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f`, machine `NvidiaTeslaT4`.
- Source: posuto/ntllm-0772-all5 (claimed 0.772, unproven).
- Mechanism: omer769 three readers + Gemma4-31B w0.2652 + Olmo-3.1-32B w0.1637, no supervisor; zero-change fork, ref 60406808.
- Notebook as pushed: `ntllm-0772-all5.ipynb`, 952615 bytes, md5 `f85966a153e452f05a81ef91adb3060b`, 60 cells / 51 code cells, largest code cell 481560 chars.
- The notebook itself is **not** vendored in this repo: several generations embed a ~450-516KB base64 archive cell (flash-pair / pipeline payload), so only `kernel-metadata.json` (mounts, image, sources) and this note are synced. The exact bytes are identified by the md5 above and live in the Kaggle kernel / source notebook; zero-change forks are byte-identical to their source except where the report states otherwise.
- Full record: see the matching report in `../../reports/`.
