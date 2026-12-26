# ntl-0-791-posuto-fork-check

- Kaggle kernel: `ibillxia/ntl-0-791-posuto-fork-check` (private), image `gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f`, machine `NvidiaTeslaT4`.
- Source: posuto/ntllm-0791-verified775-pair-five-wcal-sol (claimed 0.791, UNPROVEN, author board 0.768).
- Mechanism: verified775 base + pair-five lineage (five bi-cluster readers incl. Olmo32 + Qwen3-14B pair reader, pair share 0.45); zero-change fork, kernel queued at packaging time, no ref/score yet.
- Notebook as pushed: `ntllm-0791-verified775-pair-five-wcal-sol.ipynb`, 709812 bytes, md5 `c027fede712c38da1f517d653a37b7b7`, 59 cells / 55 code cells, largest code cell 450146 chars.
- The notebook itself is **not** vendored in this repo: several generations embed a ~450-516KB base64 archive cell (flash-pair / pipeline payload), so only `kernel-metadata.json` (mounts, image, sources) and this note are synced. The exact bytes are identified by the md5 above and live in the Kaggle kernel / source notebook; zero-change forks are byte-identical to their source except where the report states otherwise.
- Full record: see the matching report in `../../reports/`.
