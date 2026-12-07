# Validation record, 2026-12-07

| Category | Result | Evidence / limit |
|---|---|---|
| Installation | PASS | Python 3.12 with PyTorch 2.10.0+cpu and Matplotlib already available locally; fresh CI install is configured but has not run on GitHub. |
| Build | PASS | Python source imports; no compilation step. |
| Application startup | PASS | `py -3.12 -m nanolm.experiment` completed. |
| Project unit tests | PASS | `py -3.12 -m unittest discover -s tests -v`: 3 tests passed. |
| Upstream applicable attention smoke | PASS | Invoked upstream `test_ch03.py::test_mha` directly; completed. |
| Full upstream pytest suite | NOT RUN | `pytest` missing from local Python 3.12; original pre-change attempt failed at startup. The full educational upstream suite is outside NanoLM's focused smoke check. |
| API endpoints | NOT RUN | No HTTP API. |
| Frontend | NOT RUN | No frontend. |
| Dependency compatibility | PASS | Local PyTorch 2.10.0+cpu executed both attention paths; GitHub CI matrix not yet run. |
| Exposed secrets | PASS | Pattern scan of original NanoLM source/config found no credential-like assignments; no credentials required. |
| License and attribution | PASS | Pinned upstream ZIP retains Apache-2.0 `LICENSE.txt`, copyright headers and citation; original work has MIT `LICENSE`. |
| Benchmark authenticity | PASS | Raw JSON/CSV/PNG generated from actual CPU run; rerun reproduced both test perplexities exactly. Single-run timings are not a performance benchmark. |
| GPU experiment | NOT RUN | Installed PyTorch is CPU-only; GPU configuration documented. |

The original project scope is complete as a CPU research smoke project. Natural-language multi-seed research and GPU measurements are follow-up experiments, not claimed results.
