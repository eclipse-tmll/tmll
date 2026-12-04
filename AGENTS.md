# AGENTS.md

Guidance for AI coding agents working in TMLL (Trace-Server Machine Learning Library).
Human contributors: see [CONTRIBUTING.md](CONTRIBUTING.md); this file does not replace it.

## Layout

| Path | What it is |
|---|---|
| `tmll/` | The library: `tmll_client.py` (TSP client), `ml/modules/` (analyses), `common/` (models), `services/`, `utils/`, `mcp/` (MCP server and CLI) |
| `tmll/tsp/` | Git submodule (tsp-python-client). Run `git submodule update --init` or `import tmll` fails |
| `tests/` | The test suite (`tests/assistant/`, `tests/rag/` mirror the packages). `pytest.ini` sets `testpaths = tests` |
| `tmll/assistant/` | The assistant service and its modules: `service.py` (HTTP service for Trace Compass), `control_flow_probe.py` (TSP reads), `periodic_jitter.py` (late-cycle detection) and `cache.py` (per-trace SQLite cache). Run the service with `python -m tmll.assistant.service` |
| `tmll/rag/` | Retrieval layer for the assistant. `tmll/rag/knowledge/` holds the documents; `tmll/rag/storage/` is a generated, git-ignored index |

## Setup and tests

```bash
git submodule update --init
pip install -r requirements.txt -r requirements-dev.txt
pytest -v
```

- CI (`.github/workflows`) runs `pytest` on Python 3.10, 3.11 and 3.12 against a live Trace Server.
- `tests/test_tmll_client.py` needs a Trace Server on `TEST_TSP_PORT` (default 8081) and **erases that server's traces and experiments**. Use a throwaway workspace and port. Without a server, skip it: `pytest --deselect tests/test_tmll_client.py`.
- The RAG and assistant tests need the optional dependencies in `requirements-assistant.txt` (chromadb, sentence-transformers, pyyaml) and skip without them. `requirements.txt` is what `setup.py` installs, so do not add heavy optional dependencies to it.
- New code comes with tests in the same commit. Keep logic that can be tested without a Trace Server in pure functions.

## Commits

The history uses short, imperative subjects, mostly Conventional Commits:
`feat(scope): ...`, `fix: ...`, `chore(update): ...`, `docs: ...`, `refactor(mcp): ...`, `test(...)`.
Older commits use `[FIX]`, `[UPDATE]` and `[TEST]` prefixes; do not add new ones.

- Subject: lowercase after the prefix, imperative, about 72 characters or fewer, no trailing period.
- Body (when the change is not obvious): wrap at about 72 columns and say why, not just what. Contributing guidelines ask for the problem, the solution and the impact; link issues with `Fixes #N`.
- Every commit carries a `Signed-off-by:` line with the author's real name and the email on their Eclipse Contributor Agreement. Use `git commit -s`. The DCO check depends on it.
- If an AI assistant wrote part of the change, say so in a trailer or the body.
- One logical change per commit. Each commit builds and passes `pytest` on its own, and includes its own tests, docs and ignore-file entries. Do not split a feature into "code", "tests" and "gitignore" commits.
- Do not push, force-push or open PRs unless asked. PRs use `.github/PULL_REQUEST_TEMPLATE.md` (What it does, How to test, Follow-ups).

## Conventions

- Python, type-hinted, docstrings in reST style (`:param x:`, `:return:`), as in `tmll/ml/modules/`.
- Outputs are keyed by output **ID**, not name. Use `experiment.get_output_by_id` and the helpers in `ml/modules/base_module.py`; names can repeat across traces.
- In the MCP server, stdout carries the protocol. Log to stderr only and never `print`.
- Do not commit traces, `.env`, `.tmll_cache/` or `tmll/rag/storage/`.
- Security issues are reported privately; see `SECURITY`.
