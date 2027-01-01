# Contributing to Deep Evaluator

Bug reports, new harness trace adapters, and regression tests are welcome.

## Development setup

```bash
pip install -e . pytest
pytest -q
```

## Guidelines

- Keep judge inputs strictly blinded: trace adapters must never write scores, ground-truth targets, or release names into `raw_trace.jsonl` or `artifacts/`.
- Add unit tests that run offline with no model API calls for every adapter or contract change.
- Run `pytest -q` and `python -m studies.attribution_cases` before opening a pull request.
