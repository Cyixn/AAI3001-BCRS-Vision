# Contributing

## Working agreement

After the initial repository setup, make changes on a short-lived branch and request a review before merging into `main`. Keep commits focused and describe the project change, not the tool used to make it.

Suggested branch names:

```text
data/pilot-annotations
model/detector-baseline
app/capture-screen
docs/poster-draft
```

## Dataset changes

- Never commit raw photographs, downloaded datasets, trained weights, or secrets.
- Assign physical-container and capture-session IDs before annotation.
- Preserve original captures under `data/raw/`; create corrected or converted copies elsewhere.
- Record the licence and source version before using public data.
- Run validation before sharing a manifest.
- Regenerate all splits if grouping information changes.
- Keep the held-out test split closed during model selection.

## Local checks

From the repository root:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m unittest discover -s tests -v
bcrs-data validate data/examples/pilot-manifest.example.jsonl
```

Use `python` instead of `py` on systems where that is the configured launcher.

## Reporting experiments

Record the dataset version, split seed, model checkpoint, configuration, metrics, runtime environment, and observed failure cases. Do not report only the best run; retain enough information for another member to reproduce the result.
