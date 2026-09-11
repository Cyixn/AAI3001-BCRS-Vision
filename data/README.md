# Dataset directory

Image data and annotations are excluded from Git by default. Keep local files under the following structure:

```text
data/
  raw/           Unmodified team captures
  external/      Downloaded public data with provenance records
  interim/       Converted or quality-reviewed data
  processed/     Model-ready images and labels
  annotations/   Source annotations and reviewed exports
  splits/        Versioned train, validation, and test manifests
```

Do not move an image between splits without regenerating and versioning the split manifest. Do not commit personal information, bystanders, location metadata, or third-party images without appropriate permission.

Each released dataset version should include:

- annotation-guide version
- class and attribute counts
- physical-container and capture-session counts
- split-generation method and seed
- provenance records
- known limitations
- annotation quality-review summary

The canonical annotation exchange format is JSON Lines. See
`data/examples/pilot-manifest.example.jsonl` for a complete record and
`docs/dataset-workflow.md` for the validation, splitting, reporting, and export workflow.
