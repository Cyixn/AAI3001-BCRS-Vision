# Continue the team annotations

The local C04 workbench runs at <http://127.0.0.1:8767/>. It stages the 48
team-owned C04 photos without changing Google Drive. Ten of those photos were
already used in the frozen `pilot50-v1` and appear read-only; the other 38 can
be checked here. The draft queue is ignored by Git and saved locally at
`data/annotations/c04-next-draft.jsonl`.

To start it again from the repository root:

```powershell
.venv\Scripts\python.exe -m bcrs_vision.annotation_workbench data/annotations/c04-next-draft.jsonl --images-root data --port 8767
```

For each pending image, choose **Plastic bottle** or **Metal can**, check the
green suggested box, and redraw it where needed by dragging from one corner
to the other **or clicking two opposite corners**. The first click shows an
amber starting point; the second finishes the green box. Press Esc to cancel.
Include only the visible portion if the container is cut off. The optional
visible-evidence fields may be left unassessed. Use **Skip unusable photo**
when it cannot support a container annotation. **Save check & next** writes
immediately, so the page can be closed and reopened without losing progress.

The initial green boxes are unverified model suggestions. The current detector
often mistakes a can for a bottle, so its proposed type is never treated as
ground truth. Class hints for previously seen C04 products come from the
reviewed pilot labels. Neither suggestions nor checked drafts are added to
training automatically. The team still needs to confirm whether each named
six-photo set depicts one physical container and how its capture sessions
should be grouped; only then should this draft be converted to a validated
manifest and a new group-safe split. Do not edit the frozen `pilot50-v1` split.

To seed a new local folder in a fresh queue, use `--seed-folder` only when the
queue path does not already exist. Seeding refuses to overwrite saved reviews.
