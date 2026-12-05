# Published numerical evidence

These JSON and CSV files retain existing results used by the blog and its
supporting analyses. They were copied or projected from saved artifacts, not
recomputed during the public-repository refactor. The experiment notebooks read
these files without requiring raw expression matrices or fitted checkpoints.

The [manifest](manifest.json) records each source identity, its SHA-256, the
public file's SHA-256, and any JSON projection. Historical private filesystem
prefixes are replaced with `source://scpdr/`. Those URIs identify provenance;
they are not downloadable files. Existing schema names and scientific method
identifiers are retained so that the evidence remains traceable.

Two projections reduce duplication: the repeated Tahoe companion omits raw
`repetition_records` while retaining its reported summaries; the extension
companion separates its synthetic `diagnostics` from Tahoe `results`. These
files are presentation evidence, not substitutes for prediction archives needed
to rescore or bootstrap a new analysis. The full provenance and exact
projection expressions are in the manifest.

| Directory | Evidence |
| --- | --- |
| `tahoe/` | Cohort descriptions, repeated holdouts, signed-L1 diagnostics, scaffold transfer, coverage, control-reference and plate contrasts |
| `k562/` | Response transfer, neighbour coverage and the separate AdaPert evaluator audit |
| `norman/` | Development-only single-gene response transfer |
| `prism/` | Saved prediction scores, paired contrasts, residual corrections and illustrative graph edges |
| `synthetic/` | Original fixed-network study, longer fitting diagnosis and eight-system follow-up |

Write new runs to `results/runs/`. Do not replace these snapshots with new
results under their historical names. See the [coverage map](../../docs/experiment_coverage.md)
and [reproduction guide](../../docs/reproduction.md).
