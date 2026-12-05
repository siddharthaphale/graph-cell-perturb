# Reading results and reproducing experiments

The [notebook index](../README.md#notebooks) and [coverage map](experiment_coverage.md)
are the starting points. Empirical notebooks read committed numerical evidence
from `results/published/`; they do not launch fitting or write figures. The two
walkthroughs contain small illustrative computations.

All commands below are instructions for future runs. None was run
during this refactor. Code, notebook and test changes received static review
only; numerical equivalence in the public environment remains unverified.

The editable YAML recipes are now at most 20 lines. Stochastic runs
use seed 42 and one fitting repetition by default. There is no historical
replay mode; these commands produce new runs under the compact settings.
Archived numerical results remain available for the report notebooks.
See the [configuration guide](configuration.md) for repeat semantics, source
manifests, and single-repeat uncertainty.

## Environment and paths

Use an editable clone and Python 3.12. From the repository root:

```bash
uv sync --locked --extra analysis
```

Choose the resulting `.venv` kernel in your notebook editor. Add `--extra prepare`
when preparing raw expression data, molecular fingerprints, or Norman inputs.
The analysis extra provides Matplotlib and a kernel; the prepare extra includes
AnnData, pandas, PyArrow, RDKit and h5py. The AdaPert publication evaluator needs
its own upstream environment; it is not part of the project's lockfile.

`graphperturb.utils.paths` resolves resources from this editable checkout.
Standalone wheel installations do not contain configurations, data manifests or
published evidence. Standard workflow outputs go to ignored `results/runs/`;
commands with `--output` require an explicit destination. Bindings files resolve
their relative input paths beside the bindings file. Do not write new runs over
`results/published/` or over source artifacts.

Three levels of reproduction have different prerequisites:

| Task | Required inputs |
| --- | --- |
| Read tables and draw report plots | Editable package, analysis extra, committed published snapshots |
| Recompute metrics and uncertainty | Full aligned prediction/observation files, fixed splits, masks, shuffles and selection records |
| Prepare data and refit | Verified upstream data and graph snapshots, preparation extras, frozen experiment settings and sufficient compute |

Small retained summaries cannot reconstruct raw predictions. Historical
`source://scpdr/` URIs in the manifest identify the source archive; they are not
download endpoints. Use the source registries and published bundle links below.

## Tahoe

The committed cohort metadata and `config/data_preparation.yaml` define the
source shards and selected cells. `scripts/prepare_drug_response.py` handles
preparation; `data/source_registry.json` records acquisition and source terms.
Follow the staged release/selection boundaries in each workflow. The entry
points retain their existing configuration names to keep historical run
identities stable:

| Entry point | Configuration choices | Purpose |
| --- | --- | --- |
| `experiments/drug_generalisation.py` | `generalisation_benchmark`, `optimisation`, `information_ablation` | Repeated holdouts, optimization checks and input ablations |
| `experiments/compound_transfer.py` | `compound_generalisation`, `training_coverage` | Scaffold-separated transfer and coverage curves |
| `experiments/control_and_plate_transfer.py` | `control_reference`, `plate_transfer` | Control-reference and plate comparisons |

The additional diagnostic entry point rescores saved signed mean predictions:

```bash
uv run --locked python experiments/tahoe_response_diagnostics.py score \
  --inputs /path/to/tahoe-bindings.yaml \
  --output results/runs/tahoe_response_diagnostics/reproduction
uv run --locked python experiments/tahoe_response_diagnostics.py across-plate \
  --inputs /path/to/repeated-bindings.yaml \
  --output results/runs/tahoe_across_plate/reproduction
```

Both use `config/tahoe_response_diagnostics.yaml`. The bindings YAML must
enumerate the **complete intended panel**, not a single illustrative prediction:

- `sources`: records with `name`, `cohort` (`repeated` or `fresh`), `task`,
  `predictions`, `observed`, `shuffle_mappings`, `metadata`, `repetition`,
  `orientation`, `seed_index`, `method`, and `eligible_ranking_lines`.
- Repeated sources require a repetition and frozen shuffle mappings; orientation,
  seed index and method are null. The repeated report requires every declared
  repetition; set `--repeats` to match the saved inputs. Fresh sources require
  metadata, orientation, seed index and method.
  Unused optional fields are explicitly null.
- `target_distances`: a list (empty when not requested). Each entry declares
  `name`, `graph`, `compounds`, `fitting_rows`, `source_names`, `reference_method`
  and `model_method`. The graph contains `manifest.json` and `graph.npz`;
  compounds are a CSV with drug/target annotations and fitting rows a Parquet
  file with split/drug identities.

`prepare-observed --prepared <released-query-directory> --output <fresh-directory>`
can materialize observed means from an already released query artifact. It is
not a substitute for the workflow's release boundary. Signed-L1 discrimination,
Euclidean MRR, Pearson correlation and response-ranked gene recovery are different
metrics and retain their distinct definitions.

## K562 and AdaPert

[The source manifest](../data/genetic_perturbation_sources.json) pins the AdaPert
revision and all input/checkpoint hashes. Populate `external/AdaPert` at revision
`2c52f27d5c4a03f679b203963bdbe1a8fe9d016d`. Obtain expression and splits from its
linked Zenodo release, GenePT from its linked release, graph and gene sets from
the pinned TxPert revision, and three checkpoints from AdaPert v1.0. Retain their
upstream terms; the repository's MIT license does not relicense these artifacts.

The preparation reader expects this layout beneath the AdaPert checkout:

| Artifact | Path |
| --- | --- |
| Expression | `research/cache/K562_single_cell_line/de_adata_test.h5ad` |
| Split | `research/cache/K562_single_cell_line/splits/predefined/train_test_split.pkl` |
| GenePT | `research/cache/GenePT_emebdding_v2/GenePT_gene_protein_embedding_model_3_text.pickle` |
| Master gene set | `research/data/master_gene_set_sorted.csv` |
| GEARS gene set | `research/data/gears_gene_set.csv` |
| STRING | `research/data/graphs/string/v11.5.parquet` |
| Checkpoints | `checkpoints/adapert-k562-seed{1,2,3}.ckpt` |

All source hashes must match before preparation. `config/genetic_perturbation.yaml`
points to the upstream checkout and an isolated `.venv-adapert/bin/python`;
configure these paths to your verified installation. Use the pinned upstream
repository's environment instructions rather than installing its dependencies
into the public research environment. The native entry point retains its
prepare/fit/selection/evaluation stages and frozen test boundary.

Neighbour diagnostics use already scored test units and training responses:

```bash
uv run --locked python experiments/genetic_perturbation.py diagnose-neighbours \
  --prepared data/prepared/k562 \
  --selection results/runs/k562-reproduction/fits/selection.json \
  --scores results/runs/k562-reproduction/scores \
  --output results/runs/k562_neighbour_diagnostics/reproduction
```

The separate publication audit is `scripts/adapert_evaluation_audit.py`. Run it
with the upstream interpreter, using `config/adapert_evaluation_audit.yaml`:

- `pseudobulk` and `conventions`: `--pred <prediction.h5ad> --real <observed.h5ad>
  --output <new.json>`; these reproduce archived metric-convention diagnostics.
- `cell-check`: `--prepared <directory> --replay <directory>
  --cell-predictions <prediction.h5ad> --output <new.json>`; retains the original
  `0.0001` inference tolerance.
- `version-check`: `--root <prepared-audit-root> --output <new.json>` in a separate
  environment for each recorded `cell-eval` version, 0.5.43, 0.6.8 or 0.8.1.
  The root contains `prepared/` and `pred/adapert_seed{1,2,3}.npz` from the frozen
  native mean-response replay.
- `release-inference` and `release-score`: `--upstream <pinned-checkout>
  --output <new-audit-record.json> -- <original-upstream-script-arguments>`.
  These dispatch the unmodified upstream inference/DE evaluator; use its original
  argument contract and explicit prediction/output paths. Release DE scoring
  requires `cell-eval==0.5.43`. The audit record is separate from upstream output.

The later version audit covers global metrics only. The archived equation-based
Table 1 diagnostic is retained as historical evidence, with its subsequently
corrected interpretation. No checkpoint in the archived audit recovered every
published Table 9 value. The retained JSONs document this disagreement; do not
present the audit as a successful publication-score replication.

The upstream audit interpreter also needs AnnData, NumPy, pandas, SciPy, PyYAML
and Parquet support. Keep evaluator versions in separate environments, using
the recorded dependency cutoffs in `data/adapert_evaluation_sources.json` where applicable.

## Norman

`data/norman_sources.json` records the exact Figshare archive, extracted
H5AD filename, both digests and upstream license. `config/norman_preparation.yaml`
contains the preparation choices. Extract the verified archive
without modifying the processed expression values:

```bash
uv run --locked --extra prepare python experiments/norman_response.py prepare \
  --source /path/to/verified-norman.h5ad --output data/prepared/norman
uv run --locked --extra prepare python experiments/norman_response.py fit \
  --inputs /path/to/norman-bindings.yaml \
  --output results/runs/norman_response/reproduction
```

The fit bindings require `prepared`, `graph_nodes`, `graph_edges`, `rewired_edges`
(a list of five files), `genept_pickle`, and `genept_sha256`. Reuse the frozen K562
STRING biological graph and its five rewires, plus the verified GenePT source.
The fit config preserves leave-one-training-target-out selection. The prepared
512-gene panel retains eligible target genes and fills the remaining slots by
variance in training treatments and fitting controls. New splits use the configured
seed; the archived study used 61 training and 20 validation targets. The final
test remains reserved throughout.

## PRISM

The [PRISM guide](prism_signaling.md#reproduce-the-core-comparison) links the
original full prepared archive and the core calibration/fitting/scoring commands.
Use the original `prism20q2_graph_v1_1/` bundle and its pinned manifest, not the
small metadata directory committed under `data/prism/`.

Raw rebuilding requires the dated HGNC and OmniPath snapshots named in
`data/prism/source_manifest.json`. Their listed URLs are mutable discovery
endpoints and may no longer deliver the pinned bytes. Obtain the exact snapshots
or use the prepared archive; do not update expected digests to accept new data.
The reference builder used NumPy 1.26.4, pandas 2.2.3 and RDKit 2025.9.3. These
historical build versions differ from the current research lockfile; use a
separate environment when rebuilding the frozen archive.

The shrinkage stage requires a complete neural study (including its inner-fold
predictions and frozen selection) and its independent verification record. The
public `mean-reference` stage writes the fitting-drug baseline archive, and
`verify` independently checks preprocessing, selection and checkpoint replay:

```bash
uv run --locked python experiments/prism_signaling.py mean-reference \
  --dataset "$PRISM_BUNDLE" --output results/runs/prism-mean-reference
uv run --locked python experiments/prism_signaling.py verify \
  --dataset "$PRISM_BUNDLE" --run /path/to/completed-study \
  --mean-reference results/runs/prism-mean-reference \
  --elastic-reference results/runs/prism-elastic-net \
  --output results/runs/prism-study-verification
uv run --locked python experiments/prism_signaling.py shrink \
  --dataset "$PRISM_BUNDLE" --source /path/to/completed-study \
  --verification results/runs/prism-study-verification \
  --output results/runs/prism-shrinkage
uv run --locked python experiments/prism_signaling.py summarize \
  --dataset "$PRISM_BUNDLE" --inputs /path/to/prism-predictions.json \
  --output results/runs/prism-paired-comparisons
```

For matched-control fitting, pass `--control rewired` or `--control permuted`.
With `--repeats 2`, calibration and fitting create `seed_42/` and `seed_43/`
beneath their output directories; one repeat writes directly to the output.
`verify` and `shrink` accept those
grouped directories or an individual complete run; verification derives the
available contrasts from the saved study. Use the complete elastic-net run
directory from the core comparison as `--elastic-reference`.

The comparison JSON contains `dataset_manifest_sha256` and `models`. Each model
maps to records with `seed`, `predictions` and `sha256`; paths resolve beside the
JSON. Supply every configured seed for stochastic arms: 42 by default, or
42 and 43 for two repeats. A deterministic
reference has one record with null seed. The resolved recipe declares the contrast pairs,
2,000 bootstrap draws and the configured bootstrap seed. All predictions must share the
original axes, observations, mask and fitting means. Intervals average fit scores,
not ensemble predictions. Outputs are numerical CSV/JSON, not saved figures.

`experiments/prism_residual.py` retains the cross-fit, fit and score workflow for
corrections on elastic net; see the [residual guide](prism_signaling.md#residual-corrections-on-the-elastic-net-reference).
The 39 glioma holdout lines remain unscored in these development comparisons.

## Synthetic response laws

The default `experiments/synthetic_graphs.py` workflow is the eight-system
comparison. The fixed-network response-law study is a separate selector
using the compact recipe's seed and repeat count:

```bash
uv run --locked python experiments/synthetic_graphs.py --study fixed-network run \
  --output results/runs/synthetic-fixed-network
uv run --locked python experiments/synthetic_graphs.py --study fixed-network extend-prepare \
  --source results/runs/synthetic-fixed-network --output results/runs/synthetic-longer-fitting
uv run --locked python experiments/synthetic_graphs.py --study fixed-network extend-fit \
  --source results/runs/synthetic-fixed-network --output results/runs/synthetic-longer-fitting
uv run --locked python experiments/synthetic_graphs.py --study fixed-network extend-score \
  --source results/runs/synthetic-fixed-network --output results/runs/synthetic-longer-fitting
```

The original `run` comprises `prepare`, `memorize` and `fit`. Its fixed network
has 16 nodes, six output genes, 256 fitting/256 validation/1,024 test inputs and
1,500 fitting updates; the later diagnosis uses 6,000 updates. Do not substitute
the newer eight-system generator for this historical comparison. Both studies
retain their original selection and held-input boundaries.

The amplitude-sweep and readout diagnostic results are retained in the same
published snapshot. Their original producer scripts were not found in the
available source repository, so these two diagnostics are evidence-only; the
`extend-*` stages do not regenerate them. Their existing values and recorded
contracts are preserved without inventing a replacement computation.
