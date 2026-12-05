# PRISM 20Q2 signaling benchmark

PRISM measures depletion after drug treatment. The target is the
replicate-collapsed log-fold change for a treatment in a cell line. We joined the
PRISM primary screen to pretreatment DepMap expression by stable cell-line ID.
A treatment entry is identified by its Broad ID and can differ from a unique
drug molecule. [PRISM release](https://doi.org/10.6084/m9.figshare.20564034.v1) ·
[DepMap release](https://doi.org/10.6084/m9.figshare.12280541.v4)

## Frozen cohort and graph

The original 1,000 treatment entries and 563 cell lines remain in the cohort.
The 524 non-glioma lines were divided by tissue into 418 fitting and 106
development-validation lines. The 39 reserved glioma lines were unscored. All
models use the same mask, covering 855 chemistry- and graph-eligible entries
and finite measured responses. It includes 349,251 fitting and 88,659
validation observations. Missing values remain masked. The frozen
[cell and treatment axes, split, and required bundle digests](../data/prism/)
are included for inspection.

Historical panel design followed an inspection of glioma plate-repeat
reproducibility. Panel ranking also used the full 524-line development pool.
The reported development split contains 101 lung and five soft-tissue lines.
These comparisons describe this fixed, inspected cohort. The preliminary
within-screen residual plate-repeat correlation was 0.409 (95% interval
0.364–0.452).

We used existing Broad Repurposing Hub annotations to map compound targets
through HGNC and UniProt. RDKit produces radius-two, 2,048-bit Morgan
fingerprints. The graph keeps 529 target seed proteins and their immediate
neighbors, with uniquely aligned DepMap expression. We retained directed,
literature-supported OmniPath interactions with evidence from SIGNOR or SPIKE
and CC0 or CC BY terms for all contributing sources. Ambiguous identifiers and
non-unique complex mappings were excluded. The result has 1,778 proteins,
with 2,029 activation, 1,072 inhibition, and 43 conflicting-effect edges.
Explicit computational inverse relations give 6,288 message edges.
[OmniPath](https://omnipathdb.org/) · [Examples with edge-level attribution](../results/published/prism/egfr_example_edges.csv)

## Model and controls

Each protein starts with a learned embedding and the corresponding scaled
expression for the cell. A relational layer transforms each sender's state
by relation, gates the message when applicable, and averages incoming
messages separately per relation. Those means are added to a learned root
transform. The local gate sees sender and receiver states. The local+global
gate also sees a PCA-based whole-cell representation. All three models pool
over a compound's target nodes and use the same downstream fingerprint and
cell-context inputs to predict a residual above the fitting-cell compound
mean.

The no-propagation target-pooling control pools target states without
sending messages.
The fingerprint/context MLP omits graph inputs. Rewiring preserves the source
and receiver degree by directed relation and rebuilds the inverse edges.
Expression shuffling moves node and global expression together within each
actual partition. Each control uses one fixed randomization across three
optimization seeds. Three tissue-group folds within the fitting partition
select learning rate and stopping epoch. Expression fitting and compound
means are refit inside each fold. The per-drug elastic net uses a wider
2,000-gene feature panel and a fitting-domain search that includes the
compound mean as a fallback.

## Saved results

| Method | Equal-drug MSE | Within-drug concordance | Precision@20 |
| --- | ---: | ---: | ---: |
| Fitting-cell compound mean | 0.679453 | 50.00% | 47.88% |
| Static R-GCN | 0.683643 | 50.63% | 47.56% |
| Local gates | 0.683637 | 50.64% | 47.58% |
| Local+global gates | 0.683626 | 50.63% | 47.53% |
| Static R-GCN with selected shrinkage | 0.674915 | 51.50% | 47.70% |
| 2,000-gene per-drug elastic net | 0.661943 | 52.76% | 47.59% |

Equal-drug MSE averages observed squared error within each treatment before
averaging across treatments. Concordance asks if a model orders cell lines
correctly for the same drug, with half credit for prediction ties and observed
ties omitted. Precision@20 asks whether the 20 most sensitive drugs for a
given line appear in its predicted top 20. Neural scores average three
separately evaluated fits.

![Paired PRISM MSE differences for gates, rewiring, shrinkage, and elastic net.](assets/prism/prism_paired_results.png)

Negative differences favor the first model in each contrast. Gate and rewiring
intervals cross zero. Shrinkage reduced static-model error relative to its own
unscaled fit, while the 2,000-gene elastic net lowered equal-drug MSE by 2.6%
relative to the compound mean. Its top-20 recovery was slightly lower. The
exploratory 95% intervals resample paired validation lines and, for neural
comparisons, paired optimization seeds. [All saved scores](../results/published/prism/validation_metrics.csv) ·
[Exact paired contrasts](../results/published/prism/figure_contrasts.csv)

## Build the PRISM dataset and graph

Keep the pinned PRISM and DepMap CSVs in one local directory and the OmniPath
interaction and resource snapshots plus HGNC table in another. Use the
filenames and SHA-256 checksums in the [source manifest](../data/prism/source_manifest.json).
The [preparation recipe](../config/prism_preparation.yaml) contains only graph choices.

```bash
uv run --locked --extra prepare python scripts/prepare_prism.py \
  --screen-dir "$PRISM_SCREEN_DIR" --annotations-dir "$PRISM_ANNOTATIONS_DIR" \
  --output results/runs/prism-v1.1-rebuilt
```

The builder preserves the frozen cell and treatment order and split assignments.
It verifies the rebuilt expression, responses, fingerprints, target indices,
graph, and evaluation mask against the released array digests. If verification
fails because of library differences, use the reference build versions
NumPy 1.26.4, pandas 2.2.3, and RDKit 2025.9.3.
[Builder entry point](../scripts/prepare_prism.py)

## Run the core comparison

[Download `PRISM_DepMap_20Q2_Dataset_v1.1.zip`](https://drive.google.com/file/d/1HEteG4pY8sJybt_6xT3zLVuYP2JVNi5H/view).
Extract the ZIP and set `PRISM_BUNDLE` to the `prism20q2_graph_v1_1/` directory.

The commands below create new runs with seed 42 and one fit. Use `--seed` to
choose another initialization and `--repeats 2` to request two fits. The archived
tables above summarize the original three-fit study; these defaults do not
replay those results. One-fit intervals
resample validation cells conditional on that fit and do not estimate
optimization-seed uncertainty. The runner verifies the original archive's
manifest SHA-256 against the frozen value in
[provenance.json](../data/prism/provenance.json) and checks the file digests
recorded in the manifest.

```bash
# Set PRISM_BUNDLE to the location of the full prepared bundle.
uv run --locked python experiments/prism_signaling.py check --dataset "$PRISM_BUNDLE"
uv run --locked python experiments/prism_signaling.py score --dataset "$PRISM_BUNDLE"
uv run --locked python experiments/prism_signaling.py calibrate \
  --dataset "$PRISM_BUNDLE" --output results/runs/prism-calibration
uv run --locked python experiments/prism_signaling.py fit \
  --dataset "$PRISM_BUNDLE" --calibration results/runs/prism-calibration \
  --output results/runs/prism-gates
uv run --locked python experiments/prism_signaling.py elastic-net \
  --dataset "$PRISM_BUNDLE" --output results/runs/prism-elastic-net
```

The first `score` command evaluates the fitting-line compound mean. Supply
`--predictions` with any compatible saved validation prediction file to recheck
the same axes and mask. Fitting commands can take substantial compute. A
command using `--repeats 2` and the default seed creates `seed_42/` and `seed_43/`
below its output directory. Use matching seed and repeat settings for
calibration and fitting. A one-fit command
writes directly to its output directory. Each run retains its complete
resolved settings and source archive. There are no per-seed YAML copies.
[Signaling recipe](../config/prism_signaling.yaml) ·
[Elastic-net recipe](../config/prism_elastic_net.yaml)

For a static rewired-graph control, pass `--control rewired` to both
`calibrate` and `fit`, with separate calibration and output directories. Use
`--control permuted` for expression permutation. Both controls retain one
fixed randomization across the optimization repeats. The static arm of the
original gated comparison supplies the unmodified comparator.

Save the deterministic reference, verify each fitted run, then select shrinkage:

```bash
uv run --locked python experiments/prism_signaling.py mean-reference \
  --dataset "$PRISM_BUNDLE" --output results/runs/prism-mean
uv run --locked python experiments/prism_signaling.py verify \
  --dataset "$PRISM_BUNDLE" --run results/runs/prism-gates \
  --mean-reference results/runs/prism-mean --elastic-reference results/runs/prism-elastic-net \
  --output results/runs/prism-verification
uv run --locked python experiments/prism_signaling.py shrink \
  --dataset "$PRISM_BUNDLE" --source results/runs/prism-gates \
  --verification results/runs/prism-verification --output results/runs/prism-shrunk
```

The public entry point covers the gated comparison, matched controls, elastic
net, residual shrinkage, and paired summaries (`shrink` and `summarize`). See the
[reproduction guide](reproduction.md#prism) for input contracts. The
[PyG walkthrough](../notebooks/walkthroughs/prism_relational_message_passing.ipynb)
uses PyG aggregation to demonstrate the same messages on a synthetic graph.
The timed benchmark fits use native PyTorch aggregation.

## Residual corrections on the elastic-net reference

The matched residual comparison asks whether a graph can improve predictions
from the 2,000-gene per-drug elastic net. For each of the three fitting-domain
tissue groups, the anchor selects its penalties using two-way cross-validation
on the other two groups, then refits on those groups to predict the omitted
one. The correction sees the differences between those out-of-fold predictions
and the observed fitting responses. At validation, it adds 0.25 times its
prediction to the unchanged elastic-net anchor. The reported comparison used
four epochs and three optimization seeds for each correction arm. The
receiver-only control shares the static
R-GCN's architecture and initialization. It preserves relation-specific
aggregation, with each message reading the receiving protein's own state.

| Method | Equal-drug MSE | Within-drug concordance | Precision@20 |
| --- | ---: | ---: | ---: |
| Elastic-net anchor | 0.661943 | 52.76% | 47.59% |
| + Fingerprint/context MLP | 0.661397 | 53.03% | 47.61% |
| + Receiver-only messages | 0.661277 | 53.02% | 47.58% |
| + Static R-GCN | 0.661314 | 53.03% | 47.59% |

All arms were scored on the same 88,659 observations. Relative to the anchor,
the R-GCN's MSE difference was −0.000629, with an exploratory 95% interval
of [−0.002569, +0.001316]. Relative to the receiver-only control, its difference was
+0.000037 [−0.000060, +0.000152]. The intervals resample paired validation
lines and optimization seeds from the fixed development comparison. The
small gains were shared across architectures, leaving the value of graph
propagation in this comparison unresolved.
[All per-seed scores and paired intervals](../results/published/prism/elastic_net_residual_results.json)

### Run the residual comparison

The commands use the same full prepared PRISM bundle and the completed
`results/runs/prism-elastic-net` reference from the core comparison. They create
one new seed-42 fit per correction arm; the table above retains the archived
three-fit comparison.

```bash
uv run --locked python experiments/prism_residual.py crossfit \
  --dataset "$PRISM_BUNDLE" --reference results/runs/prism-elastic-net \
  --output results/runs/prism-residual/oof_anchor.npz
uv run --locked python experiments/prism_residual.py fit \
  --dataset "$PRISM_BUNDLE" --reference results/runs/prism-elastic-net \
  --crossfit results/runs/prism-residual/oof_anchor.npz --output results/runs/prism-residual/fit
uv run --locked python experiments/prism_residual.py score \
  --dataset "$PRISM_BUNDLE" --predictions results/runs/prism-residual/fit/validation_predictions.npz
```

The `score` stage recomputes metrics and intervals from supplied predictions
without refitting. Use the same seed and repeat settings used to fit that
archive. The archived tables retain the original runtime versions and serve
as separate numerical evidence.
[Residual recipe](../config/prism_residual.yaml) ·
[Frozen tissue groups and archived reference identities](../data/prism/benchmark.json)
