# Distinguishing Biological Information from Graph Computation in Cell Perturbation Modeling

**Joyce Lu, Siddharth Aphale, and Jhankar Saxena** · Stanford CS224W

**When Do Biological Graphs Help Predict How Cells Respond?**

Predicting how cells respond to unmeasured perturbations and how familiar
drugs behave in new cell lines are central tests for virtual cell models.
Biological graphs can link an unmeasured intervention to related experiments
or define how a model passes messages between genes and proteins. We ask when
curated connectivity improves prediction beyond the molecular and cellular
features the model already receives.

Across Tahoe-100M, PRISM, Replogle K562, Norman K562, and controlled simulations, we compare
graph-based methods with strong reference predictors on defined holdouts.
Matched architectures, degree-preserving rewiring, and input ablations test
the contributions of biological information and graph computation.

[Results and methods](docs/supplement.md) ·
[PyTorch Geometric walkthrough](notebooks/walkthroughs/prism_relational_message_passing.ipynb) ·
[Run the CPU demo](#quick-start)

## Findings across four settings

| Setting | Prediction task | Main result |
| --- | --- | --- |
| **Tahoe-100M** | Mean expression change for unseen compounds or familiar compounds in unseen cell lines, evaluated separately | On 17 additional test parents in a scaffold-separated split, annotated ridge scored **0.1624 RMSE**, compared with **0.1687** for the biological graph. Differences from the matched connectivity controls were smaller, with paired intervals spanning zero. [Analysis](docs/supplement.md#additional-scaffold-separated-compounds) |
| **PRISM 20Q2** | Drug sensitivity in held-out cell lines for compounds seen during fitting | On the fixed development-validation split, per-drug elastic net lowered equal-drug MSE by **2.6%** versus the fitting-line compound mean. Precision@20 was **47.59% versus 47.88%**. Paired intervals for the gate and rewiring comparisons spanned zero. [Analysis](docs/prism_signaling.md#saved-results) |
| **Replogle K562** | Mean expression change for unseen CRISPRi knockdowns | Across 272 held-out perturbations, biological-neighbour retrieval achieved **0.0388 RMSE**, compared with **0.0444** for rewired retrieval, which fell back to the training mean. The RMSE difference versus GenePT retrieval was smaller and its paired interval included zero. [Analysis](docs/supplement.md#k562-unseen-gene-perturbations) |
| **Simulated systems** | Responses to held-out inputs under known generating mechanisms | Across eight systems, correct edges improved on rewired and nodewise controls when the response depended on neighbours. An MLP supplied with the true neighbour summary achieved lower error still. [Analysis](docs/supplement.md#comparison-across-eight-additional-systems) |

The Tahoe and PRISM comparisons also distinguish prediction error from
intervention ranking. A model can improve average error while offering little
gain in identifying a drug from its expression response or in prioritizing
drugs for a cell line. The PRISM comparison uses a shared observation mask
on 106 development-validation lines, 101 of which are lung lines. Its elastic
net uses a wider expression panel than the graph models.

## How we test what the graph adds

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/graph_information_dark.png">
    <img src="assets/graph_information.png" width="640" alt="Matched predictors share biological inputs. The graph controls compare curated, nodewise, and rewired computation.">
  </picture>
</p>

**Graph encoders.** The Tahoe and PRISM models combine molecular features and
cellular expression with biological annotations. In the matched comparisons,
rewiring changes communication partners while preserving directed degrees by
relation. Nodewise controls test predictions without cross-node communication.
In PRISM, the static relational graph convolutional network (R-GCN) sends
ungated relation-specific messages. Local gates condition on sender and
receiver protein states. Local+global gates also receive a whole-cell
expression representation. The models share target pooling and the downstream
fingerprint and context inputs.
[PRISM layer implementation](src/graphperturb/models/prism_signaling.py) ·
[Matched PRISM controls](docs/prism_signaling.md#model-and-controls)

**Response retrieval.** The K562 comparison predicts a held-out perturbation
from measured training responses. STRING neighbours and GenePT similarity
supply two ways to select those training responses. The rewiring control also
reduces training-neighbour coverage, which is part of the observed contrast.
[K562 setup and paired intervals](docs/supplement.md#k562-unseen-gene-perturbations)

## Quick start

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) on Linux x86-64 or Apple
silicon running macOS 14 or later.

```bash
git clone https://github.com/siddharthaphale/graph-cell-perturb.git
cd graph-cell-perturb
uv run --locked --no-dev python experiments/prism_signaling.py demo
```

The CPU demo uses a six-protein graph and requires no research data. It checks
native PyTorch and PyG predictions and gradients, then prints predictions for
the static, local, local+global, and no-propagation variants.
The [walkthrough notebook](notebooks/walkthroughs/prism_relational_message_passing.ipynb) follows
typed edges, expression and protein features, target pooling, and the response
head. The reported PRISM fits use native PyTorch aggregation.
[PyG adapter](src/graphperturb/models/prism_pyg.py)

## Reproduce the experiments

Start with the [reproduction guide](docs/reproduction.md). It distinguishes
reading the committed evidence, rescoring saved predictions, and fitting models.
The [coverage map](docs/experiment_coverage.md) links the blog analyses to their
notebooks, numerical evidence, and public implementation.
The [configuration guide](docs/configuration.md) explains the compact recipes,
single-repeat defaults, and explicit seed and repeat controls.

**Inspect the evidence.** The [results supplement](docs/supplement.md) gives
cohort and split definitions, evaluation metrics, paired comparisons, and
links to numerical results. The [PRISM supplement](docs/prism_signaling.md)
also documents the graph provenance, saved scores, and elastic-net residual
experiment.

**Run the workflows.** The experiment entry points and linked notebooks
describe the settings and prepared inputs for each comparison.

- **Tahoe** · [Experiment](experiments/drug_generalisation.py) · [Analysis notebook](notebooks/experiments/tahoe_unseen_compounds_and_cell_lines.ipynb)
- **PRISM** · [Signaling experiment](experiments/prism_signaling.py) · [Residual experiment](experiments/prism_residual.py) · [Refit guide](docs/prism_signaling.md#reproduce-the-core-comparison)
- **K562** · [Experiment](experiments/genetic_perturbation.py) · [Retrieval notebook](notebooks/experiments/k562_norman_unseen_gene_transfer.ipynb)
- **Simulations** · [Experiment](experiments/synthetic_graphs.py) · [Simulation notebook](notebooks/experiments/synthetic_graph_structure_and_response_laws.ipynb)

**PRISM data availability.** The [PRISM refit guide](docs/prism_signaling.md#reproduce-the-core-comparison)
links to the original prepared archive and explains how to verify the bundle,
score predictions, and rerun the locked comparisons.

## Repository guide

- [`src/graphperturb/`](src/graphperturb/) holds models, graph and feature code, and training and evaluation workflows.
- [`experiments/`](experiments/) and [`config/`](config/) hold entry points and experiment settings.
- [`scripts/`](scripts/) and [`data/`](data/) hold preparation utilities, source metadata, and frozen split references.
- [`notebooks/`](notebooks/) contains two walkthroughs, one data analysis, and six experiment reports; see the table below.
- [`results/published/`](results/published/) contains committed numerical evidence and its [source manifest](results/published/manifest.json). New experiment outputs go to ignored `results/runs/`.
- [`docs/`](docs/) holds methods, reproduction instructions, and the [refactor specification](docs/refactor_plan.md).
- [`src/graphperturb/plot_style.py`](src/graphperturb/plot_style.py) is the shared plotting style. Plot helpers return figures for inline display; notebooks do not save figures.
- [`tests/`](tests/) covers data alignment, graph operations, and model behavior.

## Notebooks

Install the repository and analysis extra with `uv sync --locked --extra analysis`.
Select that environment's Python kernel in your notebook editor. The experiment
notebooks read committed summaries; full data and fitted checkpoints are only
needed for the separate reproduction workflows. Run the walkthroughs to explore
small synthetic examples. Repository-relative resources require an editable checkout.

| Folder | Notebook | Question |
| --- | --- | --- |
| Walkthroughs | [Synthetic holdouts and baselines](notebooks/walkthroughs/synthetic_perturbation_holdouts_and_baselines.ipynb) | What information does each holdout permit a predictor to use? |
| Walkthroughs | [PRISM relational message passing](notebooks/walkthroughs/prism_relational_message_passing.ipynb) | How do typed messages, expression gates, and target pooling work? |
| Data analysis | [Tahoe cohort and response similarity](notebooks/data_analysis/tahoe_cohort_and_response_similarity.ipynb) | What was measured, and how similar are drug responses? |
| Experiments | [Tahoe unseen compounds and cell lines](notebooks/experiments/tahoe_unseen_compounds_and_cell_lines.ipynb) | Do graph models improve on eligible references across repeated holdouts? |
| Experiments | [Tahoe scaffold transfer and training coverage](notebooks/experiments/tahoe_scaffold_transfer_and_training_coverage.ipynb) | How do annotations, connectivity, and fitting coverage affect transfer? |
| Experiments | [Tahoe control references and plate transfer](notebooks/experiments/tahoe_control_references_and_plate_transfer.ipynb) | How do shared controls and plate changes affect comparisons? |
| Experiments | [K562 and Norman unseen-gene transfer](notebooks/experiments/k562_norman_unseen_gene_transfer.ipynb) | When does training-neighbour coverage support genetic response transfer? |
| Experiments | [Synthetic graph structure and response laws](notebooks/experiments/synthetic_graph_structure_and_response_laws.ipynb) | When does the known generating mechanism reward correct edges? |
| Experiments | [PRISM unseen-cell-line prediction](notebooks/experiments/prism_unseen_cell_line_prediction.ipynb) | What do graph computation, shrinkage, and residual corrections add? |

## Citation and license

See [CITATION.cff](CITATION.cff) for citation details. The code is released
under the [MIT license](LICENSE). Source data and graph annotations retain
their upstream terms. [Data source registry](data/source_registry.json)
