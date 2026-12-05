# Supplementary methods and results

This supplement accompanies *When Do Biological Graphs Help Predict How Cells
Respond?* It gives the evaluation details and supporting results for Tahoe
mean-expression prediction, PRISM drug sensitivity, K562 gene perturbation
and simulated response mechanisms.

[**Tahoe**](#tahoe-mean-expression-response) ·
[**PRISM**](#prism-drug-sensitivity) ·
[**K562**](#k562-unseen-gene-perturbations) ·
[**Simulations**](#simulated-response-mechanisms)

## Tahoe mean-expression response

### Prediction target and grouped holdouts

Each model predicts the difference between the mean treated profile and the
matched untreated mean in log-normalized expression units. Adding the predicted
change to the untreated mean recovers the predicted treated profile. We group
chemical forms by parent compound and group cell lines from the same individual
or parent–child lineage using Cellosaurus. An entire held-out group stays outside
fitting and model selection. The 22 development lines belong to 22 distinct
cell-line groups. [Tahoe-100M][tahoe] · [Cellosaurus][cellosaurus]

| Design element | Study details |
| --- | --- |
| Cohort | 22 previously inspected development lines, 24 compounds, two plates; 5 µM and 24 hours; 1,056 treated populations containing 535,058 cells |
| Grouped holdouts | Ten randomized repetitions; 15 / 4 / 5 fitting / validation / outer parent-compound groups or 14 / 4 / 4 cell-line groups; each task is prepared and selected independently |
| Physical sampling | 48 treated physical wells and four control wells shared across lines; 528 matched across-plate condition pairs and no within-plate treatment repeats |
| Query controls | The same 256 query cells per line and plate, exactly 128 from each of two control wells; 11,264 cells in total; equal control-well weighting |
| Inputs | Matched control mean and spread and 1,024-bit radius-2 Morgan fingerprints; augmented and graph models also use public target annotations |
| Preparation | Full-library normalisation to 10,000 followed by log1p; 2,000 output genes and continuous-input transformations fitted anew within each repetition's fitting groups |
| Graph | Public-source OmniPath construction, a 2,500-node budget and typed inverse message routes; the same degree-preserving rewiring rule and seed in every repetition |
| Fitting and selection | One independently drawn optimization seed per repetition, shared across its neural arms and tasks; fixed architecture and fitting recipe; validation selects checkpoints, ridge penalties and the eligible simple reference |
| Scoring | Change RMSE, across-gene Pearson correlation and signed-L1 discrimination; equal wells within line–compound, equal compounds within line, then equal lines; each of the ten repetition scores receives equal weight |
| Intervals | Approximate pointwise 95% Monte Carlo intervals for mean performance conditional on this cohort, over grouped partitions and optimization seeds; specificity also includes finite-shuffle randomness |

The 10 repetitions permute compound and cell-line groups independently and
keep both plates together within a group. The outer sets cover 23 of 24 parents
and 19 of 22 lines at least once. All fits and validation choices were frozen
before the outer scores for the repetitions were released. The development
cohort had already been inspected, so the repeated results remain exploratory.
Validation selected the same-line, same-plate training-drug average in all ten
compound holdouts and known-drug transfer in all ten cell-line holdouts.
Known-drug transfer uses that compound's training-line responses and is
eligible only when the compound occurs in fitting data.

Fitting-domain transformations and output-gene selection are refit for each
task and repetition. The neural models use AdamW and select checkpoints by
validation RMSE, with checks every 100 updates and a maximum of 10,000
updates. The two-layer graph encoder uses width 32 and a 32-dimensional
context with a 512-unit response head. The matched nodewise model retains
gene identities, target annotations, relation-degree presence and readout
capacity while removing communication between genes. The rewired model
preserves directed degree by relation and rebuilds inverse routes. The
repeated benchmark uses one fixed rewiring. Sixteen of the 24 compounds have
annotated targets, with 33 drug–target assignments to 29 genes. The fitted
references use the same task-specific input genes, including graph-selected
connector genes. [Tahoe experiment notebook](../notebooks/experiments/tahoe_unseen_compounds_and_cell_lines.ipynb)

### Repeated holdout scores

Each entry gives root mean square error (RMSE) and its 95% interval.

| Method | Unseen compounds | Unseen cell lines |
| --- | ---: | ---: |
| No change | 0.1343 [0.1225, 0.1461] | 0.1285 [0.1253, 0.1316] |
| Shared shift | 0.1070 [0.09493, 0.1190] | 0.1219 [0.1196, 0.1242] |
| Known-drug transfer | Ineligible | 0.1008 [0.09938, 0.1022] |
| Ridge | 0.1101 [0.09902, 0.1211] | 0.1106 [0.1077, 0.1135] |
| Ridge + annotations | 0.1099 [0.09883, 0.1209] | 0.1104 [0.1076, 0.1133] |
| MLP | 0.1362 [0.1280, 0.1445] | 0.1452 [0.1038, 0.1867] |
| MLP + annotations | 0.1365 [0.1283, 0.1448] | 0.1520 [0.1092, 0.1948] |
| Biological graph | 0.1177 [0.1076, 0.1279] | 0.1290 [0.1163, 0.1416] |
| Nodewise | 0.1180 [0.1078, 0.1282] | 0.1288 [0.1162, 0.1415] |
| Rewired | 0.1180 [0.1080, 0.1281] | 0.1289 [0.1163, 0.1415] |

RMSE averages population errors over wells within each compound–line condition,
then over compounds within each line, then over lines. Compound-task and
cell-line-task repetitions score 220 and 192 populations, respectively. The
intervals are pointwise 95% Student t intervals on ten repetition scores.
They describe Monte Carlo uncertainty over partitions and seeds within this
cohort. For paired contrasts we apply the interval to within-repetition
differences. The [discrimination results](../results/published/tahoe/tahoe_discrimination_results.json)
give absolute and paired signed-L1 scores. The [original benchmark CSV](../results/published/tahoe/tahoe_repeated_results.csv)
retains all ten repetition values for RMSE, Pearson and the secondary MRR analysis.
The held-line MLP scores are skewed, ranging from 0.1064 to 0.2962 with a median
of 0.1175. The corresponding t interval warrants caution.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/supplement/tahoe_response_results_dark.png">
  <img src="assets/supplement/tahoe_response_results.png" width="640" alt="Across ten grouped holdouts, the tested graph trails the selected simple predictors. The upper row shows paired RMSE gains and the lower row shows signed-L1 discrimination.">
</picture>

*Repeated Tahoe holdouts. The upper panels report improvement in RMSE over the
validation-selected reference. The lower panels show signed-L1 discrimination
with chance at 0.5. Bars are pointwise 95% intervals over the ten repetitions.*

### Additional scaffold-separated compounds

The additional comparison uses 85 parent compounds on plate 3 across the same
22 lines, with 51 fitting, 17 validation and 17 evaluation parents. The dose
and exposure remain 5 µM and 24 hours. Parents and nonempty Bemis–Murcko
scaffolds stay within a single partition, with the earlier cohort's parents and
nonempty scaffolds excluded. Model choices were fixed before the held-out RNA
responses were released. The cell lines and some count and proxy metadata had
been examined previously.

For each control assignment, one well contributes 128 cells to predictor state
and the other contributes 128 cells to the reference mean used to calculate
observed change. We reverse the roles for a second assignment. The primary
comparison uses 128 treated cells per population. Scores weight the 17
evaluation parents equally after averaging wells and lines. Neural scores
average the three separately evaluated seeds and both control assignments.
The pointwise paired 95% percentile intervals resample whole parents with
replacement for 10,000 draws, carrying all shared comparisons together.
The MLP target-assignment contrast in RMSE was primary. This design changes
the compounds, gene panel, control reference and averaging relative to the
repeated benchmark.

| Method | RMSE ↓ | Pearson ↑ | Signed-L1 discrimination ↑ |
| --- | ---: | ---: | ---: |
| No change | 0.2069 | Undefined | 0.5000 |
| Pooled training mean | 0.1882 | 0.4030 | 0.5000 |
| Annotated ridge | 0.1624 | 0.6185 | 0.4978 |
| Annotated MLP | 0.1677 | 0.5821 | 0.4948 |
| Biological graph | 0.1687 | 0.5752 | 0.4994 |

RMSE and Pearson use eligible populations across all 22 lines. Discrimination uses
the 20 lines with all 17 candidates. Validation selected annotated ridge for both
control assignments. Signed-L1 scores were recomputed from saved predictions.
[All signed-L1 results](../results/published/tahoe/tahoe_discrimination_results.json) ·
[Original paired comparisons](../results/published/tahoe/tahoe_additional_contrasts.csv)

### Target annotations and input controls

A shared annotation can hide differences in response. The example below holds
the cell line, dose and plate fixed. The line and plate were selected by
identifier order and two compounds were selected alphabetically from each
mechanism group.

![Cosine similarity of expression changes for ten compounds in AN3 CA cells.](assets/supplement/tahoe_response_similarity.png)

*Response similarity in AN3 CA cells at 5 µM on plate 6. The strip marks annotated
mechanisms. Rapamycin and temsirolimus give a cosine similarity of 0.71.
Clonidine and vilanterol give −0.22.*

On the additional compounds, supplying control state lowers RMSE by 0.02349
[0.02202, 0.02487] for the MLP and by 0.02662 [0.02521, 0.02807] for ridge
when targets are supplied. Removing features can change model width, so
assignment controls refit equal-width models. The MLP's improvement for correct
versus shuffled state is 0.000052 [−0.000243, 0.000335]. Correct versus shuffled
drug-target assignments gives −0.000852 [−0.002267, +0.000247]. Shuffling
preserves targets per drug, drugs per target and missing annotations. The
primary contrast favors shuffled annotations in all three seeds, with the
paired interval including zero.

### Graph connectivity controls

On the additional compounds, the biological graph's RMSE improvement over
validation-selected annotated ridge is −0.006288 [−0.008633, −0.004486].
Its differences from the nodewise model and the score mean of three fixed
rewires are smaller, with intervals spanning zero. Relative to a graph trained
with shuffled targets, the biological graph's improvement is −0.000582
[−0.001081, −0.000102]. These are exploratory paired intervals.

![The biological graph compared with annotated ridge and matched graph controls on additional compounds.](assets/supplement/tahoe_graph_controls.png)

*Positive improvements favor the biological graph. The two panels use different
scales. Intervals resample the 17 parent compounds.*

In the repeated benchmark, graph-versus-nodewise RMSE improvement is +0.000249
[−0.000481, +0.000979] for unseen compounds and −0.000158
[−0.000372, +0.000056] for unseen lines. Graph-versus-rewired intervals also
include zero. On the earlier inspected partition, the biological graph slightly
improved on the nodewise control for both tasks. For held-out compounds, the
rewired graph had lower error than the biological graph.

### Drug retrieval and permutation

Within each line and plate, we rank measured responses by L1 distance from a
prediction. The vectors contain signed expression changes relative to matched
controls. With <var>N</var> candidates and correct-response rank <var>r</var>,
discrimination is (<var>N</var> − <var>r</var>)/(<var>N</var> − 1), with average
ranks for ties. A common prediction averages 0.5 on a complete, equally weighted
panel. The repeated unseen-compound and unseen-line tasks use five and 24
candidates, respectively. The additional-compound task uses 17.

Specificity is the intact discrimination score minus the mean after 1,000
permutations of predictions among compound identities within each line–plate
group. Models share the same permutations, synchronized across lines that share
wells. The across-plate comparison ranks observed responses from one plate
against those on the other, using matched controls and the same training-selected
genes. It averages both directions.

| Task and method | Intact minus shuffled discrimination | Conditional pointwise 95% interval |
| --- | ---: | ---: |
| Unseen compounds: graph | −0.0218 | [−0.0422, −0.0014] |
| Unseen compounds: observed across plates | +0.3651 | [0.3210, 0.4092] |
| Unseen lines: graph | +0.3693 | [0.3309, 0.4077] |
| Unseen lines: known-drug transfer | +0.4642 | [0.4576, 0.4709] |
| Unseen lines: observed across plates | +0.3655 | [0.3576, 0.3733] |

All seven fitted predictors had negative mean specificity on unseen compounds,
with pointwise intervals below zero. Observed responses achieved intact
discrimination of 0.865 for unseen compounds and 0.866 for unseen lines.
Known-drug transfer reached 0.965 on unseen lines. The observed comparison
uses treated responses to measure across-plate reproducibility.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/supplement/tahoe_drug_specificity_dark.png">
  <img src="assets/supplement/tahoe_drug_specificity.png" width="640" alt="Intact minus shuffled signed-L1 discrimination in the unseen-compound and unseen-line tasks, comparing graph predictions, the selected reference and observed cross-plate responses.">
</picture>

*Tahoe drug specificity. Positive values favour intact assignments. Bars show
conditional pointwise 95% intervals across the ten repeated holdouts.*

### Secondary analysis with Euclidean MRR

The [public Tahoe scorer](../src/graphperturb/metrics/drug_response.py) reports
Euclidean mean reciprocal rank (MRR), retained as a secondary metric in the
[repeated results CSV](../results/published/tahoe/tahoe_repeated_results.csv) and
[additional-compound contrast CSV](../results/published/tahoe/tahoe_additional_contrasts.csv).

### Fitting and measurement sensitivity

On the inspected compound partition, a lower validation-selected MLP learning
rate reduced RMSE by about 0.027 across three seeds. It gave no consistent benefit
on unseen lines. In the repeated compound holdouts, six of ten fits in each MLP
variant selected the first checkpoint, suggesting that the fitting recipe mattered.

Training on 22 instead of six lines lowered annotated-MLP RMSE from 0.2821 to
0.1677. Most gains occurred on the newly represented lines. The comparison
adds both observations and cellular contexts. The fitting-size and depth
curves use a gene panel selected from the smallest fitting subset, with eight
compounds, six lines and 64 treated cells per population. Increasing treated
cell depth to 512 cells on a fixed population set gave modest neural gains.
Plate transfer was directional. For the graph on the compound task, RMSE
changed from 0.1173 to 0.1740 from plate 14 to 6 and from 0.1533 to 0.1413
in the reverse direction. Two plates give a limited view of assay variability.
[Coverage notebook](../notebooks/experiments/tahoe_scaffold_transfer_and_training_coverage.ipynb) ·
[Plate transfer notebook](../notebooks/experiments/tahoe_control_references_and_plate_transfer.ipynb)

![Sensitivity to training compound count, cell-line count, treated-cell depth and plate direction.](assets/supplement/tahoe_coverage_and_plate_transfer.png)

*The coverage panels use fixed recipes and different vertical scales. The
transfer panel shows source minus target RMSE for the same checkpoint.
Each point corresponds to an optimization seed.*

## PRISM drug sensitivity

The frozen PRISM/DepMap 20Q2 cohort contains 1,000 treatment entries and 563
cell lines. The core comparison uses a common observation mask for 855
treatment entries, with 418 fitting and 106 development-validation lines.
The 39 reserved glioma lines were unscored in these experiments. The panel
was designed after inspecting glioma reproducibility and used all 524
development lines during ranking. The 106 development-validation lines
include 101 lung and five soft-tissue lines, which limits generalization
claims about the comparison. [Frozen cohort and graph provenance](prism_signaling.md#frozen-cohort-and-graph)

The PRISM supplement documents the OmniPath graph and model controls, the
matched static/local/local+global R-GCN comparison and the fitting-domain
shrinkage analysis. It provides saved scores and reproduction instructions.
[Model and controls](prism_signaling.md#model-and-controls) ·
[Saved results](prism_signaling.md#saved-results) ·
[Reproduce the comparison](prism_signaling.md#reproduce-the-core-comparison)

### PRISM saved-prediction analysis

We recomputed paired squared-error differences from saved predictions on
the same 88,659 observed validation pairs. The reference is the fitting-line
compound mean. For neural methods, we average errors across three separately
fitted seeds. Taking the mean within each treatment entry before averaging
across entries gives equal-drug MSE. Per-line summaries use each line's
observed pairs.

The 2,000-gene elastic net reduces equal-drug MSE from 0.679453 to 0.661943.
It improves 78 of 106 lines and 397 of 855 treatment entries. Another 329
entries are tied and 129 worsen. The 86 largest improvements account for
73.7% of the summed positive entry-level gains. Removing those entries
descriptively leaves an average gain of 0.0036 MSE over the remaining entries.
This calculation uses the observed gains to identify entries after scoring.

Within-drug concordance orders lines for the same drug, dropping observed
response ties and giving predicted ties half credit. Precision@20 ranks
drugs within each line and measures overlap with the 20 lowest observed
responses, using Broad IDs to resolve ties. Elastic net raises concordance
from 50.00% to 52.76% while precision@20 changes from 47.88% to 47.59%.
[Saved-prediction summaries for all arms](../results/published/prism/prism_saved_prediction_summary.json) ·
[Exact contrasts for the PRISM results figure](../results/published/prism/figure_contrasts.csv)

### PRISM elastic-net residual pilot

On development validation, the static R-GCN residual correction slightly
lowered equal-drug MSE relative to elastic net. Paired intervals spanned zero
for comparisons with both the elastic-net anchor and the receiver-only control.
[Full residual methods and scores](prism_signaling.md#residual-corrections-on-the-elastic-net-reference) ·
[All paired intervals](../results/published/prism/elastic_net_residual_results.json)

## K562 unseen gene perturbations

The Replogle K562 CRISPR-interference dataset uses the released TxPert/AdaPert
split: 733 training, 82 validation and 272 test perturbations, with 101,079,
10,918 and 38,475 treated cells, respectively. There are 10,691 non-targeting
control cells across 48 batches. The 5,000-gene panel and differential-expression
tables were prepared upstream using the whole dataset and are retained unchanged.
Predicted and observed responses are averaged within perturbation–batch groups
relative to batch-matched controls, then combined with observed cell-count weights.
Test perturbations receive equal weight in the reported scores.
[Replogle et al., 2022](https://doi.org/10.1016/j.cell.2022.05.013) ·
[Piao et al., 2026](https://proceedings.mlr.press/v306/piao26a.html)

GenePT embeddings encode gene descriptions. The fitted ridge and MLP references
receive these embeddings, a missingness indicator and the batch-control mean.
Validation selects ridge penalty 10 and MLP width 128 with learning rate 0.0003;
the MLP uses three seeds. GenePT retrieval selects 20 neighbours with no shrinkage.
Biological retrieval selects one-hop STRING neighbours and weight 0.75 on their
mean training response, with the remaining weight on the training mean. Each of
five degree-preserving rewired graphs independently selects zero neighbour weight.
Model and retrieval selections were frozen before test scoring. The fitted
references and retrieval tables use training responses.
[Chen and Zou, 2024](https://doi.org/10.1038/s41551-024-01284-6)

The biological graph covers 242 of the 272 test targets with a training neighbour.
The rewired graphs cover 66–75%. Median one-hop training-neighbour counts are four
and one, respectively. Rewiring changes both coverage and neighbour identity.
Biological retrieval also outperforms all five rewires in the validation
comparison at two hops, where neighbour counts are similar. That comparison
uses the same validation perturbations as model selection.

*Held-out error and discrimination for all tested predictors.*

| Predictor | RMSE [95% interval] | Discrimination [95% interval] |
| --- | ---: | ---: |
| Training mean | 0.0444 [0.0426, 0.0463] | 0.500 [0.466, 0.534] |
| Ridge | 0.0394 [0.0380, 0.0410] | 0.680 [0.646, 0.713] |
| MLP, three seeds | 0.0399 [0.0384, 0.0415] | 0.716 [0.683, 0.748] |
| GenePT retrieval | 0.0394 [0.0380, 0.0410] | 0.684 [0.650, 0.717] |
| Biological graph retrieval | 0.0388 [0.0372, 0.0405] | 0.746 [0.712, 0.778] |
| Rewired retrieval, five graphs | 0.0444 [0.0426, 0.0463] | 0.500 [0.466, 0.534] |
| AdaPert, three checkpoints | 0.0360 [0.0345, 0.0376] | 0.801 [0.773, 0.828] |

RMSE is calculated across 5,000 genes for each perturbation, then averaged over
perturbations. Discrimination ranks the predicted change against all 272 observed
changes using mean absolute distance and average ranks for ties. A rank <var>r</var> becomes
(272 − <var>r</var>)/271. Tahoe uses the same signed-L1 definition, with
smaller candidate panels and a different weighting hierarchy.
Scores are averaged across optimisation seeds, rewires or checkpoints, without
ensembling predictions.

![K562 error and discrimination intervals for each predictor.](assets/supplement/k562_error_discrimination.png)

*Error and discrimination across K562 predictors.*
Panel A shows RMSE and panel B shows discrimination. Bars give 95% bootstrap
intervals over test perturbations. Small points show seeds, rewires or
checkpoints. The diamond marks the validation-selected nongraph reference.

Uncertainty uses 10,000 paired bootstrap draws of entire test perturbations.
The three primary RMSE comparisons also have 98⅓% Bonferroni intervals, giving a
nominal 95% familywise level. Positive gains favour the first method.

| RMSE contrast | Reduction | Adjusted interval |
| --- | ---: | ---: |
| AdaPert versus GenePT retrieval | 0.0034 | [0.0021, 0.0048] |
| Biological versus rewired retrieval | 0.0056 | [0.0037, 0.0075] |
| Biological versus GenePT retrieval | 0.0006 | [−0.0009, 0.0021] |

Discrimination and correlation contrasts are supporting
outcomes with unadjusted 95% intervals. Biological retrieval improves on GenePT
retrieval by 0.061 [0.039, 0.085] in discrimination and by 0.059 [0.038, 0.080]
in response-change correlation.

The released AdaPert checkpoints give consistent predictions through the authors'
inference code. Exact reproduction of the published scores remains unresolved
across the evaluator versions tested. Upstream training code logs test metrics
during validation, and the configuration-selection history is undocumented.
The table reports the released checkpoints under this supplement's scoring rules.
[Unseen gene perturbation notebook](../notebooks/experiments/k562_norman_unseen_gene_transfer.ipynb)

### K562 neighbour coverage

We grouped the 272 test knockdowns by how many one-hop STRING neighbours
had a measured response and a GenePT embedding in the 728-perturbation training
pool. The bins were fixed before calculating this diagnostic. Gain is the GenePT
retrieval RMSE minus the biological retrieval RMSE for each knockdown.
Positive values favour biological retrieval. Intervals use 5,000 paired
bootstrap draws of test perturbations within each bin.

| One-hop training neighbours | Test perturbations | RMSE gain over GenePT | Pointwise 95% interval |
| --- | ---: | ---: | ---: |
| 0 | 30 | −0.003496 | [−0.007340, −0.000209] |
| 1 | 28 | −0.008097 | [−0.014578, −0.002626] |
| 2–4 | 83 | 0.001011 | [−0.000977, 0.003029] |
| 5 or more | 131 | 0.003195 | [0.001873, 0.004542] |

Among the 214 queries with at least two neighbours, training-neighbour
response dispersion correlated with biological retrieval RMSE (Spearman
ρ = 0.462). Dispersion is the square root of the mean across genes of the sample
variance of the neighbours' responses. This exploratory analysis uses the
previously inspected K562 test panel.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/supplement/k562_neighbors_dark.png">
  <img src="assets/supplement/k562_neighbors.png" width="640" alt="The graph improves over GenePT with five or more measured neighbours. Neighbour response dispersion tracks biological retrieval error.">
</picture>

*K562 neighbour coverage. Panel A compares paired RMSE gains by neighbour
count. Panel B shows dispersion and graph RMSE for the 214 eligible queries.*

[Bin summaries and per-perturbation figure data](../results/published/k562/k562_neighbour_coverage.json)

## Simulated response mechanisms

### Original fixed-network comparison

On one fixed 16-node network, the models predict noiseless responses for new
combinations of state, target and amplitude. All 16 targets appear in training.
The graph, nodewise and rewired models have equal parameter counts. We selected
learning rates and checkpoints on validation data.

For the neighbour-dependent response, the correct graph reached a held-input
RMSE of 0.1129, versus 0.3166 for the nodewise model. For the local response,
all neural models missed the 0.0514 RMSE target even after 6,000 updates.

![Original synthetic RMSE comparison for neighbor-dependent and local-response mechanisms.](assets/supplement/synthetic_fixed_network.png)

*Original synthetic comparison. Panel A shows neighbour-dependent responses.
Panel B shows local responses and the required accuracy. Points show optimisation
seeds on one fixed system after 1,500 updates.*

### Comparison across eight additional systems

Each additional system has a directed 16-node graph with three incoming and
three outgoing neighbours per node and a six-dimensional noiseless response.
For state <var>x</var>, target <var>t</var>, target state <var>s</var> = <var>x</var><sub>t</sub>,
incoming-neighbour mean <var>n</var> and amplitude <var>a</var>, the response is
<var>y</var> = 0.8<var>a</var> tanh(<var>z</var>)<var>ℓ</var> + 0.2<var>xB</var>.
The neighbour, interaction and local mechanisms set <var>z</var> to
<var>n</var> + 0.25<var>s</var>, <var>sn</var> and <var>s</var>, respectively.
The vector <var>ℓ</var> and matrix <var>B</var> are generated separately for each system.

The correct, nodewise and rewired graph models each have 6,449 parameters.
Each revised dense model adds a learned linear function of the full state to a
two-layer, width-32 SiLU network. The target-local network receives <var>s</var> and <var>a</var>;
the graph-summary network also receives <var>n</var>. The flexible target-conditioned
network receives the full state, target identity, <var>a</var> and <var>s</var>. They have 1,446,
1,478 and 2,470 parameters, respectively. These are different prediction recipes,
not parameter-matched architectures. The exact neighbour summary is available
without using response labels.

On two development systems, all six revised models met the local-response
criterion at 512 and 2,048 training examples. Their validation RMSE was at most
10% of the training-mean predictor's error. Validation selected the learning
rate and checkpoints. [Simulation settings](../config/synthetic_graphs.yaml)

Settings were frozen before generating the eight evaluation systems. Each model
was fitted separately for each system and mechanism on 512 training examples
with two optimisation seeds. Evaluation used 2,048 new inputs for targets seen
during fitting.

*Held-input error as a percentage of training-mean error.*

| Predictor | Neighbour response | Interaction response | Local response |
| --- | ---: | ---: | ---: |
| Correct graph | 3.61 [3.25, 3.96] | 9.37 [8.03, 10.71] | 2.53 [2.23, 2.82] |
| Rewired graph | 71.55 [68.89, 74.21] | 80.64 [78.44, 82.83] | 2.56 [2.23, 2.89] |
| Nodewise graph | 69.26 [66.29, 72.24] | 80.81 [78.75, 82.88] | 2.35 [2.12, 2.57] |
| Target-local MLP | 70.32 [68.08, 72.57] | 74.97 [73.30, 76.65] | 0.36 [0.34, 0.39] |
| Graph-summary MLP | 0.59 [0.53, 0.64] | 6.39 [5.76, 7.01] | 0.50 [0.45, 0.54] |
| Flexible target-conditioned MLP | 56.68 [53.26, 60.09] | 79.07 [77.18, 80.96] | 6.45 [5.81, 7.09] |

Each fit's held-input RMSE is the mean of per-input RMSEs across six outputs.
Ratios to the corresponding training-mean error are averaged over the two seeds
within a system. Entries show means and descriptive 95% t intervals across eight
independent systems, with seven degrees of freedom and no multiplicity adjustment.
The intervals describe this constructed family, not biological replication.

For the neighbour mechanism, paired absolute RMSE reductions favour the correct
graph over nodewise by 0.2588 [0.2505, 0.2671], rewired by 0.2679 [0.2608, 0.2749]
and the flexible MLP by 0.2091 [0.1985, 0.2198]. The graph-summary MLP instead
outperforms it by 0.0119 [0.0105, 0.0134]. Several graph fits reached the update
cap on the neighbour and interaction mechanisms, leaving convergence uncertain.
The dense models changed both the output path and the inputs, so the effects of
those changes remain unresolved.

[Simulation notebook](../notebooks/experiments/synthetic_graph_structure_and_response_laws.ipynb)

## References

- Bairoch, A. (2018). *The Cellosaurus, a Cell-Line Knowledge Resource.* Journal
  of Biomolecular Techniques 29, 25–38. [Article][cellosaurus]
- Chen, Y. and Zou, J. (2024). *Simple and effective embedding model for
  single-cell biology built from ChatGPT.* Nature Biomedical Engineering.
  [Article](https://doi.org/10.1038/s41551-024-01284-6)
- Piao, Y. et al. (2026). *Learning Adaptive Perturbation-Conditioned Contexts
  for Robust Transcriptional Response Prediction.* ICML, PMLR 306.
  [Paper](https://proceedings.mlr.press/v306/piao26a.html)
- Replogle, J. M. et al. (2022). *Mapping information-rich genotype–phenotype
  landscapes with genome-scale Perturb-seq.* Cell 185, 2559–2575.e28.
  [Article](https://doi.org/10.1016/j.cell.2022.05.013)
- Zhang, J. et al. (2026). *Tahoe-100M: Mapping drug-induced molecular phenotypes
  at single-cell resolution.* Cell 189, 5945–5961.e8. [Article][tahoe]

[cellosaurus]: https://doi.org/10.7171/jbt.18-2902-002
[tahoe]: https://doi.org/10.1016/j.cell.2026.08.035
