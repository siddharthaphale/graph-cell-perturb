# Blog-to-code coverage

The main article and supporting-results page cover several distinct evaluation
protocols. This map records their public implementations and existing evidence;
it does not imply that every raw input, prediction or checkpoint is distributed
with this repository. All paths below are relative to the repository root.
Notebook filenames and reading order are in the [README](../README.md#notebooks).

| Blog analysis | Public implementation and configuration | Retained evidence under `results/published/` | Notebook |
| --- | --- | --- | --- |
| Tahoe cohort, controls and response similarity | `scripts/prepare_drug_response.py`; `analysis/tahoe_cohort_and_response_similarity.py` | `tahoe/data_figures_summary.json`, `tahoe/tahoe_response_figure_data.json` | Tahoe data analysis |
| Tahoe repeated compound and cell-line holdouts | `experiments/drug_generalisation.py`; `config/generalisation_benchmark.yaml` | `tahoe/mean_response_numerical_results.json`, `tahoe/tahoe_repeated_results.csv` | Tahoe unseen compounds and cell lines |
| Tahoe optimization and information ablations | Same entry point; `config/optimisation.yaml`, `config/information_ablation.yaml` | `tahoe/mean_response_extension_numerical_results.json` (`primary` branch) | Tahoe unseen compounds and cell lines |
| Tahoe signed-L1, permutation, response-gene recovery, target distance, observed across-plate identity | `experiments/tahoe_response_diagnostics.py`; `metrics/tahoe_response_diagnostics.py`; matching config | `tahoe/mean_response_harmonized_metrics.json`, `tahoe/tahoe_discrimination_results.json` and repeated companion | Tahoe unseen compounds and cell lines; scaffold transfer |
| Additional scaffold-separated compounds and annotation/connectivity controls | `experiments/compound_transfer.py`; `config/compound_generalisation.yaml` | Extension companions (`fresh` branch), `tahoe/tahoe_additional_contrasts.csv` | Tahoe scaffold transfer and training coverage |
| Depth, compound and cell-line coverage curves | Same entry point; `config/training_coverage.yaml` | Extension companions (`fresh` branch) | Tahoe scaffold transfer and training coverage |
| Coupled/independent control references and orientation sensitivity | `experiments/control_and_plate_transfer.py`; `config/control_reference.yaml` | Extension numerical companion (`plate` branch, including both control orientations) | Tahoe control references and plate transfer |
| Plate transfer | Same entry point; `config/plate_transfer.yaml` | Extension companions (`plate` branch) | Tahoe control references and plate transfer |
| K562 unseen CRISPRi response and AdaPert checkpoint mean-response replay | `experiments/genetic_perturbation.py`; `config/genetic_perturbation.yaml` | `k562/graph_evidence_results.json`, `k562/response_transfer_figure_data.json` | K562 and Norman unseen-gene transfer |
| K562 neighbour coverage, dispersion and target exclusions | `experiments/genetic_perturbation.py diagnose-neighbours`; `metrics/k562_neighbour_diagnostics.py`; matching config | `k562/k562_neighbour_coverage.json` | K562 and Norman unseen-gene transfer |
| AdaPert publication-convention and evaluator-version audit | `scripts/adapert_evaluation_audit.py`; matching config; pinned upstream interpreter | `k562/adapert_evaluation_audit/` | K562 and Norman unseen-gene transfer |
| Norman single-gene development transfer | `experiments/norman_response.py`; preparation and fit configs | `norman/norman_response_results.json` | K562 and Norman unseen-gene transfer |
| PRISM gated graphs, matched controls and elastic net | `experiments/prism_signaling.py`; `config/prism_signaling.yaml` | `prism/summary.json`, `prism/validation_metrics.csv`, `prism/figure_contrasts.csv` | PRISM unseen-cell-line prediction |
| PRISM shrinkage and paired intervals | Same entry point, `shrink` and `summarize`; `training/prism_residual_shrinkage.py`, `metrics/prism_paired_comparisons.py` | Same PRISM core summaries | PRISM unseen-cell-line prediction |
| PRISM elastic-net residual corrections | `experiments/prism_residual.py`; `config/prism_residual.yaml` | `prism/elastic_net_residual_results.json` | PRISM unseen-cell-line prediction |
| Original fixed-network positive/negative mechanisms and memorization | `experiments/synthetic_graphs.py --study fixed-network`; `config/synthetic_fixed_network.yaml` | `synthetic/synthetic_fixed_network_results.json`, `synthetic/fixed_network_contract.json` | Synthetic graph structure and response laws |
| Longer fitting diagnosis | Same selector, `extend-*` stages; `workflows/synthetic_fixed_network_extension.py` | Same fixed-network numerical snapshot | Synthetic graph structure and response laws |
| Amplitude and readout diagnostics | Archived evidence only: original producer code was not found in the source repository | Same fixed-network numerical snapshot, `diagnostics.amplitude` and `diagnostics.readout` | Synthetic graph structure and response laws |
| Eight independently generated systems and true-neighbour oracle | `experiments/synthetic_graphs.py` default study; `config/synthetic_graphs.yaml` | `synthetic/graph_evidence_results.json` | Synthetic graph structure and response laws |

Module paths beginning `analysis/`, `metrics/`, `training/`, or `workflows/` are
under `src/graphperturb/`. The [manifest](../results/published/manifest.json)
records the exact artifact origin and projections. Teaching walkthroughs are
illustrations, not evidence for empirical results.

## Interpretation retained from the source analyses

- Tahoe's repeated cohort was previously inspected. Its intervals describe
  partitions and seeds conditional on that cohort. The additional 17 test parents
  use a different scaffold and control protocol; they are not another repetition.
- K562 scores 272 held-out perturbations. Neighbour coverage changes under
  rewiring and must accompany graph comparisons. AdaPert's publication audit is
  distinct from the public mean-response task; the historical audit did not
  recover all published values. Later evaluator-version checks cover global
  metrics, not a new DE replication.
- Norman is a development check with 61 training and 20 validation perturbations
  on a fixed 512-gene panel. Its final test stays reserved. Only six validation
  targets have STRING training neighbours; training-only selection chose zero
  neighbour weight. It is not independent final-test confirmation.
- PRISM uses 418 fitting and 106 development-validation lines, a shared observation
  mask across 855 eligible drugs, and leaves 39 glioma holdout lines unscored. Do not describe
  its development results as an untouched final test.
- Fixed-network capability checks and the eight-system follow-up answer different
  questions. Neither establishes that biological edges improve real-cell transfer.

## Availability and validation limits

The public reports can read retained summaries. A fresh numerical reproduction
additionally requires verified upstream data, historical preparation snapshots,
and in some cases saved predictions and frozen selection records. The
[reproduction guide](reproduction.md) states these requirements; missing archives
must not be replaced with silently different inputs. The source ports and
notebook rewrites received static review only. No tests or research code were
executed during the refactor.
