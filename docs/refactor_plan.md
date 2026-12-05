# Public-repository refactor specification

This specification records the decisions for the public code accompanying
*When Do Biological Graphs Help Predict How Cells Respond?* The audit compares
the public repository with the source repository's built main article and
supporting-results article, their saved numerical companions, and the original
implementations. Scientific results are preserved; this refactor does not
produce new experimental evidence.

## Structure and naming decisions

Use nine notebooks: two walkthroughs, one data analysis, six experiment reports.
Separate them into `notebooks/walkthroughs/`, `notebooks/data_analysis/`, and
`notebooks/experiments/`. The last category is **experiments**, not results.
Every filename begins with its dataset or `synthetic`, followed by the specific
question or method. K562 and Norman share one report because they test the same
training-neighbour transfer question, with distinct data protocols. PRISM's
small message-passing tutorial and its empirical evaluation remain separate.

The [README notebook table](../README.md#notebooks) is the canonical inventory.
Do not split a report into one notebook per plot or seed. Do not combine the
Tahoe control-reference/plate protocol with its scaffold/coverage protocol.

This follows useful patterns in [GPyTorch's grouped examples](https://github.com/cornellius-gp/gpytorch/tree/main/examples)
(NeurIPS 2018) and [BLIP's separate demo and training/evaluation entry points](https://github.com/salesforce/BLIP)
(ICML 2022). These are concrete organization examples, not a conference-mandated
repository format or a claim that one naming convention is universal.

## Execution work

1. **Preserve and map the evidence.** Inventory both blog pages and numerical
   companions; map every experiment family to a public entry point, configuration,
   notebook and retained artifact. Copy existing evidence into
   `results/published/<dataset>/`; record source and destination hashes and exact
   projections. Keep existing static article images in `docs/assets/`.
2. **Separate reports from computation.** Rewrite the nine notebooks around a
   question, protocol, source, result, uncertainty and limitations. Empirical
   reports load published evidence; training, downloads, rescoring and preparation
   belong in explicit CLI workflows. Remove execution switches, duplicated setup,
   stale outputs and execution counts. Keep the small synthetic demonstrations
   in walkthroughs only.
3. **Consolidate plotting.** Use `graphperturb.plot_style` as the single style
   source. Keep reusable plotting and table construction in descriptive
   `analysis/` modules. Return Matplotlib figures for inline display. Remove
   figure-saving functions, export flags, output-directory creation for plots,
   animation export templates and notebook-local style definitions. Scientific
   arrays, scores and checkpoints still need their existing writers.
4. **Port missing Tahoe analyses.** Add signed-L1 discrimination, frozen-shuffle
   specificity, response-ranked gene recovery, target-distance stratification
   and observed across-plate comparisons. Separate numerical metrics from
   artifact loading and command dispatch. Keep historical Euclidean MRR distinct
   from signed-L1 discrimination; never relabel one as the other.
5. **Complete genetic-response coverage.** Add K562 training-neighbour coverage
   and response-dispersion diagnostics. Add Norman exact-source preparation,
   training-only gene selection and leave-one-training-target-out tuning, then
   development evaluation with the final test expression unopened. Port the
   historical AdaPert convention/version audit into an isolated upstream runner;
   keep it separate from the native mean-response benchmark.
6. **Complete PRISM coverage.** Port the original cross-fitted residual shrinkage
   recipe, independent study verifier, saved mean-reference producer and paired
   comparison summarizer. Keep the original archive digest,
   shared evaluation mask, seed pairing and fitting-only selection rules.
   Preserve the existing elastic-net residual workflow and add its report to
   the PRISM experiment notebook.
7. **Restore the original synthetic study.** Add the archived 16-node fixed-network
   generator, memorization check, 1,500-update comparison and 6,000-update fitting
   diagnosis. Expose it with `--study fixed-network`. Keep the independently
   generated eight-system follow-up under the existing default selector.
   Preserve amplitude/readout diagnostics as archived evidence: their original
   producer scripts were not found, so there is no claimed public rerun path.
8. **Make resources and provenance explicit.** Route generated outputs to ignored
   `results/runs/`; retain published evidence in version control. Require an
   editable checkout for repository resources. Correct stale registry loader
   names. Declare directly imported dependencies and update lock metadata without
   resolving a new environment. Document mutable upstream URLs and frozen build
   requirements instead of weakening checksum checks.
9. **Update navigation and contracts.** Replace the long hand-maintained README
   tree with a short directory guide and notebook table. Fix moved links and
   imports, add the blog coverage map and reproduction instructions, and update
   affected test sources without executing them.

## Boundaries and validation

The subsequent [configuration cleanup](configuration.md) replaces expanded
YAML job tables with small recipes (at most 20 lines), shared typed defaults
and generated plans. Runs use seed 42 and one repeat by default, with no
historical replay mode. Source identities remain in focused data
manifests. This changes the default compute budget; it does not change the
committed published results or claim that one repeat reproduces their intervals.

The source repository and built blog remain read-only. Existing protocol keys,
artifact schemas, split identities and experiment configuration names are kept
when they identify historical runs; public analysis module names are descriptive.
No new split, tuning decision, statistical claim or re-estimated interval is
introduced by reorganizing the code.

Only static review is authorized for this refactor: inspect source, diffs,
imports, links, notebook JSON, path references and artifact hashes. Do not run
tests, Python imports, notebooks, experiment commands, lint/format tools, builds,
installers, downloads, rescoring or figure generation. Updated test sources
remain available for a future separately authorized validation pass. Runtime
equivalence is not established by this refactor.
