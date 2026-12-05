# Compact experiment configuration

Every editable experiment YAML in `config/` has at most 20 physical lines.
Keep one readable setting per line. These files describe choices a reader might
change: model size, fitting budget, learning-rate grid, seed and repeat count.
They do not enumerate jobs, assign family IDs, duplicate model definitions, or
carry prose protocol rules.

The [domain resolvers](../src/graphperturb/configuration/) expand those choices
using shared typed defaults and small experiment generators. Unknown options
are rejected. Source revisions, hashes, cohort membership and licenses belong
in `data/` manifests. Scientific selection and release boundaries remain in
the workflows. Complete resolved settings and generated plans are written
with run artifacts; the short YAML is not the complete provenance record.

## Seeds and repeats

Ordinary stochastic runs use `seed: 42` and `repeats: 1`. Set `repeats: 2` for
two paired fitting repetitions. Seeds for independent operations are derived
deterministically; paired model arms share the appropriate streams. Do not add
manually enumerated seed lists to the YAML.

`repeats` counts stochastic fits, not scientific comparison arms. The three
released AdaPert checkpoints, fixed rewired graph controls, two control
orientations, and independently generated synthetic systems remain part of
their designs. Deterministic references are fitted once. Diagnostics that
resample observations expose a bootstrap budget rather than a fitting count.

For Tahoe repeated holdouts, `repeats` selects the first one or two committed
holdouts. Their partition streams stay fixed; the ordinary seed changes the
optimization stream. The eight-system synthetic study still evaluates eight
independent systems with one optimizer initialization per system by default.

One repeat supports a point estimate, not an across-repeat standard deviation
or confidence interval. Such fields remain null. Intervals based on resampled
compounds, targets or independently generated systems remain meaningful for
their stated units; their interpretation does not become seed uncertainty.
Published numerical snapshots remain in `results/published/`.
New runs use the seed and repeat count in their compact recipe. There is no
separate historical replay mode; new runs do not claim to recreate the archived
seed-specific scores. Frozen source identities and cohort memberships remain
checked independently of fitting randomness.

## Examples

These commands are instructions for future execution; they were not run during
the refactor.

```bash
# Ordinary Tahoe run with two paired repetitions.
uv run --locked python experiments/drug_generalisation.py generalisation_benchmark \
  --repeats 2 --output results/runs/tahoe-two-repeats

# Default single-repeat Tahoe run.
uv run --locked python experiments/drug_generalisation.py generalisation_benchmark \
  --output results/runs/tahoe-single-repeat
```

The shared experiment CLI supports `--config`, `--device`, `--output`,
`--repeats` and `--seed`. Its `--seed` option changes optimization
randomness only; changing the compact YAML seed controls the ordinary domain
randomness. Shared defaults write to `results/runs/<config-name>/configured/`,
with `seed<number>/` for an optimization override.
Specialized preparation and analysis commands retain
their explicit input/output arguments; see the [reproduction guide](reproduction.md).

PRISM uses one `prism_signaling.yaml` for neural selection, fitting and scoring,
one `prism_elastic_net.yaml` for its deterministic reference, and
`prism_residual.yaml` for corrections. Seed-specific `#preset` selectors have
been removed from the public recipes. Training repeats use the configured
seed and repeat count.

## Maintenance

Add a YAML field only when it is an intended experiment choice. Put a shared
implementation default in the existing typed settings class; generate a
factorial comparison from its scientific axes. Keep raw source identity in
a focused manifest. Never shorten a file by packing hundreds of values onto
one line or by moving a generated job table to another extension.

The 20-line limit is this repository's convention, not a NeurIPS or ICML rule.
Relevant examples use small experiment recipes with shared defaults and seed
loops: [GraphGPS](https://github.com/rampasek/GraphGPS/blob/main/main.py),
[BLIP](https://github.com/salesforce/BLIP/blob/main/train_retrieval.py), and
[GEARS](https://github.com/snap-stanford/GEARS/blob/master/demo/model_tutorial.ipynb).
Preserving explicit scientific choices matters more than copying any one
repository's configuration framework.
