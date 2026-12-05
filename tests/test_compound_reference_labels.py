"""Keep selected-reference plot labels aligned with their saved source identities."""

import unittest
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt

from graphperturb.analysis import tahoe_scaffold_transfer as compound_transfer
from graphperturb.plot_style import configure


def reference_aliases(family: str) -> list[dict]:
    """Build complete primary reference aliases for two control assignments.

    Args:
        family (str): Selected fitted or unfitted reference family.

    Returns:
        list[dict]: Exact source and paired-graph identities for all six aliases.
    """
    rows = []
    for orientation in (0, 1):
        preparation = f"swap_{orientation}/primary"
        for seed in (1, 2, 3):
            source_seed = seed if family == "mlp" else (0 if family == "reference" else 1)
            arm = "no_change" if family == "reference" else "state_present_targets_present"
            rows.append(
                {
                    "job": f"{preparation}/selected_simple/validation_selected/seed_{seed}",
                    "reference_source_job": f"{preparation}/{family}/{arm}/seed_{source_seed}",
                    "reference_reused_across_graph_seeds": family != "mlp",
                    "paired_graph_job": f"{preparation}/graph/correct/seed_{seed}",
                    "selected_candidate": f"{family}/{arm}",
                }
            )
    return rows


class CompoundReferenceLabelTests(unittest.TestCase):
    """Avoid naming ridge when validation selected a different reference."""

    def tearDown(self):
        """Release figure state after every check.

        Returns:
            None: Close open Matplotlib figures.
        """
        plt.close("all")

    def test_fitted_reference_label_matches_all_primary_aliases(self):
        """Display MLP selections accurately while preserving verified ridge labels.

        Returns:
            None: Check the rendered label for both eligible fitted families.
        """
        fixture = Path(__file__).parent / "fixtures" / "plotting" / "compound_generalisation.json"
        data = compound_transfer.load_results(fixture)
        for family, expected in (("ridge", "Selected ridge"), ("mlp", "Selected MLP")):
            with self.subTest(family=family):
                data["selected_reference_aliases"] = reference_aliases(family)
                figure = compound_transfer.draw_fresh_edges(data, configure("light"))
                self.assertEqual(figure.axes[0].get_yticklabels()[0].get_text(), expected)

    def test_unverified_or_mixed_reference_identity_remains_generic(self):
        """Use a generic label for absent, partial, inconsistent or mixed metadata.

        Returns:
            None: Reject unsupported family-specific display claims.
        """
        ridge, mlp = reference_aliases("ridge"), reference_aliases("mlp")
        wrong_pair = deepcopy(ridge)
        wrong_pair[0]["paired_graph_job"] = "swap_1/primary/graph/correct/seed_1"
        for aliases in (
            None,
            [],
            ridge[:-1],
            [*ridge[:-1], ridge[0]],
            [*ridge[:3], *mlp[3:]],
            reference_aliases("reference"),
            wrong_pair,
        ):
            with self.subTest(aliases=aliases):
                self.assertEqual(
                    compound_transfer._selected_reference_label(
                        {"selected_reference_aliases": aliases}
                    ),
                    "Selected simple reference",
                )
        self.assertEqual(
            compound_transfer._selected_reference_label({}), "Selected simple reference"
        )

    def test_declared_one_and_two_repeat_aliases_keep_verified_labels(self):
        """Smaller new-run budgets remain explicit and cannot masquerade as three repeats."""
        for repeats in (1, 2):
            aliases = [
                row for row in reference_aliases("mlp")
                if int(row["job"].rsplit("seed_", 1)[1]) <= repeats
            ]
            data = {"optimization_repeats": repeats, "selected_reference_aliases": aliases}
            self.assertEqual(compound_transfer._selected_reference_label(data), "Selected MLP")
            data.pop("optimization_repeats")
            self.assertEqual(
                compound_transfer._selected_reference_label(data), "Selected simple reference"
            )


if __name__ == "__main__":
    unittest.main()
