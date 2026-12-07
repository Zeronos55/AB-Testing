"""Safety net for the dashboard tables (results/dashboard/, made by analysis/07_dashboard_tables.py).

Checks the dashboard contract (columns match dashboard/SPEC.md) and that the tables still show
the numbers the Python steps found. Needs only the committed CSVs, not the raw data.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "dashboard"
SPEC = ROOT / "dashboard" / "SPEC.md"
GROUPS = {"No E-Mail", "Mens E-Mail", "Womens E-Mail"}


def spec_columns() -> dict[str, list[str]]:
    """Read each '### name.csv' section's column table from the spec."""
    out: dict[str, list[str]] = {}
    current = None
    for line in SPEC.read_text(encoding="utf-8").splitlines():
        head = re.match(r"^### (\w+\.csv)\s*$", line)
        if head:
            current = head.group(1)
            out[current] = []
        elif current and line.startswith("| ") and not line.startswith("| column"):
            out[current].append(line.split("|")[1].strip())
    return out


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / name)


def test_every_table_is_in_the_spec_and_back():
    on_disk = {p.name for p in TABLES.glob("*.csv")}
    assert on_disk == set(spec_columns())


@pytest.mark.parametrize("name", sorted(spec_columns()))
def test_columns_match_spec(name):
    assert list(load(name).columns) == spec_columns()[name]


@pytest.mark.parametrize("name", sorted(spec_columns()))
def test_group_names_are_the_dataset_names(name):
    table = load(name)
    if "group" in table.columns:
        assert set(table["group"]) <= GROUPS


def test_purchase_rates_match_step_01():
    cells = load("group_cells.csv").groupby("group")[["buyers", "people"]].sum()
    ref = pd.read_csv(ROOT / "results" / "01_group_summary.csv").set_index("segment")
    rate = cells["buyers"] / cells["people"]
    assert np.allclose(rate, ref.loc[rate.index, "purchase_rate"], rtol=0, atol=1e-12)
    assert round(rate["Mens E-Mail"] * 100, 3) == 1.253


def test_dax_style_lift_matches_comparisons():
    """What the 'Lift vs control (points)' measure computes must equal the Python lift."""
    cells = load("group_cells.csv")
    comp = load("comparisons.csv")
    for (ctype, grp), cell in cells.groupby(["customer_type", "group"]):
        if grp == "No E-Mail":
            continue
        ctrl = cells[(cells["customer_type"] == ctype) & (cells["group"] == "No E-Mail")]
        lift = (cell["buyers"].sum() / cell["people"].sum()
                - ctrl["buyers"].sum() / ctrl["people"].sum()) * 100
        row = comp[(comp["customer_type"] == ctype) & (comp["group"] == grp)
                   & (comp["versus"] == "No E-Mail") & (comp["outcome"] == "purchase")]
        assert len(row) == 1
        assert lift == pytest.approx(row["diff_points"].iloc[0], abs=1e-10)


def test_headline_numbers():
    comp = load("comparisons.csv").set_index("comparison_id")
    men = comp.loc["C03"]
    assert (men["group"], men["versus"], men["outcome"]) == ("Mens E-Mail", "No E-Mail", "purchase")
    assert (round(men["diff_points"], 2), round(men["ci_low_points"], 2),
            round(men["ci_high_points"], 2)) == (0.68, 0.50, 0.86)
    assert round(load("balance.csv")["abs_standardized_difference"].max(), 3) == 0.014
    spend = load("distributions.csv").query("variable == 'spend_after_email'")
    assert spend["people"].sum() == 64_000
    assert spend.loc[spend["bin_label"] != "$0", "people"].sum() == 578


def test_each_distribution_covers_everyone():
    dist = load("distributions.csv")
    sizes = dist.groupby(["variable", "group"])["people"].sum().unstack()
    for variable, row in sizes.iterrows():
        assert row.to_dict() == {"Mens E-Mail": 21307, "No E-Mail": 21306,
                                 "Womens E-Mail": 21387}, variable


def test_intervals_contain_their_estimate():
    for name, est in [("comparisons.csv", "diff_points"), ("robustness.csv", "lift_points"),
                      ("customer_type_gaps.csv", "diff_points")]:
        t = load(name).dropna(subset=["ci_low_points"])
        assert (t["ci_low_points"] <= t[est]).all() and (t[est] <= t["ci_high_points"]).all()


def test_significance_flag_follows_the_p_value_used():
    comp = load("comparisons.csv")
    used = comp["p_value_adjusted"].fillna(comp["p_value"])
    assert (comp["significant_5pct"] == (used < 0.05)).all()
