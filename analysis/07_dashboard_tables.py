"""Step 7: tidy tables for the Power BI dashboard.

No new statistics here. This step reshapes what steps 01-06 already found into a small set of
Power BI-friendly CSVs in results/dashboard/ (one row per thing, stable column names, the same
group names everywhere). The only numbers computed fresh are counts and bins from the raw data
(group x customer-type cells and the distributions), and the script checks those against the
step 01 results before writing anything.

Conventions in every table:
- `group` uses the dataset's own names ("No E-Mail", "Mens E-Mail", "Womens E-Mail"); labels and
  sort order live once, in dim_group.csv.
- `outcome` is one of visit, purchase, spend.
- Rates are fractions (0.0125 = 1.25%): format them as percentages in Power BI.
- Columns ending in `_points` are percentage points (0.68 = 0.68 points).
- No randomness in this step; seeds of earlier simulations are copied in a `seed` column.

Columns are documented in dashboard/SPEC.md. Change a name there too, or the dashboard breaks.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "hillstrom.csv"
RES = ROOT / "results"
OUT = RES / "dashboard"

GROUPS = pd.DataFrame(
    {
        "group": ["No E-Mail", "Mens E-Mail", "Womens E-Mail"],
        "group_label": ["No email", "Men's email", "Women's email"],
        "is_control": [True, False, False],
        "group_order": [1, 2, 3],
    }
)
TYPE_ORDER = {"All customers": 0, "Men's-only": 1, "Women's-only": 2, "Both": 3}
FACT_LABELS = {
    "recency": "Months since last purchase",
    "history": "Past-year spend ($)",
    "mens": "Bought men's before",
    "womens": "Bought women's before",
    "newbie": "New customer",
    "urban": "Urban",
    "suburban": "Suburban",
    "rural": "Rural",
    "web": "Channel: web",
    "phone": "Channel: phone",
    "multichannel": "Channel: multichannel",
}
SPEND_BINS = [0, 0.005, 50, 100, 200, 300, 500]
SPEND_LABELS = ["$0", "under $50", "$50-100", "$100-200", "$200-300", "$300-500"]


def customer_type(df: pd.DataFrame) -> pd.Series:
    kind = np.select(
        [(df["mens"] == 1) & (df["womens"] == 0), (df["mens"] == 0) & (df["womens"] == 1)],
        ["Men's-only", "Women's-only"],
        default="Both",
    )
    return pd.Series(kind, index=df.index)


def group_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Counts per email group x customer type. Additive, so Power BI can sum them."""
    df = df.assign(customer_type=customer_type(df))
    cells = (
        df.groupby(["group", "customer_type"])
        .agg(
            people=("visit", "size"),
            visitors=("visit", "sum"),
            buyers=("conversion", "sum"),
            total_spend=("spend", "sum"),
        )
        .reset_index()
    )
    cells["total_spend"] = cells["total_spend"].round(2)
    cells["customer_type_order"] = cells["customer_type"].map(TYPE_ORDER)
    return cells


def distributions(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-binned counts for the three distribution charts (Power BI only sees summaries)."""
    parts = []
    rec = df.groupby(["group", "recency"]).size().rename("people").reset_index()
    rec["variable"] = "recency"
    rec["bin_order"] = rec["recency"]
    rec["bin_label"] = rec["recency"].astype(str)
    parts.append(rec)

    hist = df.groupby(["group", "history_segment"]).size().rename("people").reset_index()
    hist["variable"] = "past_spend"
    hist["bin_order"] = hist["history_segment"].str.split(")", regex=False).str[0].astype(int)
    hist["bin_label"] = hist["history_segment"].str.split(") ", n=1, regex=False).str[1]
    parts.append(hist)

    spend_bin = pd.cut(df["spend"], SPEND_BINS, labels=SPEND_LABELS, right=False)
    spend = (
        df.assign(bin_label=spend_bin)
        .groupby(["group", "bin_label"], observed=False)
        .size()
        .rename("people")
        .reset_index()
    )
    spend["bin_label"] = spend["bin_label"].astype(str)
    spend["variable"] = "spend_after_email"
    spend["bin_order"] = spend["bin_label"].map({s: i + 1 for i, s in enumerate(SPEND_LABELS)})
    parts.append(spend)

    cols = ["variable", "group", "bin_order", "bin_label", "people"]
    return pd.concat([p[cols] for p in parts], ignore_index=True)


def _row(**fields: object) -> dict:
    return fields


def comparisons() -> pd.DataFrame:
    """Every 'email vs something' lift, one row each, from steps 2, 3 and 6."""
    rows = []
    two = pd.read_csv(RES / "02_two_proportion.csv")
    for r in two[two["outcome"] == "visit"].itertuples():
        rows.append(
            _row(step=2, outcome="visit", customer_type="All customers", group=r.group,
                 versus=r.control, n_group=r.n_group, n_versus=r.n_control,
                 rate_group=r.rate_group, rate_versus=r.rate_control, diff_points=r.diff_points,
                 ci_low_points=r.ci_low_points, ci_high_points=r.ci_high_points,
                 interval_method="Wald", p_value=r.p_value, p_value_adjusted=np.nan,
                 adjustment="none", role="headline")
        )
    pair = pd.read_csv(RES / "03_pairwise_purchases.csv")
    for r in pair.itertuples():
        rows.append(
            _row(step=3, outcome="purchase", customer_type="All customers", group=r.group,
                 versus=r.versus, n_group=r.n_group, n_versus=r.n_versus,
                 rate_group=r.rate_group, rate_versus=r.rate_versus, diff_points=r.diff_points,
                 ci_low_points=r.wald_low_points, ci_high_points=r.wald_high_points,
                 interval_method="Wald", p_value=r.p_value, p_value_adjusted=r.holm_p_value,
                 adjustment="Holm over 3 pairs", role="headline")
        )
    typ = pd.read_csv(RES / "06_lifts_by_type.csv")
    for r in typ.itertuples():
        rows.append(
            _row(step=6, outcome="purchase", customer_type=r.customer_type, group=r.email,
                 versus="No E-Mail", n_group=r.n_email, n_versus=r.n_control,
                 rate_group=r.rate_email, rate_versus=r.rate_control, diff_points=r.lift_points,
                 ci_low_points=r.newcombe_low_points, ci_high_points=r.newcombe_high_points,
                 interval_method="Newcombe", p_value=r.p_value, p_value_adjusted=np.nan,
                 adjustment="none", role="context only" if r.customer_type == "Both"
                 else "by customer type")
        )
    out = pd.DataFrame(rows)
    decide = out["p_value_adjusted"].fillna(out["p_value"])
    out["significant_5pct"] = decide < 0.05
    out["customer_type_order"] = out["customer_type"].map(TYPE_ORDER)
    out["comparison"] = np.where(
        out["customer_type"] == "All customers",
        out["group"] + " vs " + out["versus"],
        out["group"] + " vs " + out["versus"] + " (" + out["customer_type"] + ")",
    )
    out.insert(0, "comparison_id", [f"C{i + 1:02d}" for i in range(len(out))])
    return out


def customer_type_gaps() -> pd.DataFrame:
    gap = pd.read_csv(RES / "06_difference_of_lifts.csv")
    tp = pd.read_csv(RES / "06_trust_and_power.csv")
    out = gap.merge(tp[["email", "false_alarm_rate_no_gap", "mde_points_80pct_power", "seed"]],
                    on="email")
    out = out.rename(columns={"email": "group", "holm_p_value": "p_value_adjusted",
                              "significant_after_holm": "significant_5pct"})
    out["adjustment"] = "Holm over 2 pre-registered tests"
    out["gap_below_detectable"] = out["diff_points"].abs() < out["mde_points_80pct_power"]
    cols = ["group", "contrast", "diff_points", "ci_low_points", "ci_high_points", "p_value",
            "p_value_adjusted", "adjustment", "significant_5pct", "logistic_interaction_p",
            "false_alarm_rate_no_gap", "mde_points_80pct_power", "gap_below_detectable", "seed"]
    return out[cols]


def robustness() -> pd.DataFrame:
    rob = pd.read_csv(RES / "02b_robustness.csv")
    rob = rob.rename(columns={"significant_at_5pct": "significant_5pct"})
    rob["method_order"] = rob.groupby("group").cumcount() + 1
    rob["outcome"] = "purchase"
    rob["seed"] = rob["seed"].astype("Int64")
    cols = ["outcome", "group", "method_order", "method", "lift_points", "ci_low_points",
            "ci_high_points", "p_value", "significant_5pct", "note", "seed"]
    return rob[cols]


def balance() -> pd.DataFrame:
    means = pd.read_csv(RES / "01b_balance_check.csv").melt(
        id_vars="before_email_fact", var_name="group", value_name="mean_value")
    smd = pd.read_csv(RES / "01c_balance_smd.csv")
    out = means.merge(smd, on=["before_email_fact", "group"], how="left")
    out = out.rename(columns={"before_email_fact": "fact"})
    out["fact_label"] = out["fact"].map(FACT_LABELS)
    out["fact_order"] = out["fact"].map({f: i + 1 for i, f in enumerate(FACT_LABELS)})
    out["abs_standardized_difference"] = out["standardized_difference"].abs()
    cols = ["fact_order", "fact", "fact_label", "group", "mean_value", "standardized_difference",
            "abs_standardized_difference"]
    return out[cols].sort_values(["fact_order", "group"]).reset_index(drop=True)


def trust_check() -> pd.DataFrame:
    t4 = pd.read_csv(RES / "04_trust_check.csv")
    t4.insert(0, "step", 4)
    t4["scenario_order"] = pd.factorize(t4["scenario"])[0] + 1
    t6 = pd.read_csv(RES / "06_trust_and_power.csv")
    sims, se = t6["reps"], np.sqrt(0.05 * 0.95 / t6["reps"])
    t6 = pd.DataFrame(
        {
            "step": 6,
            "scenario": t6["email"] + ": " + t6["contrast"] + ", no real gap",
            "source": "simulated at real cell sizes",
            "method": "difference of lifts (z)",
            "measures": "false-alarm rate",
            "nominal": t6["nominal"],
            "observed": t6["false_alarm_rate_no_gap"],
            "band_low": 0.05 - 1.96 * se,
            "band_high": 0.05 + 1.96 * se,
            "reps": sims,
            "seed": t6["seed"],
        }
    )
    inside = (t6["observed"] >= t6["band_low"]) & (t6["observed"] <= t6["band_high"])
    t6["reading"] = np.where(inside, "calibrated", "check")
    t6["scenario_order"] = t4["scenario_order"].max() + np.arange(1, len(t6) + 1)
    out = pd.concat([t4, t6], ignore_index=True)
    out["n_per_group"] = out["n_per_group"].astype("Int64")
    out["inside_band"] = (out["observed"] >= out["band_low"]) & (out["observed"] <= out["band_high"])
    cols = ["step", "scenario_order", "scenario", "source", "n_per_group", "true_rate",
            "expected_buyers_per_group", "method", "measures", "nominal", "observed", "band_low",
            "band_high", "inside_band", "reading", "reps", "seed"]
    return out[cols]


def power_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    ss = pd.read_csv(RES / "05_sample_size.csv")
    ss["lift_points"] = ss["lift_points"].round(2)
    curve = ss.rename(columns={"n_per_group_rounded_up": "n_per_group",
                               "total_people_both_groups": "total_people"})
    curve = curve[["baseline_rate", "lift_points", "power_target", "alpha", "n_per_group",
                   "total_people"]]
    chk = pd.read_csv(RES / "05_power_checks.csv")
    chk["lift_points"] = chk["lift_points"].round(2)
    chk.insert(0, "check_id", [f"P{i + 1:02d}" for i in range(len(chk))])
    long = chk.melt(
        id_vars=["check_id", "case", "baseline_rate", "lift_points", "n_per_group",
                 "exaggeration_ratio", "seed"],
        value_vars=["power_formula", "power_statsmodels", "power_simulated"],
        var_name="power_source", value_name="power",
    )
    long["power_source"] = long["power_source"].str.replace("power_", "", regex=False)
    sim = chk.set_index("check_id")[["sim_low", "sim_high"]]
    long = long.join(sim, on="check_id")
    is_sim = long["power_source"] == "simulated"
    long.loc[~is_sim, ["sim_low", "sim_high"]] = np.nan
    return curve, long.sort_values(["check_id", "power_source"]).reset_index(drop=True)


def check_against_step01(cells: pd.DataFrame) -> None:
    """The raw counts must reproduce step 01's rates, or the file is not the same data."""
    ref = pd.read_csv(RES / "01_group_summary.csv").set_index("segment")
    tot = cells.groupby("group")[["people", "buyers", "visitors", "total_spend"]].sum()
    print("Check against step 01 (rates from the new counts vs results/01_group_summary.csv):")
    for g, r in tot.iterrows():
        mine = (r.people, r.visitors / r.people, r.buyers / r.people, r.total_spend / r.people)
        theirs = (ref.loc[g, "people"], ref.loc[g, "visit_rate"], ref.loc[g, "purchase_rate"],
                  ref.loc[g, "spend_per_person"])
        print(f"  {g:14s} people {mine[0]:>6.0f} vs {theirs[0]:>6.0f} | purchase "
              f"{mine[2]:.5%} vs {theirs[2]:.5%} | spend/person {mine[3]:.4f} vs {theirs[3]:.4f}")
        assert np.allclose(mine, theirs, rtol=0, atol=1e-6), f"{g} does not match step 01"


def main() -> None:
    df = pd.read_csv(DATA).rename(columns={"segment": "group"})
    cells = group_cells(df)
    check_against_step01(cells)

    curve, checks = power_tables()
    tables = {
        "dim_group": GROUPS,
        "group_cells": cells,
        "distributions": distributions(df),
        "balance": balance(),
        "comparisons": comparisons(),
        "robustness": robustness(),
        "customer_type_gaps": customer_type_gaps(),
        "trust_check": trust_check(),
        "power_curve": curve,
        "power_checks": checks,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"\nWrote {len(tables)} tables to {OUT.relative_to(ROOT)}/:")
    for name, table in tables.items():
        unknown = set(table.get("group", pd.Series(dtype=str))) - set(GROUPS["group"])
        assert not unknown, f"{name}: unknown group names {unknown}"
        table.to_csv(OUT / f"{name}.csv", index=False)
        print(f"  {name + '.csv':24s} {len(table):>3d} rows, {table.shape[1]:>2d} columns")

    comp = tables["comparisons"].set_index("comparison")
    men = comp.loc["Mens E-Mail vs No E-Mail"].query("outcome == 'purchase'").iloc[0]
    print("\nNumbers the dashboard must show (from the new tables):")
    for g, r in cells.groupby("group")[["buyers", "people"]].sum().iterrows():
        print(f"  purchase rate, {g:14s} {r.buyers / r.people:.3%}")
    print(f"  men's email purchase lift  {men.diff_points:+.2f} points "
          f"({men.ci_low_points:.2f} to {men.ci_high_points:.2f})")
    spenders = int((df["spend"] > 0).sum())
    print(f"  spenders {spenders}; spent $0: {1 - spenders / len(df):.1%}")
    print(f"  largest |standardized difference| "
          f"{tables['balance']['abs_standardized_difference'].max():.3f}")


if __name__ == "__main__":
    main()
