# Step 7: tables for the Power BI dashboard (2026-12-07)

No new statistics. `analysis/07_dashboard_tables.py` reshapes steps 01-06 into 10 tidy CSVs in
`results/dashboard/` for Power BI. Spec: `dashboard/SPEC.md`; DAX: `dashboard/measures.dax`;
build lessons 7-11: `dashboard/LEARNING_PATH.md`. No randomness in this step.

## Data
- Same Hillstrom file as step 2, fetched this time from the scikit-uplift mirror
  (hillstorm_no_indices.csv.gz) because the blog's HTTPS is broken. Gitignored, not committed.
- Same data check: re-running steps 01 and 02 on it reproduced their CSVs byte for byte, and step 07
  asserts its new counts match `results/01_group_summary.csv` before writing anything.
- Computed fresh from raw data (counts only): group x customer-type cells, binned distributions.
  Everything else is copied from the step CSVs.

## Checks (tests/test_dashboard_tables.py, 27 passing)
- Each CSV's columns match the spec, in order (the dashboard contract).
- Rates from the counts equal step 01; the DAX-style lift from counts equals the Python lift
  for all 6 email x customer-type cells and both headline lifts.
- Headline numbers: men's purchase lift +0.68 (0.50 to 0.86); largest balance gap 0.014;
  578 spenders; every distribution sums to the group sizes.

## User's reading
(to fill in after the dashboard is built)
