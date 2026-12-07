# Learning Power BI with this project

Goal: learn to visualise the data and the findings in Power BI Desktop (Windows). Plan agreed
2026-11-12: finish the statistics steps first, then build the dashboard in one stretch.
Statistics steps 01-06 are done; the dashboard tables are ready (step 07, 2026-12-07).

## Idea: rebuild charts we already trust
Each lesson rebuilds a Python chart in Power BI and gives the number it must show. If Power BI
disagrees, the data load or the formula is wrong. Same trust-but-verify habit as the rest of the project.
Think of the Python results as the answer key at the back of the textbook: you still do the
problem yourself, but you know at once when you went wrong. (Where the analogy stops: the answer
key can be wrong too. Here each key number was itself checked against SciPy or statsmodels.)

All data comes from `results/dashboard/` (10 small CSVs). What each visual shows, and every
column, is in `SPEC.md`. The DAX is in `measures.dax`.

| Lesson | You build | Table(s) | Number to match |
|---|---|---|---|
| 1. Load and first chart | Purchase rate by email group | `group_cells`, `dim_group` | 0.573% none, 1.253% men's, 0.884% women's |
| 2. Distributions | Recency and past-spend charts, spend zeros | `distributions` | 578 spenders; 99.1% spent $0 |
| 3. Results with ranges | Lift with 95% intervals (error bars) | `comparisons` | men's +0.68 points, 0.50 to 0.86 |
| 4. Balance | Balance dot chart | `balance` | largest standardized difference 0.014 |
| 5. The dashboard | Page 1: slicer, KPI cards, charts, text box for your conclusion | all of the above | |
| 6. Trust-check page | Page 3: calibration and robustness | `trust_check`, `robustness` | z-test false alarms 0.0503 at n=2,000 |
| 7. Data model | One group table that filters every page | `dim_group` | slicer on "Men's email" changes every visual |
| 8. Measures, not columns | Rates rebuilt from counts in DAX | `group_cells` | lift +0.68 from DAX equals `comparisons` |
| 9. Who it works for | Page 4: matrix and lifts by customer type | `group_cells`, `comparisons`, `customer_type_gaps` | women's email: +0.06 men's-only, +0.51 women's-only |
| 10. Planning page | Page 5: sample-size curve, power agreement | `power_curve`, `power_checks` | 12,512 per group for +0.3 points at 80% |
| 11. Finish and share | Your conclusions, PDF export, screenshots | | |

## Setup
1. Install Power BI Desktop (free, Windows 10 or later): Microsoft Store, or Microsoft's Download
   Center page linked from https://learn.microsoft.com/power-bi/fundamentals/desktop-get-the-desktop
2. Get the tables: open https://github.com/Zeronos55/AB-Testing, then Code, Download ZIP, and unzip
   it somewhere you will keep (Power BI remembers the folder path). The dashboard tables are in
   `results/dashboard/`. You do not need the raw `hillstrom.csv` for the dashboard.
3. If your Windows uses a comma as the decimal point, read "Decimal points" under Facts below first.

## Lessons 1-4 with the new tables (short version)
- Load: Home, Get data, Text/CSV, pick a file, Load. Repeat for each CSV you need (or Get data,
  Folder, then Combine is *not* what we want: the tables have different columns).
- Lesson 1: add measure `Purchase rate` (lesson 8 explains why a measure). Clustered column chart,
  axis `dim_group[group_label]`, value `Purchase rate`. Needs the lesson 7 relationship first, or
  every bar shows the same number (that wrong picture is worth seeing once).
- Lesson 2: column chart from `distributions`, filter pane `variable` = recency, axis `bin_label`,
  value `people`. Sort the axis by `bin_order` (select `bin_label` in Data view, Column tools,
  Sort by column). The bins are already made, so no "New group" is needed.
- Lesson 3: see `SPEC.md` page 1, "Bar with error bars".
- Lesson 4: scatter chart, x `standardized_difference`, y `fact_label`, legend `group`.

## Lesson 7: the data model (one table to rule the group names)
Why: every table has a `group` column. Without a link, a slicer on one table's `group` filters only
that table. With one small "dimension" table that every other table points to, one slicer drives
all pages. A dimension table is a short list of the things you slice by; the big tables of counts
and results are called fact tables.
1. Model view. Drag `dim_group[group]` onto `group[group]` of each table listed in `SPEC.md`,
   "Data model". Check each line shows 1 on the `dim_group` side and * on the other.
2. Sort `group_label` by `group_order`, so bars run No email, Men's, Women's.
3. Hide `group` in the fact tables (right-click, Hide in report view), so you always reach for
   `group_label`. One name, one place: fewer ways to build a wrong chart.
Check: a slicer on `dim_group[group_label]` set to "Men's email" changes visuals built from
`comparisons` and from `balance`.

## Lesson 8: measures rebuild rates from counts
Intuition: a stored rate is a finished cake; you cannot un-bake it into a different slice. Counts
are the ingredients: Power BI can bake any slice you filter to. Exact version: a measure is a
formula Power BI recalculates for whatever filters a visual applies; a column is computed once
per row when the data loads.
1. Paste the measures from `measures.dax` (Modeling, New measure, one at a time).
2. Card with `Purchase rate`, no filters: 0.903% (all 64,000 people). Add the group slicer:
   0.573%, 1.253%, 0.884%.
3. Table with `dim_group[group_label]` and `Lift vs control (points)`: +0.68 men's, +0.31 women's.
   These come from counts, the same numbers as `comparisons[diff_points]` from Python. This is the
   check: two independent routes, one answer.
4. What DAX does not give you: the interval and the p-value. Those come from `comparisons`, where
   they were computed and checked against statsmodels. Do not rebuild them in DAX.
Trap to see once: averaging the per-type purchase rates (for example `AVERAGE` over the step 6 rows
of `comparisons[rate_group]`) weighs a cell of 2,150 people the same as one of 9,600. Counts first, then divide.

## Lesson 9: who does the email work for? (page 4)
1. Matrix: rows `group_cells[customer_type]` (sort by `customer_type_order`), columns
   `dim_group[group_label]`, value `Purchase rate`. Check: Women's email, Men's-only = 0.613%.
2. Error-bar chart from `comparisons`, filter `step` = 6: axis `customer_type`, legend
   `group_label`, value `Lift (points)`, bounds `Lift CI low` / `Lift CI high`.
3. Conditional formatting: grey the bars where `role` = "context only" (the "Both" type was not
   pre-registered; it is a hint, not a finding).
4. Table from `customer_type_gaps`. Read `gap_below_detectable` next to `significant_5pct`:
   the women's-email gap is significant, but smaller than the 0.51 points this data can reliably
   detect, so its size is probably overstated (winner's curse, step 5).

## Lesson 10: planning page (page 5)
1. Line chart from `power_curve`: x `lift_points`, y `n_per_group`, legend `power_target`.
   Check: 12,512 per group for +0.3 points at 80% power. Try a log scale on y.
2. Clustered column from `power_checks`: axis `check_id`, legend `power_source`, value `power`.
   Formula and statsmodels bars should be identical; simulated within `sim_low` to `sim_high`.

## Lesson 11: finish and share
1. Write your conclusion in the text box on each page, in your own words. The tables give the
   evidence; the conclusion is yours (and goes into `notes/` too).
2. File, Export, PDF. Plus a few screenshots for a portfolio.

## Facts to remember
- Power BI has no built-in histogram: bin a numeric column ("New group", type Bin) and plot it as a
  column chart. Bins work on columns, not on measures. (Our `distributions` table is pre-binned.)
- Error bars need columns or measures holding the lower and upper limits (our tables have them).
  Menu location depends on the Desktop version (Analytics pane or Format pane); find it on screen.
- `*_points` columns are already percentage points: format as a decimal number, never Percentage.
- Decimal points: the CSVs use a dot. If Windows uses a comma, numbers can load wrong (0.0125
  becomes 125). In Power Query (Transform data), right-click the column, Change type, Using locale,
  Decimal number, English (United States). Check one known number afterwards.
- Publishing to the online service has its own sign-in rules; check Microsoft's current page.
  For a portfolio, a `.pbix` file plus a PDF export or screenshots avoids the question.
