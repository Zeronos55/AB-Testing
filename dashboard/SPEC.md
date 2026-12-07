# Dashboard spec

What the Power BI dashboard shows, which table feeds each visual, and the question each visual
answers. Claude writes the tables and this spec; the user builds the `.pbix` and writes the
conclusions. Build steps are lessons 7 to 12 in `LEARNING_PATH.md`.

Data: `results/dashboard/*.csv`, written by `analysis/07_dashboard_tables.py` from steps 01-06.
Re-run that script after any analysis step changes. It checks its counts against step 01 first.

## Conventions (same in every table)
- `group` holds the dataset's names: `No E-Mail`, `Mens E-Mail`, `Womens E-Mail`. Display labels
  and sort order live once, in `dim_group.csv`.
- `outcome` is `visit` or `purchase` (purchase = the dataset's `conversion` column).
- Rates (`*_rate`, `rate_*`, `observed`, `nominal`, `power`) are fractions: 0.0125 means 1.25%.
  Format as Percentage in Power BI.
- `*_points` columns are already in percentage points: 0.68 means +0.68 points. Format as a
  decimal number, 2 places. Do not format these as Percentage (that would show 68%).
- `*_order` columns exist only to sort a text column ("Sort by column" in Power BI).
- `significant_5pct` uses the adjusted p-value where the step adjusted for several tests
  (Holm), otherwise the plain p-value.
- `seed` is the seed of the simulation that made the number (blank when nothing was random).
- CSVs use a dot as the decimal point. If Windows uses a comma, set the column types in Power Query
  with "Using locale" and pick English (United States).

## Data model
`dim_group[group]` (one side) to `group[group]` (many side) in: `group_cells`, `distributions`,
`balance`, `comparisons`, `robustness`, `customer_type_gaps`. Single direction. One group slicer
(on `dim_group[group_label]`) then filters every page. `trust_check`, `power_curve` and
`power_checks` stand alone (they are about methods, not about one email group).

## Pages

### Page 1: Did the emails work?
| Visual | Fields | Question it answers |
|---|---|---|
| Slicer | `dim_group[group_label]` | Which groups am I looking at? |
| 3 cards | measures `Purchase rate`, `Visit rate`, `Spend per person` | What happened, in plain rates? |
| Clustered column | axis `dim_group[group_label]`, value `Purchase rate` | Which group bought most? (0.573%, 1.253%, 0.884%) |
| Bar with error bars | `comparisons`, filter `customer_type = All customers`, `versus = No E-Mail`; axis `group`, value `Lift (points)`, bounds `Lift CI low`/`Lift CI high`; slicer on `outcome` | How much did each email add, and how sure are we? (men's purchase +0.68, 0.50 to 0.86) |
| Table | `comparisons` row `Mens E-Mail vs Womens E-Mail`: `diff_points`, `ci_*`, `p_value_adjusted` | Is men's better than women's, or only both better than nothing? |
| Text box | user's words | The conclusion for this page |

### Page 2: Was the comparison fair?
| Visual | Fields | Question it answers |
|---|---|---|
| Scatter (dot chart) | `balance`: x `standardized_difference`, y `fact_label`, legend `group` | Did the coin-flip split make groups alike before the email? (largest gap 0.014; 0.1 is the usual worry line) |
| Card | `Largest balance gap` | One number to remember |
| Column chart, small multiples by `group` | `distributions`, filter `variable = recency`; axis `bin_label` (sort by `bin_order`), value `people` | Do the groups look the same in months since last purchase? |
| Same, `variable = past_spend` | | Same, for past-year spend (the dataset's own 7 bands) |
| Same, `variable = spend_after_email` | + card `Share who spent $0` | Why averages of spend are fragile (99.1% spent $0; 578 spenders) |

### Page 3: Can we trust the result?
| Visual | Fields | Question it answers |
|---|---|---|
| Bar with error bars | `robustness`: axis `method` (sort by `method_order`), value `lift_points`, bounds `ci_low_points`/`ci_high_points`; small multiples by `group` | Do other reasonable methods tell the same story? |
| Table | `robustness[method]`, `p_value`, `significant_5pct`, `note` | Does any method flip the verdict? (none do) |
| Scatter or line | `trust_check`, filter `measures = false-alarm rate`: x `scenario` (sort by `scenario_order`), y `observed`, legend `method`; constant line 0.05 | With no real difference, how often does each test cry wolf? |
| Same | filter `measures = interval coverage`; constant line 0.95 | How often does the 95% range really catch the truth? |
| Table | `trust_check[scenario]`, `method`, `observed`, `band_low`, `band_high`, `reading` | Which scenarios pass, which are conservative |

### Page 4: Who does the email work for?
| Visual | Fields | Question it answers |
|---|---|---|
| Slicer | `group_cells[customer_type]` (sort by `customer_type_order`) | Look at one kind of past buyer |
| Matrix | rows `customer_type`, columns `group_label`, value `Purchase rate` | Purchase rate in each cell |
| Bar with error bars | `comparisons`, filter `step = 6`: axis `customer_type`, legend `group`, value `Lift (points)`, bounds | Which email lifts which past buyers? (women's email: +0.06 for men's-only, +0.51 for women's-only) |
| Table | `customer_type_gaps`: all columns but `seed` | Is the gap between types real? (women's email yes, Holm p 0.015; men's email no, p 0.88) |
| Text box | user's words | Caveat: `role = context only` rows ("Both") are exploratory, show them grey |

### Page 5: How big a test do we need?
| Visual | Fields | Question it answers |
|---|---|---|
| Line chart | `power_curve`: x `lift_points`, y `n_per_group`, legend `power_target` | People per group needed to catch a lift of a given size |
| Clustered column | `power_checks`: axis `check_id` or `n_per_group`, legend `power_source`, value `power` | Do formula, statsmodels and simulation agree? |
| Line | `power_checks`, filter `case = fixed n`, `power_source = simulated`: x `n_per_group`, y `exaggeration_ratio` | Winner's curse: small tests that "win" overstate the lift |

## Measures
Full DAX in `measures.dax`. Each must match a number from the Python results; if it does not,
the load or the formula is wrong, not the statistics.

| Measure | Must show |
|---|---|
| `Purchase rate` | 0.573% none, 1.253% men's, 0.884% women's |
| `Visit rate` | 10.62%, 18.28%, 15.14% |
| `Spend per person` | $0.65, $1.42, $1.08 |
| `Lift vs control (points)` | +0.68 men's, +0.31 women's (purchase) |
| `Lift (points)` with `Lift CI low`/`high` | men's purchase 0.50 to 0.86 |
| `Largest balance gap` | 0.014 |
| `Share who spent $0` | 99.1% |

## Tables and columns
The test `tests/test_dashboard_tables.py` checks that every CSV has exactly these columns, in this order.

### dim_group.csv
One row per email group. The model's only dimension table.
| column | type | meaning |
|---|---|---|
| group | text | dataset name, key for relationships |
| group_label | text | display name |
| is_control | true/false | the no-email group |
| group_order | whole number | sort order for `group_label` |

### group_cells.csv
One row per email group x customer type (types from past-purchase flags, not gender; every
customer is in exactly one type). Counts only, so they add up under any filter.
| column | type | meaning |
|---|---|---|
| group | text | email group |
| customer_type | text | Men's-only, Women's-only, Both |
| people | whole number | customers in the cell |
| visitors | whole number | visited the site within two weeks |
| buyers | whole number | bought within two weeks |
| total_spend | decimal | dollars spent within two weeks |
| customer_type_order | whole number | sort order |

### distributions.csv
Pre-binned counts for histograms (Power BI only sees summaries).
| column | type | meaning |
|---|---|---|
| variable | text | recency, past_spend, spend_after_email |
| group | text | email group |
| bin_order | whole number | sort order of the bin |
| bin_label | text | months (recency), dollar band (others) |
| people | whole number | customers in the bin |

### balance.csv
Before-email facts by group, step 2c.
| column | type | meaning |
|---|---|---|
| fact_order | whole number | sort order |
| fact | text | column name in the data |
| fact_label | text | display name |
| group | text | email group |
| mean_value | decimal | group average (a share for yes/no facts) |
| standardized_difference | decimal | (email mean - no-email mean) / pooled SD; blank for the no-email group |
| abs_standardized_difference | decimal | size of the above, ignoring sign |

### comparisons.csv
One row per "this group vs that group" lift, steps 2, 3 and 6.
| column | type | meaning |
|---|---|---|
| comparison_id | text | stable id, C01... |
| step | whole number | analysis step that made it |
| outcome | text | visit or purchase |
| customer_type | text | All customers, or a type (step 6) |
| group | text | group being compared |
| versus | text | group it is compared with |
| n_group | whole number | people in `group` |
| n_versus | whole number | people in `versus` |
| rate_group | decimal | outcome rate in `group` |
| rate_versus | decimal | outcome rate in `versus` |
| diff_points | decimal | rate_group - rate_versus, in points |
| ci_low_points | decimal | 95% interval, low end, points |
| ci_high_points | decimal | 95% interval, high end, points |
| interval_method | text | Wald or Newcombe |
| p_value | decimal | two-sided p-value |
| p_value_adjusted | decimal | Holm-adjusted p, blank if not adjusted |
| adjustment | text | which correction, or none |
| role | text | headline, by customer type, context only |
| significant_5pct | true/false | adjusted p (or p) below 0.05 |
| customer_type_order | whole number | sort order |
| comparison | text | readable name of the row |

### robustness.csv
The purchase lift by other methods, step 3b.
| column | type | meaning |
|---|---|---|
| outcome | text | purchase |
| group | text | email group (vs no email) |
| method_order | whole number | sort order |
| method | text | test or interval used |
| lift_points | decimal | the lift, points (same for every method) |
| ci_low_points | decimal | interval low end, blank for tests without one |
| ci_high_points | decimal | interval high end |
| p_value | decimal | blank for interval-only rows |
| significant_5pct | true/false | p below 0.05, blank for interval-only rows |
| note | text | odds ratio or caveat |
| seed | whole number | permutation seed, else blank |

### customer_type_gaps.csv
The two pre-registered tests of step 6: is an email's lift different between two customer types?
| column | type | meaning |
|---|---|---|
| group | text | email |
| contrast | text | which lift minus which |
| diff_points | decimal | difference of lifts, points |
| ci_low_points | decimal | 95% interval, low end |
| ci_high_points | decimal | 95% interval, high end |
| p_value | decimal | z-test p |
| p_value_adjusted | decimal | Holm over the two tests |
| adjustment | text | correction used |
| significant_5pct | true/false | adjusted p below 0.05 |
| logistic_interaction_p | decimal | second look on the odds scale |
| false_alarm_rate_no_gap | decimal | trust check: share of fake no-gap experiments flagged |
| mde_points_80pct_power | decimal | smallest gap detectable 80% of the time |
| gap_below_detectable | true/false | observed gap smaller than that: likely exaggerated if significant |
| seed | whole number | simulation seed |

### trust_check.csv
A/A simulations (steps 4 and 6): how often each method cries wolf, how often intervals cover.
| column | type | meaning |
|---|---|---|
| step | whole number | 4 or 6 |
| scenario_order | whole number | sort order |
| scenario | text | sizes and rate simulated |
| source | text | simulated, or real data reused |
| n_per_group | whole number | people per group (blank for step 6: real cell sizes) |
| true_rate | decimal | purchase rate used in the simulation |
| expected_buyers_per_group | decimal | n x rate |
| method | text | test or interval |
| measures | text | false-alarm rate or interval coverage |
| nominal | decimal | target: 0.05 or 0.95 |
| observed | decimal | what the simulation found |
| band_low | decimal | simulation noise band around the target, low |
| band_high | decimal | band, high |
| inside_band | true/false | observed within the band |
| reading | text | calibrated, conservative (valid), and so on |
| reps | whole number | simulated experiments |
| seed | whole number | simulation seed |

### power_curve.csv
Step 5: people needed per group.
| column | type | meaning |
|---|---|---|
| baseline_rate | decimal | no-email purchase rate |
| lift_points | decimal | lift we want to catch |
| power_target | decimal | 0.8 or 0.9 |
| alpha | decimal | 0.05 |
| n_per_group | whole number | people per group, rounded up |
| total_people | whole number | both groups |

### power_checks.csv
Step 5 power checked three ways; long format, one row per check x source.
| column | type | meaning |
|---|---|---|
| check_id | text | P01... |
| case | text | n for 80% power, or fixed n |
| baseline_rate | decimal | no-email purchase rate |
| lift_points | decimal | true lift in the check |
| n_per_group | whole number | people per group |
| exaggeration_ratio | decimal | average significant estimate / true lift |
| seed | whole number | simulation seed |
| power_source | text | formula, statsmodels, simulated |
| power | decimal | share of experiments that detect the lift |
| sim_low | decimal | simulation 95% band, low (simulated rows only) |
| sim_high | decimal | band, high |
