# Selective prediction of recorded-dose MAP

This evaluation asks whether an event-level uncertainty score can identify more accurate 2–4 h MAP forecasts at a given retained patient weight. Only the administered dosing sequence has observed outcomes. Comparisons between unobserved alternatives are evaluated separately in the paired simulator. No model or selector is fitted here.

## Cohorts and metric

The script reuses the first-hour update study's primary evaluation masks, time-file hashes and archived clinical forecasts from the MIMIC-IV-trained models. A valid row has an eligible early MAP and at least one late target. In MIMIC-IV the observation must have been measured and entered by minute 60, with a consistent, known early dose history. In eICU only measurement timing is available. Every forecaster receives the recorded dose sequence, and only updated forecasters use MAP readings from the first hour. The original forecasts are evaluated on those same eligible events.

| Cohort | Events | Patients | Resampling unit |
| --- | ---: | ---: | --- |
| MIMIC-IV | 8,956 | 1,445 | Patient |
| eICU | 6,741 | 698 | Hospital (49) |

At each horizon the forecast is the arithmetic mean over seeds 1203–1205. The event error is the mean absolute deviation from measured MAP over available targets at 120, 150, 180, 210 and 240 min, in mmHg. Each event receives the reciprocal of its patient's eligible event count. At each requested coverage, retain the lowest-scoring events up to the prescribed fraction of total weight, giving all tied events at the cutoff the same fractional retention. Retain these original weights when averaging errors. Coverage is 50% (primary), 80% or 100% of patient weight. Different rankings can select different patients.

## Predictors and rankings

The full predictor is the frozen ResiWorld clinical head with the minute-60 update (rw_online). Comparators include action-conditioned GRU and task-adapted EHR-WM without updates and with a fixed 0.30 correction, learned level correction or learned level and sensitivity correction. Also reported are the corresponding ResiWorld variants, the full checkpoint with its path update turned off, and last available first-hour MAP. Only the eight external GRU/EHR-WM combinations enter the strongest external comparator search.

At selection time, each ranking uses all five nominal future horizons, even for events with missing late MAP. The target observation mask only enters error calculation and cohort eligibility.

| Selector | Score in ascending order |
| --- | --- |
| total | Average across horizons of the square root of frozen within-path variance plus posterior between-path variance plus cross-seed variance of the updated mixture means |
| between | Average posterior between-path SD, taking the mean of variances across seeds before the square root |
| without_between | Same total uncertainty score after removing between-path variance |
| qwidth | Mean absolute difference between the GRU's original 95th and 5th percentile outputs over seeds and horizons |
| history | SD of the preceding six hours of half-hourly MAP inputs |
| *_err | Average absolute deviation between the available first-hour measurements and the model forecasts interpolated to those measurement times |
| *_seed | Mean across horizons of the population SD across the three seed predictions for that method |

Within-path variance and GRU interval widths retain their original scales after updating the mean. These are ranking scores. The analysis does not assess whether updated forecast intervals have nominal coverage.

## Comparisons

ResiWorld with total uncertainty is the prespecified clinical combination. Standalone predictors can use their own seed dispersion or historical variability. Updated methods can also use their own first-hour deviations. GRU variants can use quantile width. The full ResiWorld method can use its variance-based scores. Cross-method scoring is allowed only in explicitly shared or diagnostic comparisons.

- **strongest_external** compares the primary combination against the external model and standalone rule with lowest observed MAE at the given coverage in the given cohort. **best_own_rules** also allows the full predictor to use its best observed standalone rule.
- **same_cases_full_score** applies ResiWorld's total uncertainty to all predictors and compares against the strongest external forecast on exactly those cases. **same_cases_external_score** applies the winning external rule to both predictors. Additional shared rules use historical variability and GRU width.
- **selector_only** changes the ranking while holding the full ResiWorld forecast fixed. **rw_selector_on_external** changes only the selector for the winning external predictor. **path_only_vs_external** compares path dispersion alone with the best external combination.

The 2,000 paired cluster bootstrap draws use the same cluster counts across all models and recompute coverage cutoffs for each ranking in every draw. Hospital resampling preserves the patient weights within hospitals, with the denominator recomputed for each resample. The percentile intervals condition on frozen forecasts and the named model and score. They do not adjust for selecting an empirical winner or for multiple comparisons. Results on these previously examined panels are exploratory.

## Running and reading the outputs

Run python -B clinical.py mimic on the authorized MIMIC-IV evaluation host and python -B clinical.py eicu in the separate environment with the original eICU targets. Each reads the matching private score array generated by infer.py. The script verifies row alignment and checks all full-coverage MAEs against the previous clinical metrics before writing aggregate CSVs. Individual records and predictions remain private.

The three output tables per cohort are clinical_metrics (all predictor and selector combinations, native marks the permitted standalone rankings), clinical_pairs (all paired gains) and clinical_summary (key comparisons). Positive gain means lower MAE for the first method. In paired tables lo95 and hi95 refer to the gain. shared_weight is the overlap of the two normalized retained-weight distributions, with 1 indicating identical retention. Seed columns use single-seed forecasts scored on the ensemble-selected events.
