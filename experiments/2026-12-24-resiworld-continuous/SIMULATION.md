## Frozen schedule transfer check

Before opening the clinical test results, add a comparison using the same frozen clinical heads, with no simulation fitting or reselection. Replay the archived simulator (seed 661931), using all 7,842 on-NE histories from 1,345 patients. Rebuild the MAP inputs and re-encode each history. Evaluate three pairwise contrasts of maintenance, tapering and cessation at five horizons in each of the following environments. Retain the same dose histories across environments.

- Stable dynamics from the original discrete distribution
- Independent reassignment of dynamics at the index
- Gradual drift toward the post-index dynamics
- Stable dynamics from the shifted distribution, which changes both rates and gain

Use equal patient weights, ensemble forecasts before scoring, and 5,000 paired patient resamples. Compare the old single, double and four-scale analytical fits, updated neural baselines and original ResiWorld contrasts. The old H reference uses the original online contrast because its common additive correction cancels. This is an exploratory conditional comparison. The shifted environment does not isolate grid mismatch. It is not an external validation cohort.
