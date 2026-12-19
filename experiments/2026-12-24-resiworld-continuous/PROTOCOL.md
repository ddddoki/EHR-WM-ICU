# Continuous effective drug-response timescales

Analysis locked before subgroup or test scoring. This is a controlled readout experiment on reused clinical splits. The frozen patient-state encoder and dose schedules come from the existing workflow. These are new experimental heads, not a change to the released ResiWorld model.

## Training and selection

After the first 60 minutes, use the same actual observations and action prefix for all continuations. Use 17,469 MIMIC-IV events for fitting the response and pressure calibrator, and 313 events from separate patients for epoch and scale selection. No fine-tuning in eICU. Paired seeds 1203, 1204, 1205. Freeze each best epoch by development patient-weighted MAE under held continuation. Within each family select one set of fixed timescales by the average development MAE across seeds. Fit all four singletons and six pairs. Never select on subgroup or test outcomes. Predeclare F vs C and vs selected B for the continuous-distribution hypothesis. D vs B and E vs C test movement of a fixed count. Compare A, B, C to isolate the number of fixed timescales. Inspect original final model H, best previously seen matched calibration SC, routine calibration, original online forecaster, clinical equal-slot ablations, updated GRU and EHR-WM adaptation as references.

| Arm | Effective drug-response time in minutes |
|---|---|
| A | One fixed candidate selected from direct, 10, 45, 90 |
| B | Two different candidates selected from the same set |
| C | All four fixed candidates |
| D | Two patient-dependent ordered time constants |
| E | Four patient-dependent ordered time constants |
| F | Patient-dependent logit-normal prior on 0 to 90 minutes, four-node Gaussian quadrature, evidence reweighting |

Use the same network shape, optimizer, order, data, loss, epoch budget and historical fit. One and two timescales are repeated to fill four slots. Repeated nodes are tied and do not add distinct predictions. For all arms, at each drug timescale marginalize over four patient adjustment constants and three feedback strengths using the pressure history. Precompute the conditional responses and fitting statistics with a 5-minute integrator on a 2.5-minute grid in the drug time constant. Use differentiable linear interpolation between nodes, not nearest-neighbor assignment. Check reproduction at original nodes and interpolation in training data. Compare a patient-specific clinical model, not a fit on synthetic outcomes.

The common pressure term and its calibration use only the history and first hour. Supervise the maintenance forecast with available MAP at 2, 2.5, 3, 3.5 and 4 hours. As a separate auxiliary training signal, also supervise the forecast under the single recorded suffix. The recorded suffix may enter the action response only, never the state, time constants, mixture weights, history fit, pressure reference, or development criterion. No separation reward. Neither the factual loss nor the model's predictions constitute causal validation.

## Endpoints

1. Mean absolute error (mmHg), average over available horizons, then events and patients, first averaging forecasts over seeds. Use 8,956 MIMIC-IV and 6,741 eICU events, including subsequent treatment changes. Hold the two post-hour inputs at the second bin for the primary analysis. Report 5,000 paired patient (MIMIC-IV) or hospital (eICU) bootstrap intervals. Include high historical repeatability from the earlier study and equal-hospital differences plus leave-one-hospital-out sensitivity. Recorded suffix analysis is retrospective.
2. Among nonzero NE doses at the landmark compare stopping and tapering with holding. Per event and horizon, compute the posterior weighted SD across distinct-path responses to that schedule difference, plus max-minus-min, time constants, mass concentration, and mixture amplitude. Summarize seeds separately from within-model differences. Include an early 2 h summary. Report whether widening survives probability weighting, whether the mixture response changes and whether this improves factual MAE. A wider spread alone is not success.
3. A clear joint improvement requires positive paired lower bounds against both C and B in both cohorts, plus compatible signs over seeds. Separately require wins over the frozen historical comparators before claiming best performance. This is exploratory, conditional on the fitted models, without multiplicity correction. No unseen alternative outcome is observed. No eICU tuning or model replacement.
