# Frozen clinical models under three simulated dose continuations

This analysis asks whether models fitted on recorded MIMIC-IV outcomes recover known differences between dosing schedules without any simulator-specific fitting. It uses the previously defined feedback equations and gain scale of the online bridge. No clinical outcome, model prediction, checkpoint, or error metric is an input to the generator.

## Common data and actions

Use the designated held-out MIMIC-IV rows with an aligned first-hour prefix, at least one MAP available by minute 60, and positive second-bin norepinephrine (NE). The latter condition gives distinct continuation policies. Keep the real history and the first two 30-minute dose bins. Retain the times and availability masks of the early measurements. Replace their values with simulated measurements. Keep all eligible rows in the same order for all models and seeds. Each simulated origin is shared across the three continuations.

At minute 60 define the starting NE rate as the mean rate over minutes 30–60. Freeze the co-pressor input at its second-bin value in all continuations. The simulator models NE alone. The held co-pressor is a common input to the clinical forecasters. No recorded subsequent titration enters any continuation.

| Plan index | Plan | 60–120 min | 120–180 min | 180–240 min |
| --- | --- | ---: | ---: | ---: |
| 0 | Hold | 1 | 1 | 1 |
| 1 | Taper | 2/3 | 1/3 | 0 |
| 2 | Stop | 0 | 0 | 0 |

Entries are fractions of the untransformed second-bin rate. All three branches inherit the same drug, pressure, and compensation states at minute 60. Score each pair on the same clean MAP targets at 120, 150, 180, 210 and 240 minutes from titration. A difference in standardized MAP is multiplied by 15 to express the contrast in mmHg.

## Data generating law

At minute zero use the last pre-origin MAP as the equilibrium level and initialize the deviations $d=y=c=0$. For NE rate $r$, set $q(r)=\log(1+\operatorname{clip}(r,0,15))$ in model dose units and $u(t)=5.207179[q(r(t))-q(r_{\mathrm{pre}})]/15$. Integrate

$$
\dot d=(u-d)/\rho,\qquad
\dot y=(g d-y+c)/\tau,\qquad
\dot c=(k\max(-y,0)-c)/D .
$$

Pressure is the equilibrium value plus $15y$ mmHg. These constants reproduce a prior stress-test design and do not estimate a patient's actual physiology. No ResiWorld path weights or learned adjustments are used. With NumPy generator seed 121889, independently draw one parameter set per origin, uniformly over each listed set, and reuse it across models and all continuations.

- $(\rho,\tau)$ in minutes from $(10,45),(45,10),(90,15),(15,90)$
- $g$ from $0.65,0.85,1.15,1.35$
- $k$ from $3.4,4.6$ when feedback is enabled and zero otherwise
- $D$ from $76.5,103.5$ minutes

The recorded history determines the starting level and dose, time grid, missingness and fluctuation scale. The random hidden kinetic parameters have no designed link to the prior clinical history. Consequently, the generator tests transfer to specified dynamics with limited information about individual parameters. It does not test whether replay can recover a stable mechanism deliberately encoded into that history.

Interpolate the simulated first-hour MAP at the actual measurement times from adjacent one-minute integration endpoints. Add the same independent standard-normal draws across scenarios multiplied by the origin's pre-origin fluctuation scale from the frozen online protocol. This scale includes physiologic variation. Preserve missing entries. Give every predictor identical early measurements. Keep late targets noise-free, so paired differences measure response to the specified actions.

## Paired scenarios

| Scenario | Feedback | Gain multiplier | Observation noise multiplier |
| --- | --- | ---: | ---: |
| linear | Off | 1 | 1 |
| feedback | On | 1 | 1 |
| feedback_half | On | 0.5 | 1 |
| feedback_double | On | 2 | 1 |
| feedback_clean | On | 1 | 0 |

The first two scenarios are primary. The remaining scenarios test sensitivity to the assumed effect size and first-hour fluctuations. For any positive multiplier of gain, the pressure and compensation deviations scale exactly by that multiplier because the feedback nonlinearity is positively homogeneous. Multipliers affect both early responses and late labels. The clean scenario removes only the added first-hour noise, leaving observation times and input masks unchanged.

## Verification and interpretation

Run `python -B truth.py` for synthetic self-checks only. The code uses one-minute fourth-order Runge–Kutta integration in double precision. Checks cover comparison to a half-minute grid, exchange invariance in the linear case, symmetry breaking in a feedback case, gain scaling against direct reintegration, early masking and invariance to deleting the recorded post-60-minute doses.

Compare all frozen models against a zero-contrast control, especially when the true effect is small. Report errors for each comparison as well as the combined result. At reduced coverage, selecting low-contrast examples can itself lower absolute error. A selector using only the predicted contrast magnitude helps distinguish this behavior from information specific to pathway disagreement. A favorable result under these laws is evidence about conditional transfer under a known simulator. It does not identify the true counterfactual response of a particular ICU patient.

## Scoring

For each event form three ordered contrasts at each of five horizons. Average across frozen seeds first. Each patient's total weight before selection is one. Within every pair and horizon, choose the lowest scores up to exact coverage with fractional ties. For the additional rate-stratified test, repeat within intervals with boundaries 0.5, 1, 2 and 4 in stored dose units (0.05, 0.10, 0.20 and 0.40 micrograms/kg/min). The contrast variance uses the posterior-weighted dispersion of differences between corresponding pathways. It differs from the sum of the two marginal variances. The latter includes within-path, across-path and across-seed terms.

Patient-level influence values average the selected losses divided by coverage. For estimated cutoffs we subtract a local boundary loss times the excess retained weight divided by coverage. We estimate that boundary loss using a narrow weighted neighborhood or all boundary ties. Paired 95% normal intervals use the resulting patient-level differences. No uncertainty from repeat fitting is included.

An additional structural reference uses the population gain from the clinical replay step, a physiological time constant of 30 min and a uniform average over the direct, 10-, 45- and 90-min drug kernels. This reference shares the simulator's nominal gain scale. It is reported separately in population_check.csv. GRU and EHR-WM level-only updates cancel in every paired contrast because the history and first-hour innovations are shared.
