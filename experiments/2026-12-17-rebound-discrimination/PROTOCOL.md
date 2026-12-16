# Rebound classification after vasopressor reduction

Primary population and label: reuse frozen MIMIC-IV splits, a drop of at least 5 mmHg at the 75-minute landmark, then measured mean MAP at 2–4 h at least halfway from the early average to the pre-action value. No later MAP means unknown, never negative. Keep patient weighting. The clean sensitivity subset ends at the last included MAP without a further recorded intervention. It is defined retrospectively.

Primary contrast: full signed dynamics + two outcome paths + discrete first-return loss versus the archived landmark-updated ResiWorld classifier. Primary metric patient-weighted AUROC, secondary AP, Brier, predicted minus observed probability, and early reintervention and clean subgroups. Paired 95% bootstrap intervals resample entire patients. Report all ablations and three seeds, no choice on reserved scores. The previously inspected reserved cohort is internal exploration.

Use the development out-of-fold 75-min ResiWorld logit as a fixed offset. Compare a classification residual, signed dynamics, signed + two outcome-conditioned trajectory branches, and both branches with discrete first-observed-crossing supervision. Include a time-only auxiliary ablation. Score a 75-minute history head and common-feature readouts for GRU, EHR-WM and ResiWorld, with all backbones frozen. Recheck last round's unupdated scores separately. All predictions use data through 75 min only; future measurements and repeated actions can define labels or analysis strata only.

Time targets use nominal 2, 2.5, 3, 3.5, 4 h bins. Supervise only observed bins up to and including first observed half-return. Unobserved bins and times after last measurement are masked. The hazard refers to observed crossing and is distinct from the mean-based primary endpoint. The final 4 h bin may contain a sample up to 4.25 h. These are observational outcomes under subsequent care.

Select epoch by development fold 2 AUROC, then refit for that many epochs on all development drops. Three common seeds, same ordering and optimizer. No refitting to reserved patients.
