# Parkinson's Data and Training Plan

**Status:** Stages A–E implemented and executed locally on UCI 189, UCI 174, and UCI 245 (research and methodological learning only; no clinical or population-level performance claims).

## 1. Acquired data and provenance

The two UCI files were already present in the repository's Git-ignored `data/real_world/` directory. On 27 November 2026, each local file was fetched from its original UCI download URL for a byte-for-byte comparison. Both files matched exactly. No dataset bytes were added to Git.

| Dataset | Local path | Source and license | Verified local SHA-256 | Use in this plan |
|---|---|---|---|---|
| Parkinson's Telemonitoring (UCI 189) | `data/real_world/parkinsons_telemonitoring.csv` | [UCI dataset page and DOI 10.24432/C5ZS3N](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring); CC BY 4.0 | `f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39` | Main learning dataset: repeated speech features and UPDRS measurements over time |
| Parkinsons / Oxford voice detection (UCI 174) | `data/real_world/parkinsons_diagnostic.csv` | [UCI dataset page and DOI 10.24432/C59C74](https://archive.ics.uci.edu/dataset/174/parkinsons); CC BY 4.0 | `a36116c2deac07895b79ce97a2f99a1b3720ac4892995ff5c3b9ccb397ed2bc5` | Separate classification exercise only; it is not a progression cohort |
| Daphnet Freezing of Gait (UCI 245) | `data/real_world/daphnet_freezing_of_gait.zip` | [UCI dataset page and DOI 10.24432/C56K78](https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait); CC BY 4.0 | `27c6173b3acee75a69284903756b9011a00766c1bbb743c37fc884c5dbc39399` | Separate wearable-sensor learning exercise for detecting freeze/no-freeze segments; not progression |

The UCI repository states that all three datasets use CC BY 4.0, which requires attribution. The raw files contain participant-linked health measurements. Keep them in ignored local storage, do not commit or upload them to services that have not been approved for this data, and preserve the original files unchanged.

### Data checks already completed

- Telemonitoring file: 5,875 rows, 22 columns, 42 participants, 101–168 records per participant; local file exactly matches the original UCI download.
- Diagnostic file: 195 rows, 24 columns; local file exactly matches the original UCI download. **Pause its modeling:** UCI's description says 31 people, while a first parse of the raw recording names yields 32 distinct `Sxx` tokens. Confirm the correct participant key against the accompanying source documentation before making folds or reporting results.
- Daphnet archive: downloaded from UCI on 27 November 2026; ZIP integrity check passed; 21,443,961 bytes, 34 archive entries, including 17 `.txt` files. UCI describes it as time-series classification of freezing-of-gait annotations from leg/hip acceleration sensors; it is licensed CC BY 4.0.
- All three dataset files are ignored by `.gitignore` under `/data/`.

## 2. Research question and target definition

Keep the UCI work research and learning only. It is not PPMI validation, clinical evidence, or a basis for clinical use. UCI Telemonitoring is a small speech-monitoring cohort; it cannot replace PPMI's clinical, imaging, and biomarker breadth.

For the main progression exercise, define the question as:

> Can speech features collected at a prespecified index period predict a participant's later change in motor UPDRS over a fixed follow-up window?

Before training, inspect the study documentation and time distribution, then freeze the index period, follow-up window, allowable measurements, minimum follow-up, and outcome calculation. Use a fixed window supported by the observed visits; do not select the window based on model results. A practical initial design is an early speech-feature window followed by a later motor-UPDRS assessment, with one outcome per participant.

Do not use same-visit motor UPDRS to create a progression label and then describe the model as forecasting future progression. The current loader in `src/aimedres/data/open_datasets.py` calculates `delta_motor_progression` from each row's motor score relative to that participant's earliest score. The existing training function in `scripts/train_real_world_datasets.py` then predicts this same-visit milestone. That can support a contemporaneous milestone classification exercise, but it does not establish a future prediction task. Revise the protocol and target construction before using either path for a progression claim.

## 3. Training and learning sequence

### Stage A — Reproducible data audit

1. Record source URL, DOI, license, download date, file size, hash, parser version, and code commit in the run manifest.
2. Read the UCI variable documentation; verify schema, missingness, valid ranges, repeated visits, participant counts, follow-up length, and score distributions.
3. Resolve the diagnostic dataset's participant-count discrepancy before using it. Keep the diagnostic data separate from Telemonitoring; do not pool them or assume their cohorts are independent.
4. Produce only descriptive summaries at this stage. Do not tune or compare models during data review.

### Stage B — Learn the safe modeling workflow on Telemonitoring

1. Build a participant-level table for the future-progression question, with one prespecified predictor window and one later outcome per participant. Exclude motor/total UPDRS and all later/future information from predictors. Exclude follow-up time as a feature if it would reveal the outcome window or amount of observation.
2. Start with a no-skill mean/median baseline, then a regularized linear model. Treat tree models as secondary learning comparisons because only 42 participants are available.
3. Hold out whole participants in every validation split. Keep all repeated visits from a person together. Fit imputation, scaling, feature selection, and tuning strictly inside each training fold.
4. Report continuous-outcome MAE and RMSE, with R-squared as a secondary descriptive metric. If a binary worsening endpoint is later justified and has enough participants in each class, report AUROC, AUPRC, Brier score, and calibration. Use participant-level uncertainty estimates, not row-level bootstrap resampling.
5. Given the small cohort, use the results to learn about data handling and validation. Do not claim that a score estimates expected performance in a broader population.

### Stage C — Separate diagnostic-classification exercise

After resolving the participant key, use UCI 174 only as a small exercise in participant-level classification. Derive groups from the documented subject identifier, keep repeated recordings of each person in one fold, and compare a simple regularized baseline with a no-skill baseline. Do not treat its diagnosis classification task as progression prediction or as external validation of the Telemonitoring model.

### Stage D — Optional wearable event-detection exercise

Use Daphnet as a separate learning track for detecting annotated freezing-of-gait segments from acceleration signals. Split by participant or recording group before windowing; neighboring signal windows from one person must not appear in both training and validation. Compare a simple signal-feature baseline with a more complex model only after the split and event metric are fixed. This small dataset supports method practice, not claims about reliable real-world detection or future disease progression.

### Stage E — Reproducible reporting

For every run, save the frozen protocol, dataset DOI and hash, selected participants and exclusions, target-construction rules, fold assignments, random seeds, software environment, code commit, per-fold predictions, and metric definitions. Keep raw data and row-level predictions local and ignored. Any public report should contain only permitted, non-identifying summaries and the required UCI attribution.

## 4. Later cohort access

AMP PD, Fox Insight, PPMI, and PDBP may offer closer clinical or larger-cohort fits, but access requires account review and/or data-use terms. This task did not accept terms or request access on the user's behalf. If moving to one of those cohorts, the user will need to complete the relevant account, application, and agreement steps and confirm the allowed storage and analysis environment before any transfer or training.

## 5. Go/no-go gates before training

Training for the progression question can begin only after the follow-up protocol and participant-level target are frozen, source documentation is reviewed, and the leakage-safe implementation matches that protocol. Training the diagnostic dataset can begin only after its participant ID discrepancy is resolved. Neither dataset authorizes clinical use or deployment.

## 6. Access routes for an independent individual

Being a private citizen does not exclude you from every useful source. These routes have different access requirements and research value:

| Route | Fit | Individual access and limits |
|---|---|---|
| UCI Parkinson's Telemonitoring (already local) | Closest immediate learning dataset for longitudinal voice and motor-UPDRS measurements | Open UCI download, CC BY 4.0; cite the source. The cohort is only 42 people, so it supports careful learning and exploratory analysis, not broad validation. |
| [mPower public research dataset](https://www.synapse.org/Synapse:syn4993293/wiki/247859) | Smartphone voice, tapping, gait and symptom measures collected longitudinally; a useful remote-monitoring research dataset | The study's consent materials explicitly allow qualified private citizens, including people outside the US. Access requires Synapse registration, profile validation/certification steps, an intended-use statement and agreement to the dataset conditions. This is a governed request, not an institution-only route; access is not automatic. |
| [AMP Parkinson's Progression Prediction on Kaggle](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction) | Closest listed task to forecasting later MDS-UPDRS values from longitudinal clinical and protein/peptide measurements | The competition is closed. Kaggle currently labels the data “Subject to Competition Rules”; use requires a Kaggle account and acceptance of the applicable terms. Confirm the logged-in data page and rules before downloading or reusing it outside the competition. |
| [Parkinson's Freezing of Gait on Kaggle](https://www.kaggle.com/competitions/tlvmc-parkinsons-freezing-gait-prediction) | Wearable time series for detecting freezing-of-gait events, including home/daily-living recordings; a concrete digital-health task | The competition is closed, but its rules allow individual account holders and state competition, research and commercial use. They also prohibit redistribution to people who have not accepted the rules. This is event detection, not long-horizon disease progression. |
| [WearGait-PD](https://www.synapse.org/Synapse:syn52540892/wiki/623751) | Gait wearables plus clinical measures, including MDS-UPDRS; the FDA also lists a multi-session longitudinal release | The data paper reports CC BY 4.0. Download requires a Synapse account and acceptance of the Synapse pledge and data conditions; the published access steps do not state an institutional-affiliation requirement. It is the most promising open gait/clinical route to investigate after the immediately available UCI data. |
| [Daphnet Freezing of Gait (UCI 245)](https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait) | Small wearable-accelerometer dataset with annotated freeze/no-freeze segments | Open UCI download, CC BY 4.0, no institution identified as a prerequisite. It has only 10 participants and targets freezing events rather than progression. |

Kaggle is a hosting platform, so a Kaggle page's presence alone does not establish provenance or reuse rights. Prefer sponsor-posted competition data or a clearly sourced mirror with a compatible license. Avoid unverified re-uploads that omit the original dataset citation or license; any UCI 174 mirror inherits the participant-key discrepancy identified in the original file and needs reconciliation before use.

**Recommended individual path:** continue learning with the already verified UCI Telemonitoring file; pursue mPower if you are comfortable completing its access review; use WearGait-PD or the TLVMC Kaggle data if you want to study gait/freezing events. Treat Kaggle AMP as a promising progression dataset only after its current download and terms are confirmed in your own account.

---

## 7. Executed Stages A–E Implementation & Honest Summary

The plan above is implemented in `src/aimedres/research/parkinsons/` with frozen YAML protocols under `configs/` and a single CLI runner:

```bash
python scripts/run_uci_parkinsons_study.py --stage all
```

| Stage | Dataset (CC BY 4.0) | Frozen config & module | Validation & anti-leakage controls | Honest learning outcome (research only) |
|---|---|---|---|---|
| **Stage A** | UCI 189, UCI 174, UCI 245 | `uci_telemonitoring.py` (`audit_uci_datasets`) | SHA-256 verification, temporal coverage, schema/range audit, primary-source check of UCI 174 against Little et al. (2009, `PMC3051371` Table 1) | Confirmed `motor_UPDRS` piecewise-linear interpolation and 12 negative `test_time` rows (`#34`, `#42`) in UCI 189; isolated UCI 174 31-vs-32 discrepancy to `S31` (6 rows, `status=1`, absent from Table 1) |
| **Stage B** | UCI 189 Telemonitoring (`10.24432/C5ZS3N`, $n = 42$) | `configs/parkinsons_uci_telemonitoring_stage_b.yml`, `uci_telemonitoring.py` | 1 row/participant; index window `[-5, 30]`d → follow-up `[150, 220]`d; `motor_UPDRS`, `total_UPDRS`, `test_time`, and post-day-30 rows strictly excluded; 5-fold whole-participant CV; 2,000 cluster bootstraps | **Null/negative finding:** no model beats the no-skill mean baseline (`dummy_mean` MAE `4.864` [3.746, 6.156] vs `ridge_cv` MAE `4.851` [3.743, 6.145], $\Delta\text{MAE} = -0.013$ [−0.040, +0.015]; `elastic_net_cv` overfits with MAE `6.277`) |
| **Stage C** | UCI 174 Diagnostic (`10.24432/C59C74`, $n = 31$ primary / $32$ sensitivity) | `configs/parkinsons_uci_diagnostic_stage_c.yml`, `uci_diagnostic.py` | Separate diagnostic task; 4-fold `StratifiedGroupKFold` on `Sxx`; inner group-CV tuning for L2 `C`; 2,000 participant cluster bootstraps | Clear diagnostic signal over `dummy_prior` (`0.484`), with wide small-cohort CIs: participant-aggregated AUROC `0.859` [0.690, 0.985] (primary 31, excl. `S31`) and `0.833` [0.652, 0.971] (sensitivity 32) |
| **Stage D** | UCI 245 Daphnet FoG (`10.24432/C56K78`, $n = 10$, 8,877 windows) | `configs/parkinsons_uci_daphnet_stage_d.yml`, `uci_daphnet.py` | 5-fold participant split **before** windowing (4 s / 2 s step); excludes `label == 0` gaps; time + Bächlin/Moore Freeze Index features; 1,000 participant cluster bootstraps | Detectable FoG signal on unseen subjects: `dummy_prior` AUPRC `0.078` → `logistic_regression_l2` AUPRC `0.299` [0.172, 0.477] (AUROC `0.733`) → `hist_gradient_boosting` AUPRC `0.426` [0.334, 0.551] (AUROC `0.847`, Brier `0.071`) |

**Attributions (CC BY 4.0):**
- UCI 189: Tsanas A, Little MA, McSharry PE, Ramig LO (2010), *IEEE Trans Biomed Eng*, 57(4):884–893.
- UCI 174: Little MA, McSharry PE, Hunter EJ, Spielman J, Ramig LO (2009), *IEEE Trans Biomed Eng*, 56(4):1015–1022.
- UCI 245: Bächlin M, Plotnik M, Roggen D, Maidan I, Hausdorff JM, Giladi N, Tröster G (2010), *IEEE Trans Inf Technol Biomed*, 14(2):436–446.

All raw datasets (`data/`) and run outputs, manifests, and per-fold predictions (`results/`) remain local and Git-ignored. Automated anti-leakage regression tests live in `tests/unit/test_uci_parkinsons_stage_{b,c,d}.py`.
