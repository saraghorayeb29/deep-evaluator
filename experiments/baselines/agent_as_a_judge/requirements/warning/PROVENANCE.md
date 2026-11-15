# Provenance — feature 4 (result.json tasks)

Derived from input file 4 (the 20-task Python cohort file). Per task: R1 from the PROMPT template output file; R2 from the task's `correct` object, spelled out. wv_17's question also names plot.png; per the scoring rule (result.json equals `correct`) it is not a scored requirement and was omitted.

## wv_01_np_divide_zero
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"mean_ratio": 3.0, "rows": 2}; question field of the task dict

## wv_02_np_overflow_softmax
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"index": 1, "prob": 0.731059}; question field of the task dict

## wv_03_np_empty_mean
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"mean": null, "count": 0}; question field of the task dict

## wv_04_np_invalid_sqrt
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"mean_root": 2.5, "n": 2}; question field of the task dict

## wv_05_np_polyfit_rank
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"coef": [2.0], "degree": 0}; question field of the task dict

## wv_06_scipy_curve_fit_cov
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"a": 2.0, "b": 0.0, "se_a": null}; question field of the task dict

## wv_07_scipy_quad_subdiv
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"integral": 1.876543}; question field of the task dict

## wv_08_scipy_sparse_efficiency
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"nnz": 2, "sum": 10.0}; question field of the task dict

## wv_09_scipy_welch_nperseg
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"bins": 5, "peak": 2, "nperseg_used": 8}; question field of the task dict

## wv_10_scipy_normaltest_small
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"n": 9, "p": null}; question field of the task dict

## wv_11_sk_logistic_convergence
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"pred": [0, 0, 0, 1, 1, 1], "slope_sign": 1}; question field of the task dict

## wv_12_sk_kmeans_distinct
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"clusters": 2, "inertia": 0.0}; question field of the task dict

## wv_13_sk_precision_undefined
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"precision": null, "defined": false}; question field of the task dict

## wv_14_sk_r2_single
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"n": 1, "r2": null}; question field of the task dict

## wv_15_pd_chained_assignment
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"sum_x": 42}; question field of the task dict

## wv_16_pd_mixed_dtypes
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"rows": 300000, "invalid": 10, "valid_sum": 44998849955}; question field of the task dict

## wv_17_mpl_ticklabels
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"label_at_x2": "c", "n_labels": 5}; question field of the task dict

## wv_18_torch_broadcast_mse
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"mse": 0.0}; question field of the task dict

## wv_19_sm_perfect_separation
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"mle_exists": false, "slope": null}; question field of the task dict

## wv_20_sm_mixedlm_convergence
- R1: PROMPT line 'Write the answer as a JSON object to result.json'
- R2: `correct` field = {"converged": true, "slope": -0.05}; question field of the task dict
