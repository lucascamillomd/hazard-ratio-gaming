# CpGPT repeatability

`cpgpt_repeatability.csv` compares two CpGPT 0.0.13 runs of the `proteins` model on GSE224218 (seeds 42 and 7, `max_input_length` 10000, precision "32" on CPU): per plasma-protein proxy and for the resulting cpgptgrimage3 score, the Pearson correlation and the maximum absolute difference between the runs.

CpGPT 0.0.13's encoder is token-order-invariant; with the 4,689 vocabulary CpGs at or below `max_input_length`, the two-seed check measures floating-point nondeterminism only.
