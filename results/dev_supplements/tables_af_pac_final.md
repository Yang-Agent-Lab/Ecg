# AF disease-adapted and PAC workpoints

Non-target V reuses existing Stage 2 checkpoints and calibration; this is not full-pipeline patient-level out-of-fold.

## Disease-adapted metrics

### pooled_3main (n=1556, patient groups=1484)

| Arm | Disease | AP | F1@τV | Rec@Sp95 | AUROC | Brier |
|---|---|---:|---:|---:|---:|---:|
| dual_no_riem_sham | PVC | 0.789441 | 0.765714 | 0.900000 | 0.926656 | 0.021816 |
| dual_no_riem_sham | PAC | 0.439272 | 0.565217 | 0.901639 | 0.892834 | 0.027021 |
| dual_no_riem_sham | AF | 0.959380 | 0.918033 | 0.977169 | 0.992903 | 0.018168 |
| dual_no_riem_sham | RBBB | 0.712337 | 0.712418 | 0.834437 | 0.823224 | 0.041750 |
| dual_no_riem_sham | Macro AP | 0.725107 | — | — | — | — |
| unified_strong_base_disagree_arb | PVC | 0.806529 | 0.770950 | 0.911111 | 0.933811 | 0.021135 |
| unified_strong_base_disagree_arb | PAC | 0.451297 | 0.484848 | 0.885246 | 0.901256 | 0.026674 |
| unified_strong_base_disagree_arb | AF | 0.955094 | 0.915888 | 0.972603 | 0.991677 | 0.019489 |
| unified_strong_base_disagree_arb | RBBB | 0.747705 | 0.717608 | 0.834437 | 0.842903 | 0.039563 |
| unified_strong_base_disagree_arb | Macro AP | 0.740156 | — | — | — | — |
| unified_euc_matched | PVC | 0.799374 | 0.759777 | 0.911111 | 0.932196 | 0.021520 |
| unified_euc_matched | PAC | 0.443247 | 0.544000 | 0.885246 | 0.902034 | 0.026849 |
| unified_euc_matched | AF | 0.954519 | 0.917431 | 0.972603 | 0.991817 | 0.019809 |
| unified_euc_matched | RBBB | 0.748235 | 0.725424 | 0.827815 | 0.842959 | 0.039433 |
| unified_euc_matched | Macro AP | 0.736344 | — | — | — | — |
| unified_disease_adapted_af_global | PVC | 0.806529 | 0.770950 | 0.911111 | 0.933811 | 0.021135 |
| unified_disease_adapted_af_global | PAC | 0.451297 | 0.484848 | 0.885246 | 0.901256 | 0.026674 |
| unified_disease_adapted_af_global | AF | 0.959380 | 0.918033 | 0.977169 | 0.992903 | 0.018168 |
| unified_disease_adapted_af_global | RBBB | 0.747705 | 0.717608 | 0.834437 | 0.842903 | 0.039563 |
| unified_disease_adapted_af_global | Macro AP | 0.741228 | — | — | — | — |

| Comparison | Endpoint | AP difference | 95% CI | two-sided p | valid draws |
|---|---|---:|---|---:|---:|
| unified_disease_adapted_af_global - unified_strong_base_disagree_arb | PVC | 0.000000 | [0.000000, 0.000000] | 1.000000 | 10000 |
| unified_disease_adapted_af_global - unified_strong_base_disagree_arb | PAC | 0.000000 | [0.000000, 0.000000] | 1.000000 | 10000 |
| unified_disease_adapted_af_global - unified_strong_base_disagree_arb | AF | 0.004286 | [0.000525, 0.008798] | 0.024798 | 10000 |
| unified_disease_adapted_af_global - unified_strong_base_disagree_arb | RBBB | 0.000000 | [0.000000, 0.000000] | 1.000000 | 10000 |
| unified_disease_adapted_af_global - unified_strong_base_disagree_arb | macro_AP | 0.001071 | [0.000131, 0.002200] | 0.024798 | 10000 |
| unified_disease_adapted_af_global - dual_no_riem_sham | PVC | 0.017088 | [0.002005, 0.034572] | 0.025397 | 10000 |
| unified_disease_adapted_af_global - dual_no_riem_sham | PAC | 0.012025 | [-0.010189, 0.038859] | 0.309769 | 10000 |
| unified_disease_adapted_af_global - dual_no_riem_sham | AF | 0.000000 | [0.000000, 0.000000] | 1.000000 | 10000 |
| unified_disease_adapted_af_global - dual_no_riem_sham | RBBB | 0.035368 | [0.018486, 0.056186] | 0.000200 | 10000 |
| unified_disease_adapted_af_global - dual_no_riem_sham | macro_AP | 0.016120 | [0.007902, 0.025295] | 0.000200 | 10000 |
| unified_disease_adapted_af_global - unified_euc_matched | PVC | 0.007155 | [0.000120, 0.014855] | 0.046795 | 10000 |
| unified_disease_adapted_af_global - unified_euc_matched | PAC | 0.008049 | [-0.006289, 0.027304] | 0.328967 | 10000 |
| unified_disease_adapted_af_global - unified_euc_matched | AF | 0.004861 | [-0.000132, 0.010673] | 0.059594 | 10000 |
| unified_disease_adapted_af_global - unified_euc_matched | RBBB | -0.000531 | [-0.002409, 0.001146] | 0.520748 | 10000 |
| unified_disease_adapted_af_global - unified_euc_matched | macro_AP | 0.004884 | [0.000403, 0.010335] | 0.030997 | 10000 |

### all_4cohorts (n=1764, patient groups=1686)

| Arm | Disease | AP | F1@τV | Rec@Sp95 | AUROC | Brier |
|---|---|---:|---:|---:|---:|---:|
| dual_no_riem_sham | PVC | 0.719226 | 0.746114 | 0.877551 | 0.917360 | 0.023646 |
| dual_no_riem_sham | PAC | 0.377658 | 0.528302 | 0.861111 | 0.845601 | 0.030373 |
| dual_no_riem_sham | AF | 0.958029 | 0.919037 | 0.978541 | 0.993028 | 0.017234 |
| dual_no_riem_sham | RBBB | 0.712754 | 0.716049 | 0.841772 | 0.845953 | 0.038804 |
| dual_no_riem_sham | Macro AP | 0.691917 | — | — | — | — |
| unified_strong_base_disagree_arb | PVC | 0.728380 | 0.744898 | 0.887755 | 0.928715 | 0.023072 |
| unified_strong_base_disagree_arb | PAC | 0.394774 | 0.442953 | 0.847222 | 0.865211 | 0.030123 |
| unified_strong_base_disagree_arb | AF | 0.951662 | 0.917031 | 0.974249 | 0.991638 | 0.018444 |
| unified_strong_base_disagree_arb | RBBB | 0.740332 | 0.721003 | 0.841772 | 0.862123 | 0.037068 |
| unified_strong_base_disagree_arb | Macro AP | 0.703787 | — | — | — | — |
| unified_euc_matched | PVC | 0.724429 | 0.741117 | 0.887755 | 0.925867 | 0.023356 |
| unified_euc_matched | PAC | 0.387762 | 0.492958 | 0.847222 | 0.865482 | 0.030179 |
| unified_euc_matched | AF | 0.951441 | 0.916488 | 0.974249 | 0.991840 | 0.018748 |
| unified_euc_matched | RBBB | 0.740499 | 0.728435 | 0.835443 | 0.862170 | 0.036958 |
| unified_euc_matched | Macro AP | 0.701033 | — | — | — | — |
| unified_disease_adapted_af_global | PVC | 0.728380 | 0.744898 | 0.887755 | 0.928715 | 0.023072 |
| unified_disease_adapted_af_global | PAC | 0.394774 | 0.442953 | 0.847222 | 0.865211 | 0.030123 |
| unified_disease_adapted_af_global | AF | 0.958029 | 0.919037 | 0.978541 | 0.993028 | 0.017234 |
| unified_disease_adapted_af_global | RBBB | 0.740332 | 0.721003 | 0.841772 | 0.862123 | 0.037068 |
| unified_disease_adapted_af_global | Macro AP | 0.705379 | — | — | — | — |

| Comparison | Endpoint | AP difference | 95% CI | two-sided p | valid draws |
|---|---|---:|---|---:|---:|
| unified_disease_adapted_af_global - unified_strong_base_disagree_arb | PVC | 0.000000 | [0.000000, 0.000000] | 1.000000 | 10000 |
| unified_disease_adapted_af_global - unified_strong_base_disagree_arb | PAC | 0.000000 | [0.000000, 0.000000] | 1.000000 | 10000 |
| unified_disease_adapted_af_global - unified_strong_base_disagree_arb | AF | 0.006367 | [0.001559, 0.012272] | 0.006399 | 10000 |
| unified_disease_adapted_af_global - unified_strong_base_disagree_arb | RBBB | 0.000000 | [0.000000, 0.000000] | 1.000000 | 10000 |
| unified_disease_adapted_af_global - unified_strong_base_disagree_arb | macro_AP | 0.001592 | [0.000390, 0.003068] | 0.006399 | 10000 |
| unified_disease_adapted_af_global - dual_no_riem_sham | PVC | 0.009154 | [-0.010774, 0.028789] | 0.333767 | 10000 |
| unified_disease_adapted_af_global - dual_no_riem_sham | PAC | 0.017116 | [-0.003170, 0.042922] | 0.101590 | 10000 |
| unified_disease_adapted_af_global - dual_no_riem_sham | AF | 0.000000 | [0.000000, 0.000000] | 1.000000 | 10000 |
| unified_disease_adapted_af_global - dual_no_riem_sham | RBBB | 0.027578 | [0.008375, 0.048514] | 0.002000 | 10000 |
| unified_disease_adapted_af_global - dual_no_riem_sham | macro_AP | 0.013462 | [0.004966, 0.022920] | 0.003000 | 10000 |
| unified_disease_adapted_af_global - unified_euc_matched | PVC | 0.003950 | [-0.006774, 0.013009] | 0.366763 | 10000 |
| unified_disease_adapted_af_global - unified_euc_matched | PAC | 0.007012 | [-0.005170, 0.023438] | 0.316168 | 10000 |
| unified_disease_adapted_af_global - unified_euc_matched | AF | 0.006588 | [0.001150, 0.012840] | 0.016998 | 10000 |
| unified_disease_adapted_af_global - unified_euc_matched | RBBB | -0.000167 | [-0.002192, 0.001917] | 0.825317 | 10000 |
| unified_disease_adapted_af_global - unified_euc_matched | macro_AP | 0.004346 | [-0.000090, 0.009253] | 0.053795 | 10000 |

## PAC workpoints

| Population | Arm | Strategy | n | F1 | Precision | Recall | Specificity | TP | FP | FN |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pooled_3main | dual_no_riem_sham | pooled_val_max_f1 | 1556 | 0.565217 | 0.506494 | 0.639344 | 0.974582 | 39 | 38 | 22 |
| pooled_3main | dual_no_riem_sham | source_equal_macro_f1 | 1556 | 0.571429 | 0.506329 | 0.655738 | 0.973913 | 40 | 39 | 21 |
| pooled_3main | dual_no_riem_sham | mean_source_tau | 1556 | 0.548148 | 0.500000 | 0.606557 | 0.975251 | 37 | 37 | 24 |
| pooled_3main | dual_no_riem_sham | fixed_sp95 | 1556 | 0.514019 | 0.359477 | 0.901639 | 0.934448 | 55 | 98 | 6 |
| pooled_3main | dual_no_riem_sham | fixed_sp98 | 1556 | 0.587413 | 0.512195 | 0.688525 | 0.973244 | 42 | 40 | 19 |
| pooled_3main | unified_strong_base_disagree_arb | pooled_val_max_f1 | 1556 | 0.484848 | 0.450704 | 0.524590 | 0.973913 | 32 | 39 | 29 |
| pooled_3main | unified_strong_base_disagree_arb | source_equal_macro_f1 | 1556 | 0.587413 | 0.512195 | 0.688525 | 0.973244 | 42 | 40 | 19 |
| pooled_3main | unified_strong_base_disagree_arb | mean_source_tau | 1556 | 0.533333 | 0.486486 | 0.590164 | 0.974582 | 36 | 38 | 25 |
| pooled_3main | unified_strong_base_disagree_arb | fixed_sp95 | 1556 | 0.511848 | 0.360000 | 0.885246 | 0.935786 | 54 | 96 | 7 |
| pooled_3main | unified_strong_base_disagree_arb | fixed_sp98 | 1556 | 0.600000 | 0.531646 | 0.688525 | 0.975251 | 42 | 37 | 19 |
| chapman_ningbo | dual_no_riem_sham | pooled_val_max_f1 | 579 | 0.705882 | 0.800000 | 0.631579 | 0.994643 | 12 | 3 | 7 |
| chapman_ningbo | dual_no_riem_sham | source_equal_macro_f1 | 579 | 0.705882 | 0.800000 | 0.631579 | 0.994643 | 12 | 3 | 7 |
| chapman_ningbo | dual_no_riem_sham | mean_source_tau | 579 | 0.705882 | 0.800000 | 0.631579 | 0.994643 | 12 | 3 | 7 |
| chapman_ningbo | dual_no_riem_sham | fixed_sp95 | 579 | 0.734694 | 0.600000 | 0.947368 | 0.978571 | 18 | 12 | 1 |
| chapman_ningbo | dual_no_riem_sham | fixed_sp98 | 579 | 0.687500 | 0.846154 | 0.578947 | 0.996429 | 11 | 2 | 8 |
| chapman_ningbo | unified_strong_base_disagree_arb | pooled_val_max_f1 | 579 | 0.685714 | 0.750000 | 0.631579 | 0.992857 | 12 | 4 | 7 |
| chapman_ningbo | unified_strong_base_disagree_arb | source_equal_macro_f1 | 579 | 0.685714 | 0.750000 | 0.631579 | 0.992857 | 12 | 4 | 7 |
| chapman_ningbo | unified_strong_base_disagree_arb | mean_source_tau | 579 | 0.666667 | 0.650000 | 0.684211 | 0.987500 | 13 | 7 | 6 |
| chapman_ningbo | unified_strong_base_disagree_arb | fixed_sp95 | 579 | 0.693878 | 0.566667 | 0.894737 | 0.976786 | 17 | 13 | 2 |
| chapman_ningbo | unified_strong_base_disagree_arb | fixed_sp98 | 579 | 0.685714 | 0.750000 | 0.631579 | 0.992857 | 12 | 4 | 7 |
| cpsc_public | dual_no_riem_sham | pooled_val_max_f1 | 390 | 0.591549 | 0.600000 | 0.583333 | 0.960452 | 21 | 14 | 15 |
| cpsc_public | dual_no_riem_sham | source_equal_macro_f1 | 390 | 0.586667 | 0.564103 | 0.611111 | 0.951977 | 22 | 17 | 14 |
| cpsc_public | dual_no_riem_sham | mean_source_tau | 390 | 0.558824 | 0.593750 | 0.527778 | 0.963277 | 19 | 13 | 17 |
| cpsc_public | dual_no_riem_sham | fixed_sp95 | 390 | 0.500000 | 0.352273 | 0.861111 | 0.838983 | 31 | 57 | 5 |
| cpsc_public | dual_no_riem_sham | fixed_sp98 | 390 | 0.595238 | 0.520833 | 0.694444 | 0.935028 | 25 | 23 | 11 |
| cpsc_public | unified_strong_base_disagree_arb | pooled_val_max_f1 | 390 | 0.474576 | 0.608696 | 0.388889 | 0.974576 | 14 | 9 | 22 |
| cpsc_public | unified_strong_base_disagree_arb | source_equal_macro_f1 | 390 | 0.607595 | 0.558140 | 0.666667 | 0.946328 | 24 | 19 | 12 |
| cpsc_public | unified_strong_base_disagree_arb | mean_source_tau | 390 | 0.531250 | 0.607143 | 0.472222 | 0.968927 | 17 | 11 | 19 |
| cpsc_public | unified_strong_base_disagree_arb | fixed_sp95 | 390 | 0.521008 | 0.373494 | 0.861111 | 0.853107 | 31 | 52 | 5 |
| cpsc_public | unified_strong_base_disagree_arb | fixed_sp98 | 390 | 0.607595 | 0.558140 | 0.666667 | 0.946328 | 24 | 19 | 12 |
| ptb_xl | dual_no_riem_sham | pooled_val_max_f1 | 587 | 0.363636 | 0.222222 | 1.000000 | 0.963855 | 6 | 21 | 0 |
| ptb_xl | dual_no_riem_sham | source_equal_macro_f1 | 587 | 0.387097 | 0.240000 | 1.000000 | 0.967298 | 6 | 19 | 0 |
| ptb_xl | dual_no_riem_sham | mean_source_tau | 587 | 0.363636 | 0.222222 | 1.000000 | 0.963855 | 6 | 21 | 0 |
| ptb_xl | dual_no_riem_sham | fixed_sp95 | 587 | 0.292683 | 0.171429 | 1.000000 | 0.950086 | 6 | 29 | 0 |
| ptb_xl | dual_no_riem_sham | fixed_sp98 | 587 | 0.444444 | 0.285714 | 1.000000 | 0.974182 | 6 | 15 | 0 |
| ptb_xl | unified_strong_base_disagree_arb | pooled_val_max_f1 | 587 | 0.315789 | 0.187500 | 1.000000 | 0.955250 | 6 | 26 | 0 |
| ptb_xl | unified_strong_base_disagree_arb | source_equal_macro_f1 | 587 | 0.413793 | 0.260870 | 1.000000 | 0.970740 | 6 | 17 | 0 |
| ptb_xl | unified_strong_base_disagree_arb | mean_source_tau | 587 | 0.375000 | 0.230769 | 1.000000 | 0.965577 | 6 | 20 | 0 |
| ptb_xl | unified_strong_base_disagree_arb | fixed_sp95 | 587 | 0.279070 | 0.162162 | 1.000000 | 0.946644 | 6 | 31 | 0 |
| ptb_xl | unified_strong_base_disagree_arb | fixed_sp98 | 587 | 0.461538 | 0.300000 | 1.000000 | 0.975904 | 6 | 14 | 0 |
