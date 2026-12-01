# Batch C results

| Cohort | Arm | Ensemble AP | Mean seed AP | AUROC | Brier | F1 at validation threshold | Recall at validation Sp95 | EqTP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ptb_xl | mt4_s2_global_only | 0.839303 | 0.828262 | 0.986264 | 0.015841 | 0.764706 | 0.964286 | 27 |
| ptb_xl | mt4_s2_riem40_s20 | 0.847245 | 0.841531 | 0.988883 | 0.015147 | 0.838710 | 0.964286 | 27 |
| ptb_xl | mt4_s2_euc40_s20 | 0.840199 | 0.827792 | 0.985369 | 0.015657 | 0.825397 | 0.964286 | 27 |
| ptb_xl | crossband_intra_only | 0.854400 | 0.840637 | 0.988947 | 0.014920 | 0.800000 | 0.964286 | 27 |
| ptb_xl | crossband_euc_raw | 0.847506 | 0.834646 | 0.987861 | 0.015224 | 0.787879 | 0.964286 | 27 |
| ptb_xl | crossband_euc_whitened | 0.845428 | 0.838242 | 0.988308 | 0.014949 | 0.812500 | 0.964286 | 27 |
| ptb_xl | crossband_spd_le | 0.851909 | 0.841184 | 0.988244 | 0.014963 | 0.787879 | 0.964286 | 27 |
| ptb_xl | crossband_spd_airm | 0.850085 | 0.842590 | 0.988372 | 0.014934 | 0.812500 | 0.964286 | 27 |
| ptb_xl | geodesic_inflection_shuffled | 0.845171 | 0.840687 | 0.987222 | 0.015258 | 0.812500 | 0.964286 | 27 |
| ptb_xl | geodesic_inflection_euc_line | 0.849505 | 0.839388 | 0.987286 | 0.014855 | 0.812500 | 0.964286 | 27 |
| ptb_xl | geodesic_inflection_airm | 0.846886 | 0.840091 | 0.987925 | 0.014937 | 0.812500 | 0.964286 | 27 |
| ptb_xl | combo_riem40_crossband_inflection | 0.851270 | 0.840550 | 0.987925 | 0.014604 | 0.852459 | 0.964286 | 27 |
| chapman_ningbo | mt4_s2_global_only | 0.805845 | 0.793848 | 0.970785 | 0.014546 | 0.723404 | 0.863636 | 19 |
| chapman_ningbo | mt4_s2_riem40_s20 | 0.836945 | 0.816472 | 0.983516 | 0.014079 | 0.714286 | 0.909091 | 20 |
| chapman_ningbo | mt4_s2_euc40_s20 | 0.840965 | 0.818480 | 0.984740 | 0.013845 | 0.723404 | 0.909091 | 20 |
| chapman_ningbo | crossband_intra_only | 0.824336 | 0.812287 | 0.981149 | 0.014041 | 0.681818 | 0.863636 | 19 |
| chapman_ningbo | crossband_euc_raw | 0.824467 | 0.813962 | 0.978946 | 0.013937 | 0.681818 | 0.863636 | 19 |
| chapman_ningbo | crossband_euc_whitened | 0.819188 | 0.807658 | 0.978293 | 0.014093 | 0.681818 | 0.863636 | 19 |
| chapman_ningbo | crossband_spd_le | 0.811725 | 0.801236 | 0.972988 | 0.014231 | 0.681818 | 0.863636 | 19 |
| chapman_ningbo | crossband_spd_airm | 0.822536 | 0.809013 | 0.979762 | 0.014078 | 0.711111 | 0.863636 | 19 |
| chapman_ningbo | geodesic_inflection_shuffled | 0.826946 | 0.810114 | 0.984740 | 0.014464 | 0.666667 | 0.863636 | 20 |
| chapman_ningbo | geodesic_inflection_euc_line | 0.838385 | 0.812755 | 0.986617 | 0.014353 | 0.666667 | 0.909091 | 20 |
| chapman_ningbo | geodesic_inflection_airm | 0.834295 | 0.810593 | 0.987106 | 0.014507 | 0.731707 | 0.909091 | 20 |
| chapman_ningbo | combo_riem40_crossband_inflection | 0.836553 | 0.813508 | 0.985719 | 0.014347 | 0.682927 | 0.909091 | 20 |
| cpsc_public | mt4_s2_global_only | 0.764514 | 0.762502 | 0.897357 | 0.043059 | 0.736842 | 0.800000 | 32 |
| cpsc_public | mt4_s2_riem40_s20 | 0.776211 | 0.776346 | 0.907000 | 0.042193 | 0.746667 | 0.875000 | 35 |
| cpsc_public | mt4_s2_euc40_s20 | 0.773472 | 0.774138 | 0.911071 | 0.041709 | 0.763158 | 0.875000 | 35 |
| cpsc_public | crossband_intra_only | 0.776519 | 0.785237 | 0.898714 | 0.040739 | 0.750000 | 0.850000 | 35 |
| cpsc_public | crossband_euc_raw | 0.777010 | 0.777979 | 0.891357 | 0.042187 | 0.763158 | 0.800000 | 32 |
| cpsc_public | crossband_euc_whitened | 0.782784 | 0.783624 | 0.894857 | 0.041183 | 0.750000 | 0.850000 | 34 |
| cpsc_public | crossband_spd_le | 0.778636 | 0.783328 | 0.896714 | 0.041184 | 0.750000 | 0.850000 | 35 |
| cpsc_public | crossband_spd_airm | 0.779198 | 0.783424 | 0.896929 | 0.041081 | 0.750000 | 0.850000 | 35 |
| cpsc_public | geodesic_inflection_shuffled | 0.771343 | 0.767365 | 0.893857 | 0.041485 | 0.676056 | 0.850000 | 34 |
| cpsc_public | geodesic_inflection_euc_line | 0.762478 | 0.764024 | 0.888571 | 0.041912 | 0.734177 | 0.850000 | 34 |
| cpsc_public | geodesic_inflection_airm | 0.760615 | 0.763785 | 0.887071 | 0.042401 | 0.725000 | 0.850000 | 35 |
| cpsc_public | combo_riem40_crossband_inflection | 0.771104 | 0.765885 | 0.885143 | 0.042141 | 0.753247 | 0.875000 | 35 |
| cpsc_supplemental | mt4_s2_global_only | 0.311344 | 0.318042 | 0.925000 | 0.039465 | 0.400000 | 0.625000 | 5 |
| cpsc_supplemental | mt4_s2_riem40_s20 | 0.341499 | 0.367853 | 0.949375 | 0.038594 | 0.400000 | 0.750000 | 5 |
| cpsc_supplemental | mt4_s2_euc40_s20 | 0.345676 | 0.358478 | 0.948750 | 0.037864 | 0.400000 | 0.625000 | 5 |
| cpsc_supplemental | crossband_intra_only | 0.354423 | 0.353142 | 0.951250 | 0.038747 | 0.375000 | 0.625000 | 5 |
| cpsc_supplemental | crossband_euc_raw | 0.337974 | 0.349833 | 0.947500 | 0.038581 | 0.400000 | 0.625000 | 5 |
| cpsc_supplemental | crossband_euc_whitened | 0.350539 | 0.351889 | 0.949375 | 0.038709 | 0.375000 | 0.625000 | 5 |
| cpsc_supplemental | crossband_spd_le | 0.360932 | 0.357508 | 0.950000 | 0.038793 | 0.375000 | 0.625000 | 5 |
| cpsc_supplemental | crossband_spd_airm | 0.352247 | 0.355007 | 0.950625 | 0.038608 | 0.375000 | 0.625000 | 5 |
| cpsc_supplemental | geodesic_inflection_shuffled | 0.311295 | 0.326086 | 0.937500 | 0.039599 | 0.400000 | 0.625000 | 5 |
| cpsc_supplemental | geodesic_inflection_euc_line | 0.357932 | 0.369579 | 0.953750 | 0.038208 | 0.400000 | 0.750000 | 5 |
| cpsc_supplemental | geodesic_inflection_airm | 0.347108 | 0.364012 | 0.951250 | 0.038821 | 0.400000 | 0.625000 | 5 |
| cpsc_supplemental | combo_riem40_crossband_inflection | 0.377273 | 0.391423 | 0.961250 | 0.038143 | 0.400000 | 0.750000 | 6 |
| pooled_3main | mt4_s2_global_only | 0.777983 | 0.765699 | 0.928377 | 0.022181 | 0.743455 | 0.866667 | 79 |
| pooled_3main | mt4_s2_riem40_s20 | 0.800762 | 0.785902 | 0.937244 | 0.021529 | 0.770950 | 0.911111 | 81 |
| pooled_3main | mt4_s2_euc40_s20 | 0.797575 | 0.784018 | 0.936949 | 0.021513 | 0.774194 | 0.911111 | 81 |
| pooled_3main | crossband_intra_only | 0.804333 | 0.791203 | 0.935577 | 0.021064 | 0.751323 | 0.888889 | 79 |
| pooled_3main | crossband_euc_raw | 0.797016 | 0.785947 | 0.930908 | 0.021503 | 0.752688 | 0.866667 | 79 |
| pooled_3main | crossband_euc_whitened | 0.800134 | 0.788278 | 0.933849 | 0.021206 | 0.755319 | 0.888889 | 79 |
| pooled_3main | crossband_spd_le | 0.795356 | 0.786078 | 0.933379 | 0.021263 | 0.747368 | 0.888889 | 78 |
| pooled_3main | crossband_spd_airm | 0.799719 | 0.789002 | 0.934819 | 0.021169 | 0.761905 | 0.888889 | 79 |
| pooled_3main | geodesic_inflection_shuffled | 0.788246 | 0.777226 | 0.933811 | 0.021536 | 0.722222 | 0.888889 | 82 |
| pooled_3main | geodesic_inflection_euc_line | 0.790113 | 0.779987 | 0.934690 | 0.021450 | 0.744681 | 0.900000 | 81 |
| pooled_3main | geodesic_inflection_airm | 0.791245 | 0.779151 | 0.934925 | 0.021661 | 0.756757 | 0.900000 | 79 |
| pooled_3main | combo_riem40_crossband_inflection | 0.800556 | 0.785876 | 0.934948 | 0.021410 | 0.770950 | 0.911111 | 81 |

Bootstrap contrasts and subgroup results: see accompanying JSON.
Isolated PVC: unknown; verified beat-level annotations unavailable.
