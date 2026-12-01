# Batch H

| Arm | PVC AP | PAC AP | AF AP | RBBB AP | Macro AP |
|---|---:|---:|---:|---:|---:|
| dual_no_riem_sham | 0.789441 | 0.439272 | 0.959380 | 0.712337 | 0.725107 |
| arb_wave_disagree_only | 0.793679 | 0.423788 | 0.958821 | 0.746671 | 0.730740 |
| unified_strong_base_disagree_arb | 0.806529 | 0.451297 | 0.955094 | 0.747705 | 0.740156 |
| unified_euc_matched | 0.799374 | 0.443247 | 0.954519 | 0.748235 | 0.736344 |
| unified_riem_shuffled | 0.800131 | 0.445714 | 0.956137 | 0.747958 | 0.737485 |

| Arm | Disease | Rec@Sp95 | F1@tau V | Brier |
|---|---|---:|---:|---:|
| dual_no_riem_sham | PVC | 0.900000 | 0.765714 | 0.021816 |
| dual_no_riem_sham | PAC | 0.901639 | 0.565217 | 0.027021 |
| dual_no_riem_sham | AF | 0.977169 | 0.918033 | 0.018168 |
| dual_no_riem_sham | RBBB | 0.834437 | 0.718121 | 0.041750 |
| arb_wave_disagree_only | PVC | 0.900000 | 0.757062 | 0.021594 |
| arb_wave_disagree_only | PAC | 0.836066 | 0.557143 | 0.027407 |
| arb_wave_disagree_only | AF | 0.977169 | 0.913242 | 0.018877 |
| arb_wave_disagree_only | RBBB | 0.841060 | 0.701639 | 0.040379 |
| unified_strong_base_disagree_arb | PVC | 0.911111 | 0.770950 | 0.021135 |
| unified_strong_base_disagree_arb | PAC | 0.885246 | 0.484848 | 0.026674 |
| unified_strong_base_disagree_arb | AF | 0.972603 | 0.915888 | 0.019489 |
| unified_strong_base_disagree_arb | RBBB | 0.834437 | 0.717608 | 0.039563 |
| unified_euc_matched | PVC | 0.911111 | 0.759777 | 0.021520 |
| unified_euc_matched | PAC | 0.885246 | 0.544000 | 0.026849 |
| unified_euc_matched | AF | 0.972603 | 0.917431 | 0.019809 |
| unified_euc_matched | RBBB | 0.827815 | 0.725424 | 0.039433 |
| unified_riem_shuffled | PVC | 0.933333 | 0.770950 | 0.021251 |
| unified_riem_shuffled | PAC | 0.868852 | 0.560000 | 0.026735 |
| unified_riem_shuffled | AF | 0.972603 | 0.918033 | 0.019670 |
| unified_riem_shuffled | RBBB | 0.827815 | 0.718121 | 0.039487 |

| Contrast | Delta | 95% CI | p | Positive seeds |
|---|---:|---|---:|---:|
| unified_strong_base_disagree_arb_minus_dual_no_riem_sham:PVC | 0.017088 | [0.0018800727503135134, 0.034706027933623845] | 0.022598 | 6/6 |
| unified_strong_base_disagree_arb_minus_dual_no_riem_sham:PAC | 0.012025 | [-0.009358699316684734, 0.03822399665233902] | 0.301770 | 6/6 |
| unified_strong_base_disagree_arb_minus_dual_no_riem_sham:AF | -0.004286 | [-0.008892538748166406, -0.00041620948424065974] | 0.027197 | 0/6 |
| unified_strong_base_disagree_arb_minus_dual_no_riem_sham:RBBB | 0.035368 | [0.01829003394011866, 0.05539075924795046] | 0.000200 | 6/6 |
| unified_strong_base_disagree_arb_minus_dual_no_riem_sham:macro_AP | 0.015049 | [0.006710656361261505, 0.02404852801708999] | 0.000200 | 6/6 |
| unified_strong_base_disagree_arb_minus_arb_wave_disagree_only:PVC | 0.012850 | [-0.004570427516821765, 0.03398746034249678] | 0.162584 | 6/6 |
| unified_strong_base_disagree_arb_minus_arb_wave_disagree_only:PAC | 0.027509 | [0.003312827600111372, 0.05478624492954132] | 0.025997 | 6/6 |
| unified_strong_base_disagree_arb_minus_arb_wave_disagree_only:AF | -0.003727 | [-0.008311728539407337, -0.00014222791271613214] | 0.039596 | 0/6 |
| unified_strong_base_disagree_arb_minus_arb_wave_disagree_only:RBBB | 0.001034 | [-0.0036507996482877197, 0.005555586126833375] | 0.641736 | 3/6 |
| unified_strong_base_disagree_arb_minus_arb_wave_disagree_only:macro_AP | 0.009416 | [0.0014521571326213236, 0.018171776504106167] | 0.019198 | 6/6 |
| unified_strong_base_disagree_arb_minus_unified_euc_matched:PVC | 0.007155 | [7.39462331766585e-05, 0.015039720468726052] | 0.047995 | 6/6 |
| unified_strong_base_disagree_arb_minus_unified_euc_matched:PAC | 0.008049 | [-0.006823243811115305, 0.02791421753226423] | 0.340366 | 6/6 |
| unified_strong_base_disagree_arb_minus_unified_euc_matched:AF | 0.000575 | [-0.0024903841769384873, 0.0040810510318190964] | 0.751725 | 5/6 |
| unified_strong_base_disagree_arb_minus_unified_euc_matched:RBBB | -0.000531 | [-0.0023912895156753544, 0.0011841170100829756] | 0.537346 | 1/6 |
| unified_strong_base_disagree_arb_minus_unified_euc_matched:macro_AP | 0.003812 | [-0.0005652297934378075, 0.009137753359174088] | 0.092391 | 6/6 |
| unified_strong_base_disagree_arb_minus_unified_riem_shuffled:PVC | 0.006398 | [-0.0017575258675714466, 0.016369166146461788] | 0.127187 | 6/6 |
| unified_strong_base_disagree_arb_minus_unified_riem_shuffled:PAC | 0.005583 | [-0.006805931324851498, 0.022165104982404874] | 0.428957 | 6/6 |
| unified_strong_base_disagree_arb_minus_unified_riem_shuffled:AF | -0.001042 | [-0.004352291737751529, 0.001238440958964409] | 0.490951 | 4/6 |
| unified_strong_base_disagree_arb_minus_unified_riem_shuffled:RBBB | -0.000254 | [-0.0019144724894936266, 0.001332882240139771] | 0.771723 | 1/6 |
| unified_strong_base_disagree_arb_minus_unified_riem_shuffled:macro_AP | 0.002671 | [-0.0013547066175995518, 0.007561709243364872] | 0.202980 | 6/6 |
