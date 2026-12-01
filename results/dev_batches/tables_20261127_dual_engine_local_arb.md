# Batch B results

| Arm | PVC AP | PAC AP | AF AP | RBBB AP | Macro AP |
|---|---:|---:|---:|---:|---:|
| dual_no_riem_sham | 0.789441 | 0.439272 | 0.959380 | 0.712337 | 0.725107 |
| dual_riem_avg50 | 0.792036 | 0.458804 | 0.956666 | 0.718245 | 0.731437 |
| dual_riem_task_stack_spec | 0.799768 | 0.436432 | 0.959893 | 0.714698 | 0.727698 |
| arb_wave_disagree_only | 0.793679 | 0.423788 | 0.958821 | 0.746671 | 0.730740 |
| arb_euc_local | 0.792602 | 0.430751 | 0.955752 | 0.747893 | 0.731750 |
| arb_riem_local_shuffled | 0.788695 | 0.433057 | 0.957661 | 0.747639 | 0.731763 |
| arb_riem_local | 0.797779 | 0.443908 | 0.956866 | 0.747158 | 0.736428 |
| arb_riem_local_plus_3axis | 0.797350 | 0.438944 | 0.957105 | 0.742463 | 0.733965 |

## Per disease operating points

| Arm | Disease | Rec@Sp95 | F1@tau V | Brier |
|---|---|---:|---:|---:|
| dual_no_riem_sham | PVC | 0.900000 | 0.765714 | 0.021816 |
| dual_no_riem_sham | PAC | 0.901639 | 0.565217 | 0.027021 |
| dual_no_riem_sham | AF | 0.977169 | 0.918033 | 0.018168 |
| dual_no_riem_sham | RBBB | 0.834437 | 0.718121 | 0.041750 |
| dual_riem_avg50 | PVC | 0.922222 | 0.777778 | 0.021269 |
| dual_riem_avg50 | PAC | 0.786885 | 0.548148 | 0.026517 |
| dual_riem_avg50 | AF | 0.958904 | 0.910345 | 0.020505 |
| dual_riem_avg50 | RBBB | 0.821192 | 0.737201 | 0.040885 |
| dual_riem_task_stack_spec | PVC | 0.933333 | 0.775281 | 0.021505 |
| dual_riem_task_stack_spec | PAC | 0.901639 | 0.569444 | 0.027348 |
| dual_riem_task_stack_spec | AF | 0.963470 | 0.915888 | 0.018959 |
| dual_riem_task_stack_spec | RBBB | 0.834437 | 0.714754 | 0.041506 |
| arb_wave_disagree_only | PVC | 0.900000 | 0.757062 | 0.021594 |
| arb_wave_disagree_only | PAC | 0.836066 | 0.557143 | 0.027407 |
| arb_wave_disagree_only | AF | 0.977169 | 0.913242 | 0.018877 |
| arb_wave_disagree_only | RBBB | 0.841060 | 0.701639 | 0.040379 |
| arb_euc_local | PVC | 0.888889 | 0.772727 | 0.021898 |
| arb_euc_local | PAC | 0.852459 | 0.461538 | 0.027232 |
| arb_euc_local | AF | 0.977169 | 0.915332 | 0.018867 |
| arb_euc_local | RBBB | 0.827815 | 0.720539 | 0.039477 |
| arb_riem_local_shuffled | PVC | 0.900000 | 0.757062 | 0.021601 |
| arb_riem_local_shuffled | PAC | 0.819672 | 0.492063 | 0.027062 |
| arb_riem_local_shuffled | AF | 0.977169 | 0.917431 | 0.018750 |
| arb_riem_local_shuffled | RBBB | 0.834437 | 0.718121 | 0.039544 |
| arb_riem_local | PVC | 0.922222 | 0.773481 | 0.021550 |
| arb_riem_local | PAC | 0.868852 | 0.503497 | 0.027079 |
| arb_riem_local | AF | 0.977169 | 0.923788 | 0.018597 |
| arb_riem_local | RBBB | 0.834437 | 0.717608 | 0.039619 |
| arb_riem_local_plus_3axis | PVC | 0.922222 | 0.773481 | 0.021494 |
| arb_riem_local_plus_3axis | PAC | 0.852459 | 0.533333 | 0.027064 |
| arb_riem_local_plus_3axis | AF | 0.977169 | 0.917431 | 0.018585 |
| arb_riem_local_plus_3axis | RBBB | 0.841060 | 0.710098 | 0.039872 |

## Paired AP contrasts

| Comparison | Delta | 95% CI | p | Positive seeds |
|---|---:|---|---:|---:|
| arb_riem_local_minus_dual_no_riem_sham:PVC | 0.008338 | [-0.0014056675285167295, 0.01965021256973993] | 0.095590 | 6/6 |
| arb_riem_local_minus_dual_no_riem_sham:PAC | 0.004636 | [-0.016503357553764725, 0.030636802417218955] | 0.753525 | 4/6 |
| arb_riem_local_minus_dual_no_riem_sham:AF | -0.002514 | [-0.005601737067324133, -0.00031716178056875074] | 0.017998 | 1/6 |
| arb_riem_local_minus_dual_no_riem_sham:RBBB | 0.034821 | [0.01793784781789703, 0.054227195503428846] | 0.000200 | 6/6 |
| arb_riem_local_minus_dual_no_riem_sham:macro_AP | 0.011320 | [0.003836136320023995, 0.01958324746666471] | 0.002800 | 6/6 |
| arb_riem_local_minus_arb_wave_disagree_only:PVC | 0.004100 | [-0.00967388835281773, 0.018265891709285813] | 0.539546 | 5/6 |
| arb_riem_local_minus_arb_wave_disagree_only:PAC | 0.020119 | [0.0018693724697615946, 0.043884566797446685] | 0.028597 | 6/6 |
| arb_riem_local_minus_arb_wave_disagree_only:AF | -0.001955 | [-0.006062607052584254, 0.001263168907151105] | 0.280172 | 1/6 |
| arb_riem_local_minus_arb_wave_disagree_only:RBBB | 0.000488 | [-0.0039233411047612295, 0.00465547063372663] | 0.809119 | 3/6 |
| arb_riem_local_minus_arb_wave_disagree_only:macro_AP | 0.005688 | [-0.00029146225935418877, 0.012540609265462872] | 0.065393 | 6/6 |
| arb_riem_local_minus_arb_euc_local:PVC | 0.005177 | [-0.0012055559729248347, 0.012112026157632546] | 0.113989 | 6/6 |
| arb_riem_local_minus_arb_euc_local:PAC | 0.013156 | [-0.0020465325259174934, 0.0340666687027988] | 0.098990 | 6/6 |
| arb_riem_local_minus_arb_euc_local:AF | 0.001114 | [-0.0016907688262842251, 0.004589584073942544] | 0.470353 | 6/6 |
| arb_riem_local_minus_arb_euc_local:RBBB | -0.000735 | [-0.0022043422850411775, 0.0006370618210582322] | 0.276372 | 0/6 |
| arb_riem_local_minus_arb_euc_local:macro_AP | 0.004678 | [0.00038347351601152047, 0.010005500502795094] | 0.031797 | 6/6 |
| arb_riem_local_minus_arb_riem_local_shuffled:PVC | 0.009084 | [0.0008953434486086904, 0.018955263050131545] | 0.025597 | 6/6 |
| arb_riem_local_minus_arb_riem_local_shuffled:PAC | 0.010850 | [-0.005898968516076081, 0.03368770812304704] | 0.235176 | 6/6 |
| arb_riem_local_minus_arb_riem_local_shuffled:AF | -0.000795 | [-0.004109799955857985, 0.0015306875931462064] | 0.625937 | 3/6 |
| arb_riem_local_minus_arb_riem_local_shuffled:RBBB | -0.000480 | [-0.0020429352677967774, 0.0010615619700994727] | 0.532547 | 2/6 |
| arb_riem_local_minus_arb_riem_local_shuffled:macro_AP | 0.004665 | [-0.00027894027339016845, 0.010737294932023383] | 0.065793 | 6/6 |
| arb_riem_local_plus_3axis_minus_dual_no_riem_sham:PVC | 0.007910 | [-0.0025359600247751106, 0.019573912907431188] | 0.145785 | 6/6 |
| arb_riem_local_plus_3axis_minus_dual_no_riem_sham:PAC | -0.000328 | [-0.018932013346969246, 0.02237160920218843] | 0.932307 | 4/6 |
| arb_riem_local_plus_3axis_minus_dual_no_riem_sham:AF | -0.002276 | [-0.005696381178443924, 0.00035615504281821743] | 0.095390 | 0/6 |
| arb_riem_local_plus_3axis_minus_dual_no_riem_sham:RBBB | 0.030126 | [0.013759796206876946, 0.0484347268939123] | 0.000200 | 6/6 |
| arb_riem_local_plus_3axis_minus_dual_no_riem_sham:macro_AP | 0.008858 | [0.0019370052899139152, 0.016371409050754328] | 0.008599 | 6/6 |
| arb_riem_local_plus_3axis_minus_arb_wave_disagree_only:PVC | 0.003672 | [-0.011994047410852799, 0.0195728211420537] | 0.635536 | 6/6 |
| arb_riem_local_plus_3axis_minus_arb_wave_disagree_only:PAC | 0.015156 | [0.000547130400696855, 0.03339783750570706] | 0.042596 | 6/6 |
| arb_riem_local_plus_3axis_minus_arb_wave_disagree_only:AF | -0.001717 | [-0.005788654121583583, 0.001414804827250487] | 0.346765 | 0/6 |
| arb_riem_local_plus_3axis_minus_arb_wave_disagree_only:RBBB | -0.004208 | [-0.010728523618208797, 0.000881128144169604] | 0.120588 | 0/6 |
| arb_riem_local_plus_3axis_minus_arb_wave_disagree_only:macro_AP | 0.003226 | [-0.002516398349320867, 0.009428170191785334] | 0.276372 | 6/6 |
| arb_riem_local_plus_3axis_minus_arb_euc_local:PVC | 0.004748 | [-0.0038300673323132107, 0.014299508753389768] | 0.289971 | 5/6 |
| arb_riem_local_plus_3axis_minus_arb_euc_local:PAC | 0.008193 | [-0.003638558158362988, 0.024021308951255288] | 0.199380 | 5/6 |
| arb_riem_local_plus_3axis_minus_arb_euc_local:AF | 0.001353 | [-0.0027600833038191608, 0.00638820910831618] | 0.579542 | 4/6 |
| arb_riem_local_plus_3axis_minus_arb_euc_local:RBBB | -0.005430 | [-0.011022402504312388, -0.0008233937626368147] | 0.020598 | 0/6 |
| arb_riem_local_plus_3axis_minus_arb_euc_local:macro_AP | 0.002216 | [-0.0019167960052415497, 0.007042225755828992] | 0.317168 | 6/6 |
| arb_riem_local_plus_3axis_minus_arb_riem_local_shuffled:PVC | 0.008656 | [-0.002046497759460533, 0.021438520862432652] | 0.120588 | 6/6 |
| arb_riem_local_plus_3axis_minus_arb_riem_local_shuffled:PAC | 0.005887 | [-0.005713777098448049, 0.02214459968239252] | 0.351365 | 4/6 |
| arb_riem_local_plus_3axis_minus_arb_riem_local_shuffled:AF | -0.000556 | [-0.004090460989799735, 0.0021625329841324843] | 0.764924 | 2/6 |
| arb_riem_local_plus_3axis_minus_arb_riem_local_shuffled:RBBB | -0.005176 | [-0.010687195892082332, -0.0006487077944668893] | 0.021998 | 0/6 |
| arb_riem_local_plus_3axis_minus_arb_riem_local_shuffled:macro_AP | 0.002203 | [-0.0020965746725432025, 0.0073058410850124645] | 0.329767 | 5/6 |

## Preregistered decisions

```json
{
  "arb_riem_local": {
    "confirm_if": {
      "pvc_above_08008": false,
      "macro_above_07314": true,
      "sham_p_below_005_and_5_positive": false,
      "wave_p_below_005_and_5_positive": false,
      "real_above_shuffled": true
    },
    "confirmed": false,
    "falsify_if": {
      "wave_difference_below_half_point_or_p_not_significant": true,
      "shuffled_retains_equal_gain": null,
      "same_prediction_fails_both_thresholds": true
    },
    "falsified": true,
    "shuffled_equivalence": "unknown: nonsignificance is not evidence of equivalence"
  },
  "arb_riem_local_plus_3axis": {
    "confirm_if": {
      "pvc_above_08008": false,
      "macro_above_07314": true,
      "sham_p_below_005_and_5_positive": false,
      "wave_p_below_005_and_5_positive": false,
      "real_above_shuffled": true
    },
    "confirmed": false,
    "falsify_if": {
      "wave_difference_below_half_point_or_p_not_significant": true,
      "shuffled_retains_equal_gain": null,
      "same_prediction_fails_both_thresholds": true
    },
    "falsified": true,
    "shuffled_equivalence": "unknown: nonsignificance is not evidence of equivalence"
  }
}
```

## Largest correction candidates

```json
{
  "arb_riem_local": [
    {
      "frozen_row": 2411,
      "label": 1,
      "probability_delta": 0.08789032042866651
    },
    {
      "frozen_row": 1439,
      "label": 1,
      "probability_delta": 0.08345908808905356
    },
    {
      "frozen_row": 4965,
      "label": 1,
      "probability_delta": 0.06492754212971763
    },
    {
      "frozen_row": 830,
      "label": 1,
      "probability_delta": 0.059388544386796305
    },
    {
      "frozen_row": 884,
      "label": 1,
      "probability_delta": 0.05810385846427035
    },
    {
      "frozen_row": 8741,
      "label": 1,
      "probability_delta": 0.051113417506046366
    },
    {
      "frozen_row": 8512,
      "label": 1,
      "probability_delta": 0.05062426027641709
    },
    {
      "frozen_row": 5923,
      "label": 0,
      "probability_delta": -0.048251455875957805
    },
    {
      "frozen_row": 90,
      "label": 1,
      "probability_delta": 0.04677472193023638
    },
    {
      "frozen_row": 6586,
      "label": 1,
      "probability_delta": 0.046400638213582424
    },
    {
      "frozen_row": 702,
      "label": 1,
      "probability_delta": 0.045830478191135615
    },
    {
      "frozen_row": 2525,
      "label": 1,
      "probability_delta": 0.0453685153475098
    },
    {
      "frozen_row": 6159,
      "label": 1,
      "probability_delta": 0.04511002207520287
    },
    {
      "frozen_row": 7667,
      "label": 1,
      "probability_delta": 0.04511002207520287
    },
    {
      "frozen_row": 480,
      "label": 1,
      "probability_delta": 0.04302200256566047
    },
    {
      "frozen_row": 835,
      "label": 1,
      "probability_delta": 0.0425073899238102
    },
    {
      "frozen_row": 1979,
      "label": 1,
      "probability_delta": 0.04245570047586966
    },
    {
      "frozen_row": 3426,
      "label": 1,
      "probability_delta": 0.040759421304050525
    },
    {
      "frozen_row": 4863,
      "label": 1,
      "probability_delta": 0.040017459419112056
    },
    {
      "frozen_row": 6183,
      "label": 0,
      "probability_delta": -0.03914571593936769
    }
  ],
  "arb_riem_local_plus_3axis": [
    {
      "frozen_row": 2411,
      "label": 1,
      "probability_delta": 0.1091768528180519
    },
    {
      "frozen_row": 884,
      "label": 1,
      "probability_delta": 0.08749065533852796
    },
    {
      "frozen_row": 2525,
      "label": 1,
      "probability_delta": 0.0769112209724449
    },
    {
      "frozen_row": 8512,
      "label": 1,
      "probability_delta": 0.07351958716469997
    },
    {
      "frozen_row": 4965,
      "label": 1,
      "probability_delta": 0.05672230441955939
    },
    {
      "frozen_row": 8741,
      "label": 1,
      "probability_delta": 0.05438760768680828
    },
    {
      "frozen_row": 702,
      "label": 1,
      "probability_delta": 0.05305288697276056
    },
    {
      "frozen_row": 829,
      "label": 0,
      "probability_delta": -0.05123148934385502
    },
    {
      "frozen_row": 7245,
      "label": 0,
      "probability_delta": -0.04791469088931566
    },
    {
      "frozen_row": 6354,
      "label": 0,
      "probability_delta": -0.04791469088931566
    },
    {
      "frozen_row": 480,
      "label": 1,
      "probability_delta": 0.04369658965366274
    },
    {
      "frozen_row": 8530,
      "label": 1,
      "probability_delta": 0.04365748444317932
    },
    {
      "frozen_row": 2247,
      "label": 1,
      "probability_delta": 0.04343645654455941
    },
    {
      "frozen_row": 5923,
      "label": 0,
      "probability_delta": -0.042310198083796546
    },
    {
      "frozen_row": 8450,
      "label": 0,
      "probability_delta": -0.04147815024045409
    },
    {
      "frozen_row": 3193,
      "label": 1,
      "probability_delta": 0.040729497163838335
    },
    {
      "frozen_row": 1910,
      "label": 1,
      "probability_delta": 0.038385053637948224
    },
    {
      "frozen_row": 2236,
      "label": 1,
      "probability_delta": 0.03645769493207507
    },
    {
      "frozen_row": 1979,
      "label": 1,
      "probability_delta": 0.0354897731447088
    },
    {
      "frozen_row": 7638,
      "label": 0,
      "probability_delta": -0.035483816864024964
    }
  ]
}
```
