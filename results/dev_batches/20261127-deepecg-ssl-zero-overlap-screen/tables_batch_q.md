# Batch Q

scope: held source 100% excluded; non-target V reused for arm selection, tri-engine mix weight, existing Stage 2 checkpoints and temperature calibration (not full-pipeline patient OOF)

| cohort | arm | PVC AP | PAC AP | AF AP | RBBB AP | macro AP |
|---|---|---:|---:|---:|---:|---:|
| pooled_3main | replace_fm__deepecg_plus_no_geo_sham | 0.790966 | 0.144793 | 0.925082 | 0.704855 | 0.641424 |
| pooled_3main | replace_fm__deepecg_plus_same_w_euc | 0.800668 | 0.293202 | 0.937104 | 0.707566 | 0.684635 |
| pooled_3main | replace_fm__deepecg_plus_riem_shuffled | 0.802494 | 0.285997 | 0.939950 | 0.706757 | 0.683799 |
| pooled_3main | replace_fm__deepecg_plus_same_w_riem | 0.806756 | 0.293258 | 0.936843 | 0.707073 | 0.685982 |
| pooled_3main | tri_engine__deepecg_plus_no_geo_sham | 0.791642 | 0.396658 | 0.955253 | 0.715302 | 0.714714 |
| pooled_3main | tri_engine__deepecg_plus_same_w_euc | 0.795197 | 0.417761 | 0.952291 | 0.715963 | 0.720303 |
| pooled_3main | tri_engine__deepecg_plus_riem_shuffled | 0.797991 | 0.412095 | 0.953675 | 0.715909 | 0.719917 |
| pooled_3main | tri_engine__deepecg_plus_same_w_riem | 0.803631 | 0.427561 | 0.952774 | 0.715460 | 0.724856 |
| chapman_ningbo | replace_fm__deepecg_plus_no_geo_sham | 0.808636 | 0.197958 | 0.964413 | 0.919002 | 0.722502 |
| chapman_ningbo | replace_fm__deepecg_plus_same_w_euc | 0.801000 | 0.429312 | 0.968901 | 0.925487 | 0.781175 |
| chapman_ningbo | replace_fm__deepecg_plus_riem_shuffled | 0.805492 | 0.441997 | 0.968683 | 0.926175 | 0.785587 |
| chapman_ningbo | replace_fm__deepecg_plus_same_w_riem | 0.803211 | 0.439276 | 0.970425 | 0.924567 | 0.784370 |
| chapman_ningbo | tri_engine__deepecg_plus_no_geo_sham | 0.867831 | 0.691877 | 0.989355 | 0.921397 | 0.867615 |
| chapman_ningbo | tri_engine__deepecg_plus_same_w_euc | 0.836548 | 0.715344 | 0.985764 | 0.919766 | 0.864356 |
| chapman_ningbo | tri_engine__deepecg_plus_riem_shuffled | 0.852118 | 0.699114 | 0.985331 | 0.919766 | 0.864082 |
| chapman_ningbo | tri_engine__deepecg_plus_same_w_riem | 0.841843 | 0.714412 | 0.985939 | 0.917868 | 0.865016 |
| cpsc_public | replace_fm__deepecg_plus_no_geo_sham | 0.806243 | 0.288218 | 0.885072 | 0.803080 | 0.695653 |
| cpsc_public | replace_fm__deepecg_plus_same_w_euc | 0.807872 | 0.387690 | 0.913169 | 0.802939 | 0.727918 |
| cpsc_public | replace_fm__deepecg_plus_riem_shuffled | 0.803758 | 0.384430 | 0.920573 | 0.802663 | 0.727856 |
| cpsc_public | replace_fm__deepecg_plus_same_w_riem | 0.811200 | 0.388593 | 0.914051 | 0.804164 | 0.729502 |
| cpsc_public | tri_engine__deepecg_plus_no_geo_sham | 0.793365 | 0.472163 | 0.933990 | 0.824257 | 0.755944 |
| cpsc_public | tri_engine__deepecg_plus_same_w_euc | 0.798949 | 0.495492 | 0.936641 | 0.823862 | 0.763736 |
| cpsc_public | tri_engine__deepecg_plus_riem_shuffled | 0.796323 | 0.481964 | 0.935763 | 0.824150 | 0.759550 |
| cpsc_public | tri_engine__deepecg_plus_same_w_riem | 0.804768 | 0.506382 | 0.935489 | 0.824431 | 0.767768 |
| cpsc_supplemental | replace_fm__deepecg_plus_no_geo_sham | 0.288322 | 0.283242 | 0.693666 | 0.738188 | 0.500854 |
| cpsc_supplemental | replace_fm__deepecg_plus_same_w_euc | 0.325756 | 0.421998 | 0.732998 | 0.738188 | 0.554735 |
| cpsc_supplemental | replace_fm__deepecg_plus_riem_shuffled | 0.326488 | 0.419576 | 0.739133 | 0.738188 | 0.555846 |
| cpsc_supplemental | replace_fm__deepecg_plus_same_w_riem | 0.321134 | 0.407708 | 0.725410 | 0.738188 | 0.548110 |
| cpsc_supplemental | tri_engine__deepecg_plus_no_geo_sham | 0.433851 | 0.276930 | 0.970101 | 0.547704 | 0.557146 |
| cpsc_supplemental | tri_engine__deepecg_plus_same_w_euc | 0.446029 | 0.286727 | 0.976053 | 0.547704 | 0.564128 |
| cpsc_supplemental | tri_engine__deepecg_plus_riem_shuffled | 0.383934 | 0.286914 | 0.981548 | 0.547704 | 0.550025 |
| cpsc_supplemental | tri_engine__deepecg_plus_same_w_riem | 0.447989 | 0.287364 | 0.976053 | 0.547704 | 0.564778 |
| ptb_xl | replace_fm__deepecg_plus_no_geo_sham | 0.818861 | 0.224944 | 0.878786 | 0.808877 | 0.682867 |
| ptb_xl | replace_fm__deepecg_plus_same_w_euc | 0.833855 | 0.217681 | 0.939164 | 0.851026 | 0.710432 |
| ptb_xl | replace_fm__deepecg_plus_riem_shuffled | 0.853764 | 0.243254 | 0.951268 | 0.847321 | 0.723902 |
| ptb_xl | replace_fm__deepecg_plus_same_w_riem | 0.862378 | 0.249308 | 0.939928 | 0.848769 | 0.725096 |
| ptb_xl | tri_engine__deepecg_plus_no_geo_sham | 0.807024 | 0.444935 | 0.966348 | 0.856757 | 0.768766 |
| ptb_xl | tri_engine__deepecg_plus_same_w_euc | 0.825741 | 0.453921 | 0.958238 | 0.863536 | 0.775359 |
| ptb_xl | tri_engine__deepecg_plus_riem_shuffled | 0.829064 | 0.442810 | 0.967896 | 0.862678 | 0.775612 |
| ptb_xl | tri_engine__deepecg_plus_same_w_riem | 0.837918 | 0.449002 | 0.963767 | 0.861128 | 0.777954 |

## Operating points

| cohort | arm | disease | Brier | Rec@Sp95 | F1@tau V |
|---|---|---|---:|---:|---:|
| pooled_3main | replace_fm__deepecg_plus_no_geo_sham | PVC | 0.021959 | 0.900000 | 0.736264 |
| pooled_3main | replace_fm__deepecg_plus_no_geo_sham | PAC | 0.038432 | 0.377049 | 0.253165 |
| pooled_3main | replace_fm__deepecg_plus_no_geo_sham | AF | 0.028557 | 0.954338 | 0.863741 |
| pooled_3main | replace_fm__deepecg_plus_no_geo_sham | RBBB | 0.042857 | 0.781457 | 0.703448 |
| pooled_3main | replace_fm__deepecg_plus_same_w_euc | PVC | 0.020938 | 0.888889 | 0.770950 |
| pooled_3main | replace_fm__deepecg_plus_same_w_euc | PAC | 0.033372 | 0.590164 | 0.335878 |
| pooled_3main | replace_fm__deepecg_plus_same_w_euc | AF | 0.027432 | 0.954338 | 0.902778 |
| pooled_3main | replace_fm__deepecg_plus_same_w_euc | RBBB | 0.042572 | 0.774834 | 0.704698 |
| pooled_3main | replace_fm__deepecg_plus_riem_shuffled | PVC | 0.020991 | 0.900000 | 0.782123 |
| pooled_3main | replace_fm__deepecg_plus_riem_shuffled | PAC | 0.033499 | 0.557377 | 0.330709 |
| pooled_3main | replace_fm__deepecg_plus_riem_shuffled | AF | 0.027125 | 0.945205 | 0.891455 |
| pooled_3main | replace_fm__deepecg_plus_riem_shuffled | RBBB | 0.042641 | 0.774834 | 0.684039 |
| pooled_3main | replace_fm__deepecg_plus_same_w_riem | PVC | 0.020660 | 0.900000 | 0.782123 |
| pooled_3main | replace_fm__deepecg_plus_same_w_riem | PAC | 0.033518 | 0.557377 | 0.333333 |
| pooled_3main | replace_fm__deepecg_plus_same_w_riem | AF | 0.027142 | 0.945205 | 0.891455 |
| pooled_3main | replace_fm__deepecg_plus_same_w_riem | RBBB | 0.042932 | 0.781457 | 0.713805 |
| pooled_3main | tri_engine__deepecg_plus_no_geo_sham | PVC | 0.022252 | 0.922222 | 0.751381 |
| pooled_3main | tri_engine__deepecg_plus_no_geo_sham | PAC | 0.029238 | 0.786885 | 0.508197 |
| pooled_3main | tri_engine__deepecg_plus_no_geo_sham | AF | 0.019515 | 0.977169 | 0.910755 |
| pooled_3main | tri_engine__deepecg_plus_no_geo_sham | RBBB | 0.039942 | 0.807947 | 0.720000 |
| pooled_3main | tri_engine__deepecg_plus_same_w_euc | PVC | 0.021879 | 0.911111 | 0.777778 |
| pooled_3main | tri_engine__deepecg_plus_same_w_euc | PAC | 0.028829 | 0.786885 | 0.496552 |
| pooled_3main | tri_engine__deepecg_plus_same_w_euc | AF | 0.020005 | 0.977169 | 0.909091 |
| pooled_3main | tri_engine__deepecg_plus_same_w_euc | RBBB | 0.039896 | 0.807947 | 0.725424 |
| pooled_3main | tri_engine__deepecg_plus_riem_shuffled | PVC | 0.021500 | 0.922222 | 0.761364 |
| pooled_3main | tri_engine__deepecg_plus_riem_shuffled | PAC | 0.028713 | 0.836066 | 0.525547 |
| pooled_3main | tri_engine__deepecg_plus_riem_shuffled | AF | 0.019851 | 0.972603 | 0.913349 |
| pooled_3main | tri_engine__deepecg_plus_riem_shuffled | RBBB | 0.039918 | 0.807947 | 0.710526 |
| pooled_3main | tri_engine__deepecg_plus_same_w_riem | PVC | 0.021467 | 0.922222 | 0.752809 |
| pooled_3main | tri_engine__deepecg_plus_same_w_riem | PAC | 0.028857 | 0.819672 | 0.436975 |
| pooled_3main | tri_engine__deepecg_plus_same_w_riem | AF | 0.019813 | 0.977169 | 0.912941 |
| pooled_3main | tri_engine__deepecg_plus_same_w_riem | RBBB | 0.040093 | 0.807947 | 0.719472 |
| chapman_ningbo | replace_fm__deepecg_plus_no_geo_sham | PVC | 0.014696 | 0.863636 | 0.731707 |
| chapman_ningbo | replace_fm__deepecg_plus_no_geo_sham | PAC | 0.029689 | 0.368421 | 0.318182 |
| chapman_ningbo | replace_fm__deepecg_plus_no_geo_sham | AF | 0.033244 | 0.952000 | 0.893617 |
| chapman_ningbo | replace_fm__deepecg_plus_no_geo_sham | RBBB | 0.015855 | 1.000000 | 0.679245 |
| chapman_ningbo | replace_fm__deepecg_plus_same_w_euc | PVC | 0.014727 | 0.818182 | 0.717949 |
| chapman_ningbo | replace_fm__deepecg_plus_same_w_euc | PAC | 0.023727 | 0.578947 | 0.444444 |
| chapman_ningbo | replace_fm__deepecg_plus_same_w_euc | AF | 0.035742 | 0.928000 | 0.912134 |
| chapman_ningbo | replace_fm__deepecg_plus_same_w_euc | RBBB | 0.015923 | 0.950000 | 0.633333 |
| chapman_ningbo | replace_fm__deepecg_plus_riem_shuffled | PVC | 0.014743 | 0.863636 | 0.756757 |
| chapman_ningbo | replace_fm__deepecg_plus_riem_shuffled | PAC | 0.024377 | 0.473684 | 0.418605 |
| chapman_ningbo | replace_fm__deepecg_plus_riem_shuffled | AF | 0.036013 | 0.920000 | 0.906780 |
| chapman_ningbo | replace_fm__deepecg_plus_riem_shuffled | RBBB | 0.015987 | 0.950000 | 0.527778 |
| chapman_ningbo | replace_fm__deepecg_plus_same_w_riem | PVC | 0.014627 | 0.863636 | 0.736842 |
| chapman_ningbo | replace_fm__deepecg_plus_same_w_riem | PAC | 0.024221 | 0.473684 | 0.382979 |
| chapman_ningbo | replace_fm__deepecg_plus_same_w_riem | AF | 0.035414 | 0.920000 | 0.904564 |
| chapman_ningbo | replace_fm__deepecg_plus_same_w_riem | RBBB | 0.016440 | 1.000000 | 0.644068 |
| chapman_ningbo | tri_engine__deepecg_plus_no_geo_sham | PVC | 0.014508 | 0.954545 | 0.736842 |
| chapman_ningbo | tri_engine__deepecg_plus_no_geo_sham | PAC | 0.017714 | 0.631579 | 0.666667 |
| chapman_ningbo | tri_engine__deepecg_plus_no_geo_sham | AF | 0.025880 | 0.992000 | 0.916667 |
| chapman_ningbo | tri_engine__deepecg_plus_no_geo_sham | RBBB | 0.012012 | 1.000000 | 0.689655 |
| chapman_ningbo | tri_engine__deepecg_plus_same_w_euc | PVC | 0.014816 | 0.909091 | 0.756757 |
| chapman_ningbo | tri_engine__deepecg_plus_same_w_euc | PAC | 0.017735 | 0.631579 | 0.558140 |
| chapman_ningbo | tri_engine__deepecg_plus_same_w_euc | AF | 0.027203 | 0.992000 | 0.913793 |
| chapman_ningbo | tri_engine__deepecg_plus_same_w_euc | RBBB | 0.012012 | 1.000000 | 0.716981 |
| chapman_ningbo | tri_engine__deepecg_plus_riem_shuffled | PVC | 0.014071 | 0.954545 | 0.756757 |
| chapman_ningbo | tri_engine__deepecg_plus_riem_shuffled | PAC | 0.017880 | 0.789474 | 0.550000 |
| chapman_ningbo | tri_engine__deepecg_plus_riem_shuffled | AF | 0.027488 | 0.992000 | 0.913793 |
| chapman_ningbo | tri_engine__deepecg_plus_riem_shuffled | RBBB | 0.012008 | 1.000000 | 0.666667 |
| chapman_ningbo | tri_engine__deepecg_plus_same_w_riem | PVC | 0.014272 | 0.954545 | 0.700000 |
| chapman_ningbo | tri_engine__deepecg_plus_same_w_riem | PAC | 0.017623 | 0.736842 | 0.594595 |
| chapman_ningbo | tri_engine__deepecg_plus_same_w_riem | AF | 0.027135 | 0.992000 | 0.913793 |
| chapman_ningbo | tri_engine__deepecg_plus_same_w_riem | RBBB | 0.012363 | 1.000000 | 0.689655 |
| cpsc_public | replace_fm__deepecg_plus_no_geo_sham | PVC | 0.040977 | 0.875000 | 0.720000 |
| cpsc_public | replace_fm__deepecg_plus_no_geo_sham | PAC | 0.080014 | 0.277778 | 0.246154 |
| cpsc_public | replace_fm__deepecg_plus_no_geo_sham | AF | 0.041989 | 0.933333 | 0.834646 |
| cpsc_public | replace_fm__deepecg_plus_no_geo_sham | RBBB | 0.118879 | 0.705357 | 0.725275 |
| cpsc_public | replace_fm__deepecg_plus_same_w_euc | PVC | 0.039624 | 0.875000 | 0.769231 |
| cpsc_public | replace_fm__deepecg_plus_same_w_euc | PAC | 0.075356 | 0.527778 | 0.326531 |
| cpsc_public | replace_fm__deepecg_plus_same_w_euc | AF | 0.038047 | 0.983333 | 0.883333 |
| cpsc_public | replace_fm__deepecg_plus_same_w_euc | RBBB | 0.118759 | 0.705357 | 0.745946 |
| cpsc_public | replace_fm__deepecg_plus_riem_shuffled | PVC | 0.040155 | 0.875000 | 0.765432 |
| cpsc_public | replace_fm__deepecg_plus_riem_shuffled | PAC | 0.075393 | 0.527778 | 0.326531 |
| cpsc_public | replace_fm__deepecg_plus_riem_shuffled | AF | 0.037119 | 0.966667 | 0.861789 |
| cpsc_public | replace_fm__deepecg_plus_riem_shuffled | RBBB | 0.118704 | 0.705357 | 0.745946 |
| cpsc_public | replace_fm__deepecg_plus_same_w_riem | PVC | 0.039024 | 0.875000 | 0.775000 |
| cpsc_public | replace_fm__deepecg_plus_same_w_riem | PAC | 0.075478 | 0.527778 | 0.367347 |
| cpsc_public | replace_fm__deepecg_plus_same_w_riem | AF | 0.038132 | 0.966667 | 0.857143 |
| cpsc_public | replace_fm__deepecg_plus_same_w_riem | RBBB | 0.118866 | 0.705357 | 0.752688 |
| cpsc_public | tri_engine__deepecg_plus_no_geo_sham | PVC | 0.040873 | 0.875000 | 0.759494 |
| cpsc_public | tri_engine__deepecg_plus_no_geo_sham | PAC | 0.069026 | 0.833333 | 0.459016 |
| cpsc_public | tri_engine__deepecg_plus_no_geo_sham | AF | 0.026846 | 0.933333 | 0.894309 |
| cpsc_public | tri_engine__deepecg_plus_no_geo_sham | RBBB | 0.115257 | 0.741071 | 0.745946 |
| cpsc_public | tri_engine__deepecg_plus_same_w_euc | PVC | 0.040228 | 0.875000 | 0.769231 |
| cpsc_public | tri_engine__deepecg_plus_same_w_euc | PAC | 0.067328 | 0.833333 | 0.537313 |
| cpsc_public | tri_engine__deepecg_plus_same_w_euc | AF | 0.026994 | 0.933333 | 0.894309 |
| cpsc_public | tri_engine__deepecg_plus_same_w_euc | RBBB | 0.115217 | 0.741071 | 0.745946 |
| cpsc_public | tri_engine__deepecg_plus_riem_shuffled | PVC | 0.040507 | 0.875000 | 0.769231 |
| cpsc_public | tri_engine__deepecg_plus_riem_shuffled | PAC | 0.067108 | 0.833333 | 0.558824 |
| cpsc_public | tri_engine__deepecg_plus_riem_shuffled | AF | 0.026266 | 0.916667 | 0.909091 |
| cpsc_public | tri_engine__deepecg_plus_riem_shuffled | RBBB | 0.115166 | 0.741071 | 0.752688 |
| cpsc_public | tri_engine__deepecg_plus_same_w_riem | PVC | 0.039855 | 0.875000 | 0.779221 |
| cpsc_public | tri_engine__deepecg_plus_same_w_riem | PAC | 0.067825 | 0.833333 | 0.333333 |
| cpsc_public | tri_engine__deepecg_plus_same_w_riem | AF | 0.026520 | 0.933333 | 0.901639 |
| cpsc_public | tri_engine__deepecg_plus_same_w_riem | RBBB | 0.115236 | 0.741071 | 0.752688 |
| cpsc_supplemental | replace_fm__deepecg_plus_no_geo_sham | PVC | 0.041169 | 0.625000 | 0.375000 |
| cpsc_supplemental | replace_fm__deepecg_plus_no_geo_sham | PAC | 0.046251 | 0.545455 | 0.400000 |
| cpsc_supplemental | replace_fm__deepecg_plus_no_geo_sham | AF | 0.021160 | 1.000000 | 0.812500 |
| cpsc_supplemental | replace_fm__deepecg_plus_no_geo_sham | RBBB | 0.020574 | 1.000000 | 0.700000 |
| cpsc_supplemental | replace_fm__deepecg_plus_same_w_euc | PVC | 0.040932 | 0.750000 | 0.375000 |
| cpsc_supplemental | replace_fm__deepecg_plus_same_w_euc | PAC | 0.040438 | 0.545455 | 0.285714 |
| cpsc_supplemental | replace_fm__deepecg_plus_same_w_euc | AF | 0.021851 | 1.000000 | 0.838710 |
| cpsc_supplemental | replace_fm__deepecg_plus_same_w_euc | RBBB | 0.020549 | 1.000000 | 0.700000 |
| cpsc_supplemental | replace_fm__deepecg_plus_riem_shuffled | PVC | 0.039792 | 0.750000 | 0.352941 |
| cpsc_supplemental | replace_fm__deepecg_plus_riem_shuffled | PAC | 0.040710 | 0.545455 | 0.285714 |
| cpsc_supplemental | replace_fm__deepecg_plus_riem_shuffled | AF | 0.021678 | 1.000000 | 0.848485 |
| cpsc_supplemental | replace_fm__deepecg_plus_riem_shuffled | RBBB | 0.020578 | 1.000000 | 0.700000 |
| cpsc_supplemental | replace_fm__deepecg_plus_same_w_riem | PVC | 0.040540 | 0.750000 | 0.375000 |
| cpsc_supplemental | replace_fm__deepecg_plus_same_w_riem | PAC | 0.041129 | 0.545455 | 0.285714 |
| cpsc_supplemental | replace_fm__deepecg_plus_same_w_riem | AF | 0.021806 | 1.000000 | 0.838710 |
| cpsc_supplemental | replace_fm__deepecg_plus_same_w_riem | RBBB | 0.020502 | 1.000000 | 0.700000 |
| cpsc_supplemental | tri_engine__deepecg_plus_no_geo_sham | PVC | 0.038973 | 0.750000 | 0.375000 |
| cpsc_supplemental | tri_engine__deepecg_plus_no_geo_sham | PAC | 0.056215 | 0.545455 | 0.222222 |
| cpsc_supplemental | tri_engine__deepecg_plus_no_geo_sham | AF | 0.010260 | 1.000000 | 0.933333 |
| cpsc_supplemental | tri_engine__deepecg_plus_no_geo_sham | RBBB | 0.024610 | 1.000000 | 0.705882 |
| cpsc_supplemental | tri_engine__deepecg_plus_same_w_euc | PVC | 0.039010 | 0.750000 | 0.375000 |
| cpsc_supplemental | tri_engine__deepecg_plus_same_w_euc | PAC | 0.055652 | 0.545455 | 0.300000 |
| cpsc_supplemental | tri_engine__deepecg_plus_same_w_euc | AF | 0.010296 | 1.000000 | 0.933333 |
| cpsc_supplemental | tri_engine__deepecg_plus_same_w_euc | RBBB | 0.024532 | 1.000000 | 0.705882 |
| cpsc_supplemental | tri_engine__deepecg_plus_riem_shuffled | PVC | 0.038647 | 0.750000 | 0.375000 |
| cpsc_supplemental | tri_engine__deepecg_plus_riem_shuffled | PAC | 0.055659 | 0.636364 | 0.300000 |
| cpsc_supplemental | tri_engine__deepecg_plus_riem_shuffled | AF | 0.010669 | 1.000000 | 0.933333 |
| cpsc_supplemental | tri_engine__deepecg_plus_riem_shuffled | RBBB | 0.024499 | 1.000000 | 0.705882 |
| cpsc_supplemental | tri_engine__deepecg_plus_same_w_riem | PVC | 0.039140 | 0.750000 | 0.375000 |
| cpsc_supplemental | tri_engine__deepecg_plus_same_w_riem | PAC | 0.057014 | 0.636364 | 0.125000 |
| cpsc_supplemental | tri_engine__deepecg_plus_same_w_riem | AF | 0.010177 | 1.000000 | 0.933333 |
| cpsc_supplemental | tri_engine__deepecg_plus_same_w_riem | RBBB | 0.024483 | 1.000000 | 0.705882 |
| ptb_xl | replace_fm__deepecg_plus_no_geo_sham | PVC | 0.016488 | 0.964286 | 0.757576 |
| ptb_xl | replace_fm__deepecg_plus_no_geo_sham | PAC | 0.019429 | 1.000000 | 0.204082 |
| ptb_xl | replace_fm__deepecg_plus_no_geo_sham | AF | 0.015008 | 1.000000 | 0.816901 |
| ptb_xl | replace_fm__deepecg_plus_no_geo_sham | RBBB | 0.018983 | 1.000000 | 0.654545 |
| ptb_xl | replace_fm__deepecg_plus_same_w_euc | PVC | 0.014650 | 0.964286 | 0.806452 |
| ptb_xl | replace_fm__deepecg_plus_same_w_euc | PAC | 0.014993 | 1.000000 | 0.216216 |
| ptb_xl | replace_fm__deepecg_plus_same_w_euc | AF | 0.012183 | 1.000000 | 0.904110 |
| ptb_xl | replace_fm__deepecg_plus_same_w_euc | RBBB | 0.018241 | 1.000000 | 0.641509 |
| ptb_xl | replace_fm__deepecg_plus_riem_shuffled | PVC | 0.014421 | 0.964286 | 0.819672 |
| ptb_xl | replace_fm__deepecg_plus_riem_shuffled | PAC | 0.014664 | 1.000000 | 0.228571 |
| ptb_xl | replace_fm__deepecg_plus_riem_shuffled | AF | 0.011717 | 1.000000 | 0.891892 |
| ptb_xl | replace_fm__deepecg_plus_riem_shuffled | RBBB | 0.018395 | 1.000000 | 0.680000 |
| ptb_xl | replace_fm__deepecg_plus_same_w_riem | PVC | 0.014408 | 0.964286 | 0.819672 |
| ptb_xl | replace_fm__deepecg_plus_same_w_riem | PAC | 0.014810 | 1.000000 | 0.166667 |
| ptb_xl | replace_fm__deepecg_plus_same_w_riem | AF | 0.011681 | 1.000000 | 0.904110 |
| ptb_xl | replace_fm__deepecg_plus_same_w_riem | RBBB | 0.018613 | 1.000000 | 0.653846 |
| ptb_xl | tri_engine__deepecg_plus_no_geo_sham | PVC | 0.017520 | 0.964286 | 0.750000 |
| ptb_xl | tri_engine__deepecg_plus_no_geo_sham | PAC | 0.014170 | 1.000000 | 0.428571 |
| ptb_xl | tri_engine__deepecg_plus_no_geo_sham | AF | 0.008366 | 1.000000 | 0.918919 |
| ptb_xl | tri_engine__deepecg_plus_no_geo_sham | RBBB | 0.017454 | 1.000000 | 0.666667 |
| ptb_xl | tri_engine__deepecg_plus_same_w_euc | PVC | 0.016656 | 0.964286 | 0.800000 |
| ptb_xl | tri_engine__deepecg_plus_same_w_euc | PAC | 0.014194 | 1.000000 | 0.342857 |
| ptb_xl | tri_engine__deepecg_plus_same_w_euc | AF | 0.008261 | 1.000000 | 0.918919 |
| ptb_xl | tri_engine__deepecg_plus_same_w_euc | RBBB | 0.017358 | 1.000000 | 0.666667 |
| ptb_xl | tri_engine__deepecg_plus_riem_shuffled | PVC | 0.016199 | 0.964286 | 0.754098 |
| ptb_xl | tri_engine__deepecg_plus_riem_shuffled | PAC | 0.013889 | 1.000000 | 0.413793 |
| ptb_xl | tri_engine__deepecg_plus_riem_shuffled | AF | 0.008057 | 1.000000 | 0.918919 |
| ptb_xl | tri_engine__deepecg_plus_riem_shuffled | RBBB | 0.017453 | 1.000000 | 0.622951 |
| ptb_xl | tri_engine__deepecg_plus_same_w_riem | PVC | 0.016348 | 0.964286 | 0.754098 |
| ptb_xl | tri_engine__deepecg_plus_same_w_riem | PAC | 0.014048 | 1.000000 | 0.428571 |
| ptb_xl | tri_engine__deepecg_plus_same_w_riem | AF | 0.008133 | 1.000000 | 0.929577 |
| ptb_xl | tri_engine__deepecg_plus_same_w_riem | RBBB | 0.017521 | 1.000000 | 0.644068 |

## Candidate diagnostics

```json
{
  "deepecg_ssl_linear": {
    "PVC": 0.07860100944265858,
    "PAC": 0.06736549200925991,
    "AF": 0.7933719542933788,
    "RBBB": 0.5016794855382997,
    "macro_AP": 0.3602544853208992
  },
  "deepecg_ssl_top_ft_k2": {
    "PVC": 0.24238816150486905,
    "PAC": 0.07692603144841159,
    "AF": 0.8712630886635836,
    "RBBB": 0.7062846473061825,
    "macro_AP": 0.4742154822307617
  },
  "deepecg_ssl_top_ft_k4": {
    "PVC": 0.4897324597812975,
    "PAC": 0.1771839133753969,
    "AF": 0.8779310425705747,
    "RBBB": 0.619483478632466,
    "macro_AP": 0.5410827235899338
  }
}
```

## Paired bootstrap

```json
{
  "replace_fm__deepecg_plus_same_w_riem_minus_replace_fm__deepecg_plus_no_geo_sham:PVC": {
    "delta": 0.01579028572629626,
    "ci95": [
      -0.000699881852251263,
      0.03331424396762874
    ],
    "p_two_sided": 0.0604
  },
  "replace_fm__deepecg_plus_same_w_riem_minus_replace_fm__deepecg_plus_no_geo_sham:PAC": {
    "delta": 0.14846451782007766,
    "ci95": [
      0.060852235640285746,
      0.23738950502699263
    ],
    "p_two_sided": 0.0012
  },
  "replace_fm__deepecg_plus_same_w_riem_minus_replace_fm__deepecg_plus_no_geo_sham:AF": {
    "delta": 0.011760948250969072,
    "ci95": [
      -0.0028563871127116887,
      0.028969713996240862
    ],
    "p_two_sided": 0.1342
  },
  "replace_fm__deepecg_plus_same_w_riem_minus_replace_fm__deepecg_plus_no_geo_sham:RBBB": {
    "delta": 0.0022174565940938917,
    "ci95": [
      -0.0023816973107468413,
      0.007330194285636166
    ],
    "p_two_sided": 0.3488
  },
  "replace_fm__deepecg_plus_same_w_riem_minus_replace_fm__deepecg_plus_no_geo_sham:macro_AP": {
    "delta": 0.04455830209785905,
    "ci95": [
      0.02171368682913367,
      0.06720763741661522
    ],
    "p_two_sided": 0.0
  },
  "replace_fm__deepecg_plus_same_w_riem_minus_replace_fm__deepecg_plus_same_w_euc:PVC": {
    "delta": 0.0060880140886188094,
    "ci95": [
      -0.0030984758026017744,
      0.015969979261692295
    ],
    "p_two_sided": 0.185
  },
  "replace_fm__deepecg_plus_same_w_riem_minus_replace_fm__deepecg_plus_same_w_euc:PAC": {
    "delta": 5.5557658023952516e-05,
    "ci95": [
      -0.016188579177315202,
      0.01757890640265301
    ],
    "p_two_sided": 0.9522
  },
  "replace_fm__deepecg_plus_same_w_riem_minus_replace_fm__deepecg_plus_same_w_euc:AF": {
    "delta": -0.0002611997307994107,
    "ci95": [
      -0.004808129137620282,
      0.0037846923298029828
    ],
    "p_two_sided": 0.9406
  },
  "replace_fm__deepecg_plus_same_w_riem_minus_replace_fm__deepecg_plus_same_w_euc:RBBB": {
    "delta": -0.0004935552245247665,
    "ci95": [
      -0.0031709078925120427,
      0.0019951775863415533
    ],
    "p_two_sided": 0.7058
  },
  "replace_fm__deepecg_plus_same_w_riem_minus_replace_fm__deepecg_plus_same_w_euc:macro_AP": {
    "delta": 0.0013472041978295213,
    "ci95": [
      -0.003734363131791224,
      0.006680304836062109
    ],
    "p_two_sided": 0.6196
  },
  "replace_fm__deepecg_plus_same_w_riem_minus_replace_fm__deepecg_plus_riem_shuffled:PVC": {
    "delta": 0.00426281498527703,
    "ci95": [
      -0.0027638934212158763,
      0.012404834868391584
    ],
    "p_two_sided": 0.2464
  },
  "replace_fm__deepecg_plus_same_w_riem_minus_replace_fm__deepecg_plus_riem_shuffled:PAC": {
    "delta": 0.007260792917510528,
    "ci95": [
      -0.005394921173973115,
      0.021614473725664288
    ],
    "p_two_sided": 0.4272
  },
  "replace_fm__deepecg_plus_same_w_riem_minus_replace_fm__deepecg_plus_riem_shuffled:AF": {
    "delta": -0.0031073239375453143,
    "ci95": [
      -0.008582116980660354,
      0.001091521608485659
    ],
    "p_two_sided": 0.1876
  },
  "replace_fm__deepecg_plus_same_w_riem_minus_replace_fm__deepecg_plus_riem_shuffled:RBBB": {
    "delta": 0.00031602309214395774,
    "ci95": [
      -0.0021383529302899775,
      0.002965259508338895
    ],
    "p_two_sided": 0.795
  },
  "replace_fm__deepecg_plus_same_w_riem_minus_replace_fm__deepecg_plus_riem_shuffled:macro_AP": {
    "delta": 0.002183076764346481,
    "ci95": [
      -0.0019530272227320788,
      0.006388250926249964
    ],
    "p_two_sided": 0.3788
  },
  "tri_engine__deepecg_plus_same_w_riem_minus_tri_engine__deepecg_plus_no_geo_sham:PVC": {
    "delta": 0.011988524839682602,
    "ci95": [
      -0.0006030835133005535,
      0.026191585534671245
    ],
    "p_two_sided": 0.0604
  },
  "tri_engine__deepecg_plus_same_w_riem_minus_tri_engine__deepecg_plus_no_geo_sham:PAC": {
    "delta": 0.03090312208371776,
    "ci95": [
      0.0037523430078816727,
      0.060920694358240365
    ],
    "p_two_sided": 0.0218
  },
  "tri_engine__deepecg_plus_same_w_riem_minus_tri_engine__deepecg_plus_no_geo_sham:AF": {
    "delta": -0.002478792245816819,
    "ci95": [
      -0.005768771474493273,
      0.001024272630717791
    ],
    "p_two_sided": 0.1448
  },
  "tri_engine__deepecg_plus_same_w_riem_minus_tri_engine__deepecg_plus_no_geo_sham:RBBB": {
    "delta": 0.000158135222506961,
    "ci95": [
      -0.0019200917590168841,
      0.0021965407072080303
    ],
    "p_two_sided": 0.869
  },
  "tri_engine__deepecg_plus_same_w_riem_minus_tri_engine__deepecg_plus_no_geo_sham:macro_AP": {
    "delta": 0.01014274747502264,
    "ci95": [
      0.0025891584427499147,
      0.018242221477945422
    ],
    "p_two_sided": 0.0074
  },
  "tri_engine__deepecg_plus_same_w_riem_minus_tri_engine__deepecg_plus_same_w_euc:PVC": {
    "delta": 0.008433496513823191,
    "ci95": [
      0.00033120289451053786,
      0.018236382528209038
    ],
    "p_two_sided": 0.0398
  },
  "tri_engine__deepecg_plus_same_w_riem_minus_tri_engine__deepecg_plus_same_w_euc:PAC": {
    "delta": 0.009799767553072325,
    "ci95": [
      -0.006000142982543554,
      0.03069509265491539
    ],
    "p_two_sided": 0.2898
  },
  "tri_engine__deepecg_plus_same_w_riem_minus_tri_engine__deepecg_plus_same_w_euc:AF": {
    "delta": 0.0004828227574460442,
    "ci95": [
      -0.0021851654715642514,
      0.0038244673546144964
    ],
    "p_two_sided": 0.7902
  },
  "tri_engine__deepecg_plus_same_w_riem_minus_tri_engine__deepecg_plus_same_w_euc:RBBB": {
    "delta": -0.0005023769401009126,
    "ci95": [
      -0.002527582483955798,
      0.0014778398486897984
    ],
    "p_two_sided": 0.5688
  },
  "tri_engine__deepecg_plus_same_w_riem_minus_tri_engine__deepecg_plus_same_w_euc:macro_AP": {
    "delta": 0.004553427471060134,
    "ci95": [
      -0.00012620021909757188,
      0.010119990129012876
    ],
    "p_two_sided": 0.0568
  },
  "tri_engine__deepecg_plus_same_w_riem_minus_tri_engine__deepecg_plus_riem_shuffled:PVC": {
    "delta": 0.005640034604040611,
    "ci95": [
      -0.0023803829966931585,
      0.01551589637792128
    ],
    "p_two_sided": 0.1942
  },
  "tri_engine__deepecg_plus_same_w_riem_minus_tri_engine__deepecg_plus_riem_shuffled:PAC": {
    "delta": 0.015465823442853743,
    "ci95": [
      -0.003369288642364726,
      0.04148826452662706
    ],
    "p_two_sided": 0.1448
  },
  "tri_engine__deepecg_plus_same_w_riem_minus_tri_engine__deepecg_plus_riem_shuffled:AF": {
    "delta": -0.0009011388681327004,
    "ci95": [
      -0.00392293652512998,
      0.0015702725718543607
    ],
    "p_two_sided": 0.517
  },
  "tri_engine__deepecg_plus_same_w_riem_minus_tri_engine__deepecg_plus_riem_shuffled:RBBB": {
    "delta": -0.0004486466533195621,
    "ci95": [
      -0.0020479767383377867,
      0.0014778609172017643
    ],
    "p_two_sided": 0.5674
  },
  "tri_engine__deepecg_plus_same_w_riem_minus_tri_engine__deepecg_plus_riem_shuffled:macro_AP": {
    "delta": 0.004939018131360551,
    "ci95": [
      -0.0003989230669419918,
      0.011862004242874166
    ],
    "p_two_sided": 0.0802
  }
}
```
