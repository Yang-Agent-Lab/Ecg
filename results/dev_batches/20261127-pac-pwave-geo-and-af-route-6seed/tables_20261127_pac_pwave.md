# pooled_3main

| Arm | Disease | AP | Brier | AUROC | Rec@Sp95 | F1@tau V |
|---|---|---:|---:|---:|---:|---:|
| batch_h_ref | PVC | 0.806529 | 0.021135 | 0.933811 | 0.911111 | 0.770950 |
| batch_h_ref | PAC | 0.451297 | 0.026674 | 0.901256 | 0.885246 | 0.484848 |
| batch_h_ref | AF | 0.955094 | 0.019489 | 0.991677 | 0.972603 | 0.915888 |
| batch_h_ref | RBBB | 0.747705 | 0.039563 | 0.842903 | 0.834437 | 0.717608 |
| batch_h_ref | Macro AP | 0.740156 | | | | |
| af_local_off_only | PVC | 0.806529 | 0.021135 | 0.933811 | 0.911111 | 0.770950 |
| af_local_off_only | PAC | 0.451297 | 0.026674 | 0.901256 | 0.885246 | 0.484848 |
| af_local_off_only | AF | 0.955358 | 0.019773 | 0.991981 | 0.968037 | 0.915888 |
| af_local_off_only | RBBB | 0.747705 | 0.039563 | 0.842903 | 0.834437 | 0.717608 |
| af_local_off_only | Macro AP | 0.740222 | | | | |
| pac_rr_width_only | PVC | 0.806529 | 0.021135 | 0.933811 | 0.911111 | 0.770950 |
| pac_rr_width_only | PAC | 0.441953 | 0.026943 | 0.903438 | 0.868852 | 0.555556 |
| pac_rr_width_only | AF | 0.955358 | 0.019773 | 0.991981 | 0.968037 | 0.915888 |
| pac_rr_width_only | RBBB | 0.747705 | 0.039563 | 0.842903 | 0.834437 | 0.717608 |
| pac_rr_width_only | Macro AP | 0.737886 | | | | |
| pac_pwave_euc_matched | PVC | 0.806529 | 0.021135 | 0.933811 | 0.911111 | 0.770950 |
| pac_pwave_euc_matched | PAC | 0.441992 | 0.027097 | 0.904984 | 0.885246 | 0.527778 |
| pac_pwave_euc_matched | AF | 0.955358 | 0.019773 | 0.991981 | 0.968037 | 0.915888 |
| pac_pwave_euc_matched | RBBB | 0.747705 | 0.039563 | 0.842903 | 0.834437 | 0.717608 |
| pac_pwave_euc_matched | Macro AP | 0.737896 | | | | |
| pac_pwave_riem_mismatched | PVC | 0.806529 | 0.021135 | 0.933811 | 0.911111 | 0.770950 |
| pac_pwave_riem_mismatched | PAC | 0.437930 | 0.027358 | 0.903306 | 0.885246 | 0.550725 |
| pac_pwave_riem_mismatched | AF | 0.955358 | 0.019773 | 0.991981 | 0.968037 | 0.915888 |
| pac_pwave_riem_mismatched | RBBB | 0.747705 | 0.039563 | 0.842903 | 0.834437 | 0.717608 |
| pac_pwave_riem_mismatched | Macro AP | 0.736880 | | | | |
| pac_pwave_offset_window | PVC | 0.806529 | 0.021135 | 0.933811 | 0.911111 | 0.770950 |
| pac_pwave_offset_window | PAC | 0.445098 | 0.026985 | 0.902977 | 0.868852 | 0.510067 |
| pac_pwave_offset_window | AF | 0.955358 | 0.019773 | 0.991981 | 0.968037 | 0.915888 |
| pac_pwave_offset_window | RBBB | 0.747705 | 0.039563 | 0.842903 | 0.834437 | 0.717608 |
| pac_pwave_offset_window | Macro AP | 0.738672 | | | | |
| pac_pwave_riem_af_global | PVC | 0.806529 | 0.021135 | 0.933811 | 0.911111 | 0.770950 |
| pac_pwave_riem_af_global | PAC | 0.438980 | 0.027325 | 0.903591 | 0.885246 | 0.546763 |
| pac_pwave_riem_af_global | AF | 0.955358 | 0.019773 | 0.991981 | 0.968037 | 0.915888 |
| pac_pwave_riem_af_global | RBBB | 0.747705 | 0.039563 | 0.842903 | 0.834437 | 0.717608 |
| pac_pwave_riem_af_global | Macro AP | 0.737143 | | | | |

| Comparison | Delta | 95% CI | p | positive seeds |
|---|---:|---|---:|---:|
| pac_pwave_riem_af_global_minus_batch_h_ref:PVC | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_batch_h_ref:PAC | -0.012317 | [-0.033077296026135336, 0.005842327825219319] | 0.18898110188981102 | 0/6 |
| pac_pwave_riem_af_global_minus_batch_h_ref:AF | 0.000264 | [-0.0019237688534693043, 0.002612586616504285] | 0.8201179882011799 | 2/6 |
| pac_pwave_riem_af_global_minus_batch_h_ref:RBBB | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_batch_h_ref:macro_AP | -0.003013 | [-0.008246855774280961, 0.0015066352133077162] | 0.20737926207379262 | 0/6 |
| pac_pwave_riem_af_global_minus_af_local_off_only:PVC | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_af_local_off_only:PAC | -0.012317 | [-0.033077296026135336, 0.005842327825219319] | 0.18898110188981102 | 0/6 |
| pac_pwave_riem_af_global_minus_af_local_off_only:AF | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_af_local_off_only:RBBB | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_af_local_off_only:macro_AP | -0.003079 | [-0.008269324006533848, 0.0014605819563048585] | 0.18898110188981102 | 0/6 |
| pac_pwave_riem_af_global_minus_pac_rr_width_only:PVC | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_pac_rr_width_only:PAC | -0.002974 | [-0.01585009809336769, 0.011106369516894303] | 0.581941805819418 | 1/6 |
| pac_pwave_riem_af_global_minus_pac_rr_width_only:AF | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_pac_rr_width_only:RBBB | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_pac_rr_width_only:macro_AP | -0.000743 | [-0.003962524523341962, 0.0027765923792235727] | 0.581941805819418 | 1/6 |
| pac_pwave_riem_af_global_minus_pac_pwave_euc_matched:PVC | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_pac_pwave_euc_matched:PAC | -0.003012 | [-0.010247249923505149, 0.0029327159533700338] | 0.35076492350764926 | 0/6 |
| pac_pwave_riem_af_global_minus_pac_pwave_euc_matched:AF | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_pac_pwave_euc_matched:RBBB | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_pac_pwave_euc_matched:macro_AP | -0.000753 | [-0.0025618124808762604, 0.0007331789883426021] | 0.35076492350764926 | 0/6 |
| pac_pwave_riem_af_global_minus_pac_pwave_riem_mismatched:PVC | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_pac_pwave_riem_mismatched:PAC | 0.001050 | [-0.00012244295573420465, 0.0034391242563909445] | 0.08599140085991401 | 4/6 |
| pac_pwave_riem_af_global_minus_pac_pwave_riem_mismatched:AF | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_pac_pwave_riem_mismatched:RBBB | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_pac_pwave_riem_mismatched:macro_AP | 0.000262 | [-3.061073893341481e-05, 0.0008597810640977445] | 0.08599140085991401 | 4/6 |
| pac_pwave_riem_af_global_minus_pac_pwave_offset_window:PVC | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_pac_pwave_offset_window:PAC | -0.006118 | [-0.019312080560770273, 0.005217638057545169] | 0.3053694630536946 | 1/6 |
| pac_pwave_riem_af_global_minus_pac_pwave_offset_window:AF | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_pac_pwave_offset_window:RBBB | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| pac_pwave_riem_af_global_minus_pac_pwave_offset_window:macro_AP | -0.001530 | [-0.004828020140192582, 0.0013044095143862143] | 0.3053694630536946 | 1/6 |
| af_local_off_only_minus_batch_h_ref:PVC | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| af_local_off_only_minus_batch_h_ref:PAC | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| af_local_off_only_minus_batch_h_ref:AF | 0.000264 | [-0.0019237688534693043, 0.002612586616504285] | 0.8201179882011799 | 2/6 |
| af_local_off_only_minus_batch_h_ref:RBBB | 0.000000 | [0.0, 0.0] | 1.0 | 0/6 |
| af_local_off_only_minus_batch_h_ref:macro_AP | 0.000066 | [-0.00048094221336743016, 0.0006531466541260186] | 0.8201179882011799 | 2/6 |
