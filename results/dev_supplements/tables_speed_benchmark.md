# Speed benchmark (partial)

| Component | Median ms | P95 ms |
|---|---:|---:|
| bigru_highpass_cpu | 0.763 | 0.878 |
| bigru_gpu_forward | 1.173 | 1.239 |
| bigru_gpu_total | 1.943 | 2.018 |
| bigru_cpu_total | 42.544 | 43.787 |
| founder_resample_cpu | 2.882 | 3.250 |
| founder_gpu_forward | 27.127 | 29.025 |
| founder_gpu_total | 29.648 | 31.135 |
| fusion_heads_gpu | 1.382 | 1.466 |
| dual_engine_1seed_gpu_model_path | 32.907 | 34.528 |
| dual_engine_6seed_gpu_model_path | 180.035 | 192.313 |
| dual_engine_1seed_gpu_total_plus_cpu_upper_bound | 37.162 | 38.881 |
| dual_engine_6seed_gpu_total_plus_cpu_upper_bound | 184.207 | 196.353 |

Joint six-seed peak allocated GPU memory: 778.5 MB.

- CPU feature upper bound includes alternate variants; paired by identical sample order, measured in a separate run.
- Fusion is a synthetic isomorphic head and synthetic gate inputs and parameters, not loaded trained fusion parameters.
- Joint peak covers all 12 resident models, not per-path isolated memory.
- Model path excludes feature extraction and uses fixed PTB-XL weights for all samples; calibrated probabilities and prediction aggregation excluded.
