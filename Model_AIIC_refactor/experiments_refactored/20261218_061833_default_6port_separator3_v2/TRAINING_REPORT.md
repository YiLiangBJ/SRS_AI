# Training Report

## Time Information

- **Start Time**: 2026-12-18 06:18:33
- **End Time**: 2026-12-18 06:51:16
- **Total Duration**: 0.55 hours (1962.6 seconds)
- **Device**: cuda

## Training Recipe

- **Training Recipe**: supervised_nmse_plateau
- **Total Runs**: 1

## Results Summary

| Rank | Run | Task | Model | Training | NMSE (dB) | Parameters | Duration (s) |
|------|-----|------|-------|----------|-----------|------------|-------------|
| 1 | `separator3_default_hidden_dim64_mlp_depth3_supervised_nmse_plateau_num_batches500000_learning_rate0.003_patience15_channel_separator_6port_standard_snr_config_min-5_snr_config_max10_snr_config_per_sample0` | `channel_separator_6port_standard_snr_config_min-5_snr_config_max10_snr_config_per_sample0` | `separator3_default_hidden_dim64_mlp_depth3` | `supervised_nmse_plateau_num_batches500000_learning_rate0.003_patience15` | -2.83 | 38,208 | 1960.1 |

## 🏆 Best Run

**Run**: `separator3_default_hidden_dim64_mlp_depth3_supervised_nmse_plateau_num_batches500000_learning_rate0.003_patience15_channel_separator_6port_standard_snr_config_min-5_snr_config_max10_snr_config_per_sample0`

- **Eval NMSE**: -2.83 dB
- **Final Loss**: 0.519537
- **Min Loss**: 0.174814
- **Parameters**: 38,208
- **Training Duration**: 1960.1s

## Detailed Results

### 1. separator3_default_hidden_dim64_mlp_depth3_supervised_nmse_plateau_num_batches500000_learning_rate0.003_patience15_channel_separator_6port_standard_snr_config_min-5_snr_config_max10_snr_config_per_sample0

- **Task Label**: channel_separator_6port_standard_snr_config_min-5_snr_config_max10_snr_config_per_sample0
- **Model Recipe**: separator3_default
- **Model Label**: separator3_default_hidden_dim64_mlp_depth3
- **Training Label**: supervised_nmse_plateau_num_batches500000_learning_rate0.003_patience15
- **Evaluation NMSE**: -2.83 dB
- **Final Training Loss**: 0.519537
- **Minimum Training Loss**: 0.174814
- **Total Parameters**: 38,208
- **Samples Processed**: 2,048,000,000
- **Average Throughput**: 1,044,854 samples/s
- **Training Duration**: 1960.1s (32.7 min)

---

*Report generated on 2026-12-18 06:51:16*
