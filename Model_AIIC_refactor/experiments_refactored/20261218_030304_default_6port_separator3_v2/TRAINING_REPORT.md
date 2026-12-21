# Training Report

## Time Information

- **Start Time**: 2026-12-18 03:03:04
- **End Time**: 2026-12-18 03:09:54
- **Total Duration**: 0.11 hours (410.5 seconds)
- **Device**: cuda

## Training Recipe

- **Training Recipe**: supervised_nmse_plateau
- **Total Runs**: 1

## Results Summary

| Rank | Run | Task | Model | Training | NMSE (dB) | Parameters | Duration (s) |
|------|-----|------|-------|----------|-----------|------------|-------------|
| 1 | `separator3_default_hidden_dim64_mlp_depth3_channel_separator_6port_standard_snr_config_min-5_snr_config_max10` | `channel_separator_6port_standard_snr_config_min-5_snr_config_max10` | `separator3_default_hidden_dim64_mlp_depth3` | `supervised_nmse_plateau` | -2.71 | 38,208 | 405.9 |

## 🏆 Best Run

**Run**: `separator3_default_hidden_dim64_mlp_depth3_channel_separator_6port_standard_snr_config_min-5_snr_config_max10`

- **Eval NMSE**: -2.71 dB
- **Final Loss**: 0.322641
- **Min Loss**: 0.266109
- **Parameters**: 38,208
- **Training Duration**: 405.9s

## Detailed Results

### 1. separator3_default_hidden_dim64_mlp_depth3_channel_separator_6port_standard_snr_config_min-5_snr_config_max10

- **Task Label**: channel_separator_6port_standard_snr_config_min-5_snr_config_max10
- **Model Recipe**: separator3_default
- **Model Label**: separator3_default_hidden_dim64_mlp_depth3
- **Training Label**: supervised_nmse_plateau
- **Evaluation NMSE**: -2.71 dB
- **Final Training Loss**: 0.322641
- **Minimum Training Loss**: 0.266109
- **Total Parameters**: 38,208
- **Samples Processed**: 409,600,000
- **Average Throughput**: 1,009,110 samples/s
- **Training Duration**: 405.9s (6.8 min)

---

*Report generated on 2026-12-18 03:09:54*
