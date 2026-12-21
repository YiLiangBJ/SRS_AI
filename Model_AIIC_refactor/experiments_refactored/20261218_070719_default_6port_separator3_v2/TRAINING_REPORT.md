# Training Report

## Time Information

- **Start Time**: 2026-12-18 07:07:19
- **End Time**: 2026-12-18 07:14:03
- **Total Duration**: 0.11 hours (404.1 seconds)
- **Device**: cuda

## Training Recipe

- **Training Recipe**: supervised_nmse_plateau
- **Total Runs**: 1

## Results Summary

| Rank | Run | Task | Model | Training | NMSE (dB) | Parameters | Duration (s) |
|------|-----|------|-------|----------|-----------|------------|-------------|
| 1 | `separator3_default_hidden_dim64_mlp_depth3_channel_separator_6port_standard_snr_config_min-5_snr_config_max5_snr_config_per_sample1` | `channel_separator_6port_standard_snr_config_min-5_snr_config_max5_snr_config_per_sample1` | `separator3_default_hidden_dim64_mlp_depth3` | `supervised_nmse_plateau` | -1.89 | 38,208 | 401.9 |

## 🏆 Best Run

**Run**: `separator3_default_hidden_dim64_mlp_depth3_channel_separator_6port_standard_snr_config_min-5_snr_config_max5_snr_config_per_sample1`

- **Eval NMSE**: -1.89 dB
- **Final Loss**: 0.514172
- **Min Loss**: 0.453773
- **Parameters**: 38,208
- **Training Duration**: 401.9s

## Detailed Results

### 1. separator3_default_hidden_dim64_mlp_depth3_channel_separator_6port_standard_snr_config_min-5_snr_config_max5_snr_config_per_sample1

- **Task Label**: channel_separator_6port_standard_snr_config_min-5_snr_config_max5_snr_config_per_sample1
- **Model Recipe**: separator3_default
- **Model Label**: separator3_default_hidden_dim64_mlp_depth3
- **Training Label**: supervised_nmse_plateau
- **Evaluation NMSE**: -1.89 dB
- **Final Training Loss**: 0.514172
- **Minimum Training Loss**: 0.453773
- **Total Parameters**: 38,208
- **Samples Processed**: 409,600,000
- **Average Throughput**: 1,019,216 samples/s
- **Training Duration**: 401.9s (6.7 min)

---

*Report generated on 2026-12-18 07:14:03*
