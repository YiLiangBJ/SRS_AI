# Training Report

## Time Information

- **Start Time**: 2026-12-18 07:59:19
- **End Time**: 2026-12-18 08:06:12
- **Total Duration**: 0.11 hours (413.5 seconds)
- **Device**: cuda

## Training Recipe

- **Training Recipe**: supervised_nmse_plateau
- **Total Runs**: 1

## Results Summary

| Rank | Run | Task | Model | Training | NMSE (dB) | Parameters | Duration (s) |
|------|-----|------|-------|----------|-----------|------------|-------------|
| 1 | `separator3_default_hidden_dim64_mlp_depth3_supervised_nmse_plateau_scheduler_params_factor0.9_scheduler_params_patience100_scheduler_params_min_lr0.0001_channel_separator_6port_standard_snr_config_min-5_snr_config_max5_snr_config_per_sample1` | `channel_separator_6port_standard_snr_config_min-5_snr_config_max5_snr_config_per_sample1` | `separator3_default_hidden_dim64_mlp_depth3` | `supervised_nmse_plateau_scheduler_params_factor0.9_scheduler_params_patience100_scheduler_params_min_lr0.0001` | -2.15 | 38,208 | 411.1 |

## 🏆 Best Run

**Run**: `separator3_default_hidden_dim64_mlp_depth3_supervised_nmse_plateau_scheduler_params_factor0.9_scheduler_params_patience100_scheduler_params_min_lr0.0001_channel_separator_6port_standard_snr_config_min-5_snr_config_max5_snr_config_per_sample1`

- **Eval NMSE**: -2.15 dB
- **Final Loss**: 0.491216
- **Min Loss**: 0.456833
- **Parameters**: 38,208
- **Training Duration**: 411.1s

## Detailed Results

### 1. separator3_default_hidden_dim64_mlp_depth3_supervised_nmse_plateau_scheduler_params_factor0.9_scheduler_params_patience100_scheduler_params_min_lr0.0001_channel_separator_6port_standard_snr_config_min-5_snr_config_max5_snr_config_per_sample1

- **Task Label**: channel_separator_6port_standard_snr_config_min-5_snr_config_max5_snr_config_per_sample1
- **Model Recipe**: separator3_default
- **Model Label**: separator3_default_hidden_dim64_mlp_depth3
- **Training Label**: supervised_nmse_plateau_scheduler_params_factor0.9_scheduler_params_patience100_scheduler_params_min_lr0.0001
- **Evaluation NMSE**: -2.15 dB
- **Final Training Loss**: 0.491216
- **Minimum Training Loss**: 0.456833
- **Total Parameters**: 38,208
- **Samples Processed**: 409,600,000
- **Average Throughput**: 996,395 samples/s
- **Training Duration**: 411.1s (6.9 min)

---

*Report generated on 2026-12-18 08:06:12*
