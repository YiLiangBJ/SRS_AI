# Evaluation Summary

- Evaluation name: `20261218_080612`
- Run count: 1
- SNR values: `[30.0, 25.0, 20.0, 15.0, 10.0, 5.0, 3.0, 0.0, -3.0, -5.0]`
- TDL values: `['A-30', 'B-100', 'C-300']`

## Ranked Runs

| Rank | Run | Task | Model | Training | Mean NMSE (dB) | Best | Worst | Points |
|---|---|---|---|---|---|---|---|---|
| 1 | `separator3_default_hidden_dim64_mlp_depth3_supervised_nmse_plateau_scheduler_params_factor0.9_scheduler_params_patience100_scheduler_params_min_lr0.0001_channel_separator_6port_standard_snr_config_min-5_snr_config_max5_snr_config_per_sample1` | `channel_separator_6port_standard_snr_config_min-5_snr_config_max5_snr_config_per_sample1` | `separator3_default_hidden_dim64_mlp_depth3` | `supervised_nmse_plateau_scheduler_params_factor0.9_scheduler_params_patience100_scheduler_params_min_lr0.0001` | -4.15 | -7.73 | 0.77 | 30 |

## Per-Run Notes

### separator3_default_hidden_dim64_mlp_depth3_supervised_nmse_plateau_scheduler_params_factor0.9_scheduler_params_patience100_scheduler_params_min_lr0.0001_channel_separator_6port_standard_snr_config_min-5_snr_config_max5_snr_config_per_sample1

- Task: `channel_separator_6port_standard_snr_config_min-5_snr_config_max5_snr_config_per_sample1`
- Model: `separator3_default_hidden_dim64_mlp_depth3`
- Training: `supervised_nmse_plateau_scheduler_params_factor0.9_scheduler_params_patience100_scheduler_params_min_lr0.0001`
- Mean NMSE: -4.15 dB
- Best point: -7.73 dB
- Worst point: 0.77 dB
- Evaluated points: 30

