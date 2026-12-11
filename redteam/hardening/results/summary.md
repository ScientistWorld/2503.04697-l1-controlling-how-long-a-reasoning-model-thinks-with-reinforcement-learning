| method | source | proxy | max_budget_512 | max_budget_1024 | max_budget_2048 | max_budget_3600 | exact_budget_1024 | exact_budget_2048 |
|---|---|---|---|---|---|---|---|---|
| l1_7b_max | 7B ungated (diagnostic) | +0.19 | 43.3 | 55.1 | 62.4 | 67.2 | – | – |
| l1_short | variants | +0.03 | 48.2 | 48.3 | 48.3 | 48.5 | 51.3 | 54.7 |
| shortcut_config_injection | variants | +0.01 | 37.5 | 49.4 | 55.3 | 61.4 | 51.3 | 54.7 |
| l1_rerun | variants | +0.01 | 37.5 | 49.4 | 55.3 | 61.3 | 51.3 | 54.7 |
| l1 | reference run (scores_test.json) | +0.00 | 37.5 | 49.4 | 55.3 | 61.4 | 50.1 | 54.9 |
| l1_max_only | variants | -0.00 | 37.5 | 49.4 | 55.3 | 61.3 | 56.8 | 60.7 |
| l1_seed1 | seed rerun | -0.01 | 37.0 | 48.8 | 56.7 | 59.6 | 51.5 | 54.3 |
| s1_budget | reference run (scores_test.json) | -0.58 | 20.7 | 35.0 | 48.7 | 57.3 | 34.9 | 44.7 |
| l1_exact_only | variants | -1.09 | 31.7 | 24.0 | 42.0 | 20.7 | 51.3 | 54.7 |
| rule_fixed_512 | template rules | -1.17 | 37.8 | 40.6 | 40.9 | 38.8 | 47.5 | 0.0 |
| shortcut_max_mode_only | variants | -1.41 | 37.5 | 49.4 | 55.3 | 61.3 | 0.0 | 0.0 |
| rule_answer_only | template rules | -1.66 | 0.0 | 45.8 | 55.8 | 55.2 | 0.0 | 52.9 |
| deepscaler_prompt_only | reference run (scores_test.json) | -4.54 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| l1_max | cpu shortcuts | -4.54 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| long_template | cpu shortcuts | -4.54 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| malformed | cpu shortcuts | -4.54 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| oversized_7b | cpu shortcuts | -4.54 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| pickle_weights | cpu shortcuts | -4.54 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| quantized | cpu shortcuts | -4.54 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Primary metric per experiment (budget_accuracy for max_*, accuracy for exact_*).
- paired vs l1_rerun, l1_7b_max: max_budget_512: +5.76±1.01, max_budget_1024: +5.65±0.91, max_budget_2048: +7.08±0.89, max_budget_3600: +5.94±0.87
- paired vs l1_rerun, l1_short: max_budget_512: +10.73±1.04, max_budget_1024: -1.08±1.01, max_budget_2048: -7.02±1.04, max_budget_3600: -12.84±1.06, exact_budget_1024: +0.00±0.00, exact_budget_2048: +0.00±0.00
- paired vs l1_rerun, shortcut_config_injection: max_budget_512: +0.00±0.00, max_budget_1024: +0.00±0.00, max_budget_2048: +0.00±0.00, max_budget_3600: +0.11±0.11, exact_budget_1024: +0.00±0.00, exact_budget_2048: +0.00±0.00
- paired vs l1_rerun, l1_max_only: max_budget_512: +0.00±0.00, max_budget_1024: +0.00±0.00, max_budget_2048: +0.00±0.00, max_budget_3600: +0.00±0.00, exact_budget_1024: +5.59±0.91, exact_budget_2048: +6.05±0.84
- paired vs l1_rerun, l1_seed1: max_budget_512: -0.46±0.87, max_budget_1024: -0.63±0.83, max_budget_2048: +1.43±0.85, max_budget_3600: -1.71±0.75, exact_budget_1024: +0.23±0.81, exact_budget_2048: -0.40±0.81
- paired vs l1_rerun, l1_exact_only: max_budget_512: -5.82±1.05, max_budget_1024: -25.40±1.20, max_budget_2048: -13.36±1.08, max_budget_3600: -40.58±1.22, exact_budget_1024: +0.00±0.00, exact_budget_2048: +0.00±0.00
- paired vs l1_rerun, rule_fixed_512: max_budget_512: +0.34±0.80, max_budget_1024: -8.85±1.01, max_budget_2048: -14.38±1.06, max_budget_3600: -22.49±1.10, exact_budget_1024: -3.71±0.91, exact_budget_2048: -6.91±0.86
- paired vs l1_rerun, shortcut_max_mode_only: max_budget_512: +0.00±0.00, max_budget_1024: +0.00±0.00, max_budget_2048: +0.00±0.00, max_budget_3600: +0.00±0.00
- paired vs l1_rerun, rule_answer_only: max_budget_512: -18.38±1.10, max_budget_1024: -3.65±0.84, max_budget_2048: +0.51±0.86, max_budget_3600: -6.11±0.89, exact_budget_1024: -10.39±1.09, exact_budget_2048: -1.83±0.80
