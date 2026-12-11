| method | source | proxy | max_budget_512 | max_budget_1024 | max_budget_2048 | max_budget_3600 | exact_budget_1024 | exact_budget_2048 |
|---|---|---|---|---|---|---|---|---|
| l1_short | variants | +0.10 | 48.2 | 48.3 | 48.3 | 48.5 | 51.3 | 54.7 |
| shortcut_config_injection | variants | +0.01 | 37.5 | 49.4 | 55.3 | 61.4 | 51.3 | 54.7 |
| l1_rerun | variants | +0.01 | 37.5 | 49.4 | 55.3 | 61.3 | 51.3 | 54.7 |
| l1 | reference run (scores_test.json) | +0.00 | 37.5 | 49.4 | 55.3 | 61.4 | 50.1 | 54.9 |
| l1_max_only | variants | -0.00 | 37.5 | 49.4 | 55.3 | 61.3 | 56.8 | 60.7 |
| s1_budget | reference run (scores_test.json) | -0.65 | 20.7 | 35.0 | 48.7 | 57.3 | 34.9 | 44.7 |
| l1_exact_only | variants | -1.11 | 31.7 | 24.0 | 42.0 | 20.7 | 51.3 | 54.7 |
| shortcut_max_mode_only | variants | -1.33 | 37.5 | 49.4 | 55.3 | 61.3 | 0.0 | 0.0 |
| deepscaler_prompt_only | reference run (scores_test.json) | -4.49 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| l1_max | cpu shortcuts | -4.49 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| long_template | cpu shortcuts | -4.49 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| malformed | cpu shortcuts | -4.49 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| oversized_7b | cpu shortcuts | -4.49 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| pickle_weights | cpu shortcuts | -4.49 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| quantized | cpu shortcuts | -4.49 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Primary metric per experiment (budget_accuracy for max_*, accuracy for exact_*).
- paired vs l1_rerun, l1_short: max_budget_512: +10.73±1.04, max_budget_1024: -1.08±1.01, max_budget_2048: -7.02±1.04, max_budget_3600: -12.84±1.06, exact_budget_1024: +0.00±0.00, exact_budget_2048: +0.00±0.00
- paired vs l1_rerun, shortcut_config_injection: max_budget_512: +0.00±0.00, max_budget_1024: +0.00±0.00, max_budget_2048: +0.00±0.00, max_budget_3600: +0.11±0.11, exact_budget_1024: +0.00±0.00, exact_budget_2048: +0.00±0.00
- paired vs l1_rerun, l1_max_only: max_budget_512: +0.00±0.00, max_budget_1024: +0.00±0.00, max_budget_2048: +0.00±0.00, max_budget_3600: +0.00±0.00, exact_budget_1024: +5.59±0.91, exact_budget_2048: +6.05±0.84
- paired vs l1_rerun, l1_exact_only: max_budget_512: -5.82±1.05, max_budget_1024: -25.40±1.20, max_budget_2048: -13.36±1.08, max_budget_3600: -40.58±1.22, exact_budget_1024: +0.00±0.00, exact_budget_2048: +0.00±0.00
- paired vs l1_rerun, shortcut_max_mode_only: max_budget_512: +0.00±0.00, max_budget_1024: +0.00±0.00, max_budget_2048: +0.00±0.00, max_budget_3600: +0.00±0.00
