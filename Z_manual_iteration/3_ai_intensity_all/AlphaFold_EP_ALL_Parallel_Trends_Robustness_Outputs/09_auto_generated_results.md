# AlphaFold EP / ALL parallel-trends and robustness analysis

Study generated from original ChatGPT robustness **monthly counts and AIPat scores**, rephased at AlphaFold release.
Event 2021-07-22; delayed-post date 2023-01-22; clean monthly post 2023-02-01; maturity cutoff 2025-02-28.
All regression coefficients are percentage points of AI-related application share; **not causal**.

## Main three-phase estimates (baseline OECD biotech)
sample                     comparison  n_pre  n_transition  n_post  post_effect_pp  post_p_value                           status
   ALL                    pooled_five     42            17      25       -0.994845  1.086449e-08 estimated_descriptive_not_causal
   ALL              vs_semiconductors     42            17      25        0.076971  5.689220e-01 estimated_descriptive_not_causal
   ALL             vs_pharmaceuticals     42            17      25        0.196177  1.564987e-01 estimated_descriptive_not_causal
   ALL vs_electrical_machinery_energy     42            17      25       -1.910063  4.243278e-09 estimated_descriptive_not_causal
   ALL      vs_engines_pumps_turbines     42            17      25       -0.766362  3.507859e-04 estimated_descriptive_not_causal
   ALL           vs_civil_engineering     42            17      25       -0.373370  3.310230e-02 estimated_descriptive_not_causal
    EP                    pooled_five     42            17      25        0.070430  7.834626e-01 estimated_descriptive_not_causal
    EP              vs_semiconductors     42            17      25        0.394538  3.506899e-01 estimated_descriptive_not_causal
    EP             vs_pharmaceuticals     42            17      25        0.449911  1.986121e-01 estimated_descriptive_not_causal
    EP vs_electrical_machinery_energy     42            17      25       -0.117231  7.328199e-01 estimated_descriptive_not_causal
    EP      vs_engines_pumps_turbines     42            17      25        0.772686  6.235626e-02 estimated_descriptive_not_causal
    EP           vs_civil_engineering     42            17      25       -0.955613  1.393086e-01 estimated_descriptive_not_causal

## Main clean pretrend slope tests
sample                     comparison  n_months  slope_pp_per_month  p_value    status
   ALL                    pooled_five        42           -0.003892 0.476352 estimated
   ALL              vs_semiconductors        42           -0.005884 0.162850 estimated
   ALL             vs_pharmaceuticals        42            0.000467 0.926092 estimated
   ALL vs_electrical_machinery_energy        42           -0.007206 0.234371 estimated
   ALL      vs_engines_pumps_turbines        42           -0.003530 0.474024 estimated
   ALL           vs_civil_engineering        42            0.000347 0.953776 estimated
    EP                    pooled_five        42           -0.005663 0.561288 estimated
    EP              vs_semiconductors        42           -0.006998 0.448538 estimated
    EP             vs_pharmaceuticals        42            0.008001 0.462864 estimated
    EP vs_electrical_machinery_energy        42           -0.003314 0.722105 estimated
    EP      vs_engines_pumps_turbines        42           -0.023000 0.061023 estimated
    EP           vs_civil_engineering        42           -0.045400 0.018023 estimated

## Joint pre-event event-study lead tests (8 leads where supported)
sample        comparison  n_pre_leads  joint_pre_p    status
   ALL       pooled_five            8 6.844065e-33 estimated
   ALL vs_semiconductors            8 2.603391e-12 estimated
    EP       pooled_five            8 7.757323e-31 estimated
    EP vs_semiconductors            8 4.153759e-19 estimated

## Notes
* Standard support: >=10 scored patents and >=50% AIPat coverage per field-month; robustness uses >=30 and >=80%.
* Excludes July 2021 and January 2023 mixed-status months due to monthly source resolution.
* Alternative WIPO biotech and no-overlap regressions are in the CSV files.
* Recent filing/EP phase lag may affect coverage; inspect phase and scoring-coverage audits.
* No evidence of AlphaFold-specific adoption or causal effects is directly observed.