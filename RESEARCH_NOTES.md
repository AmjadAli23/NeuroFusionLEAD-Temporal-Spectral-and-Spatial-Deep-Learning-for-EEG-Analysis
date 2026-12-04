# Research notes and limitations

- Study question: Alzheimer's disease (AD) versus Healthy EEG classification.
- Dataset: 48 subjects split into disjoint Train/Validation/Test participant groups, 19 channels, 100 time samples per segment, 50 and 100 Hz sampling rates.
- Current pipeline treats EEG as preprocessed; it does **not** filter eye blinks, muscular artifacts, movement artifacts, or automatically verify diagnostic labels.
- Sampling-rate embedding and band-aware FFT account for nominal sample rate, but do not remove differences in segment durations or acquisition source.
- The graph adjacency reflects physical electrode-neighbor proximity, **not** measured brain functional connectivity.
- Integrated Gradients to the AD logit uses a zero baseline in normalized input space; evaluate its robustness to alternative baselines and sampling conditions.
- Fusion gate weights represent model mixing weights, not causal percentage contributions.
- Publish real measured results only. Architecture illustration is schematic, not a trained output or proof of clinical performance.
- Suggested follow-up: baseline comparison, branch ablation, subject-grouped cross-validation, source-artifact checks, and truly independent clinical cohort testing.
