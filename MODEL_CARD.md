# Model Card: `Fozen-2`

- **Project**: Project Infinity (`Frozen/`)
- **Model Name**: `Fozen-2`
- **Default / Tier-1 Configuration (`fozen2-1m1m` / `fozen2-t1`)**: `1,098,033` slow structural + `1,023,072` living plastic = `2,121,105` total parameters
- **Progressive Growth Tiers**:
  - `fozen2-t2`: `3,327,213` slow + `3,398,544` plastic = `6,725,757` total parameters
  - `fozen2-t3`: `7,643,841` slow + `7,991,488` plastic = `15,635,329` total parameters
  - `fozen2-t4`: `14,740,653` slow + `15,533,040` plastic = `30,273,693` total parameters
- **Debug Preset**: `fozen2-nano` (`155,021` slow + `131,744` plastic = `286,765` total parameters)
- **Target Hardware**: Mobile ARM64 CPUs (`aarch64`, ARMv8 NEON + OpenMP), runnable on 8 GB RAM phones with `< 250 MB` total disk footprint using compact `FZN3` FP16 weight storage.
- **License**: Apache-2.0

## Intended Use
- On-device continual learning research, plateau-triggered progressive neural scaling (`Net2Wider` + `Net2Deeper`), fast streaming adaptation, anti-forgetting fine-tuning experiments, and compact English/Wikipedia modeling on phone hardware.

## Limitations
- At `2.1M`–`30.3M` total parameters, `Fozen-2` is an ultra-compact edge/continual-learning architecture, not a substitute for frontier 7B–70B general-purpose assistants.
- Factual recall and conversational quality depend directly on the curated English/Wikipedia corpus and SFT data supplied during training and fine-tuning.
