# Fozen-2 (`Project-Infinity / Frozen`)

**Fozen-2** is a lightweight, phone-native hybrid AI architecture combining **~1.1M slow structural parameters** with **~1.0M living plastic synaptic parameters** (`fozen2-1m1m` / `fozen2-t1`: `1,098,033` slow + `1,023,072` plastic = `2,121,105` total), with plateau-triggered progressive scaling up to `fozen2-t4` (`30.3M` total).

Instead of treating inference weights as permanently frozen and relying on $O(N^2)$ attention caches, `Fozen-2` combines modern efficiency upgrades (**Factorized Embeddings**, **SwiGLU k-WTA FFN**, **QK-Norm**, **Value Residuals**) with biological **three-factor neuromodulated Oja plasticity**, **4×4 block metaplasticity ($\Omega$)**, **3:1 Liquid Plastic State-Space (LPSS) + Hippocampal Landmark Attention**, **Net2Wider/Net2Deeper progressive growth**, and **sleep consolidation** on mobile ARM64 CPUs.

## Quick Start (On-Device ARM64 / Linux)

### 1. Build Native C++20 ARM NEON + OpenMP Core
```bash
chmod +x engine/build.sh
./engine/build.sh
```
*(Or manually via CMake: `cmake -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_VERSION=6.17.0 -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release && cmake --build engine/build -j8 && ctest --test-dir engine/build --output-on-failure`.)*

### 2. Prepare English + Wikipedia Corpus & Shards
```bash
python3 -m fozen.cli prepare-english --stories-mb 3.5 --smoltalk-mb 2.0 --vocab-size 2048
# Or pull Wikipedia / custom sources separately:
python3 -m fozen.cli fetch-wiki --max-mb 15 --lang simple --out data/wiki_raw.txt
python3 -m fozen.cli add-source --name wiki --path data/wiki_raw.txt --weight 1.0
python3 -m fozen.cli prepare-data --manifest data/sources.json --out-dir data/shards
```

### 3. Progressive Training (`Net2Wider + Net2Deeper` on Plateau)
```bash
python3 -m fozen.cli grow-train \
  --data-dir data/english_shards \
  --out-dir checkpoints/progressive \
  --start-tier fozen2-t1 --max-tier fozen2-t3 \
  --steps 360 --batch-size 16 --seq-len 128
```
*(Or fixed-tier pretraining via `python3 -m fozen.cli train --data-dir data/shards --preset fozen2-1m1m --out checkpoints/fozen2.fzn`.)*

### 4. Anti-Forgetting Fine-Tuning, Sleep Consolidation & Evaluation
```bash
python3 -m fozen.cli finetune --ckpt checkpoints/progressive/fozen2_latest.fzn --data data/english_sft.jsonl --replay-dir data/english_shards --mode hybrid --out checkpoints/fozen2_chat.fzn
python3 -m fozen.cli sleep --ckpt checkpoints/fozen2_chat.fzn --anchor-dir data/english_shards --out checkpoints/fozen2_final.fzn
python3 -m fozen.cli eval-english --ckpt checkpoints/fozen2_final.fzn --tokenizer data/english_shards/tokenizer.json --blimp data/eval/blimp_eval.jsonl
```

### 5. Interactive Plastic Chat & Benchmarks
```bash
python3 -m fozen.cli chat --ckpt checkpoints/fozen2_final.fzn --quantize --telemetry
python3 -m fozen.cli bench --suite all
```

## Progressive Scaling Presets (`fozen/config.py`)
- `fozen2-1m1m` / `fozen2-t1`: `2,121,105` total (`1,098,033` slow + `1,023,072` plastic)
- `fozen2-t2`: `6,725,757` total (`3,327,213` slow + `3,398,544` plastic)
- `fozen2-t3`: `15,635,329` total (`7,643,841` slow + `7,991,488` plastic)
- `fozen2-t4`: `30,273,693` total (`14,740,653` slow + `15,533,040` plastic)
- `fozen2-nano`: `286,765` total (`155,021` slow + `131,744` plastic, unit-test/debug preset)

## Directory Layout
- `engine/`: C++20 + ARMv8 NEON (`arm_neon.h`) + OpenMP forward/backward/growth/plasticity engine (`libfozen.so` & `fozen-cli`).
- `fozen/`: Python orchestration (`config.py`, `native.py`, `tokenizer.py`, `data.py`, `english_data.py`, `trainer.py`, `grow.py`, `finetuner.py`, `sleep.py`, `baseline.py`, `cli.py`).
- `benchmarks/`: Reproducible continual-learning, long-context memory/speed, sleep, and BLiMP English benchmarks.
- `tests/`: Automated C++ kernel/gradient/growth verification and Python end-to-end tests.

## License
Apache-2.0
