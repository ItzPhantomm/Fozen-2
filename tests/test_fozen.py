"""End-to-end automated unit & integration tests for Fozen-2."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fozen.cli import main as cli_main
from fozen.config import get_preset
from fozen.data import DataSource, generate_wiki_sft_from_text, load_sft_pairs, prepare_shards
from fozen.finetuner import FinetuneConfig, finetune_model
from fozen.native import FozenModel
from fozen.sleep import run_sleep
from fozen.tokenizer import FozenTokenizer
from fozen.trainer import TrainConfig, train_model


class TestFozen2(unittest.TestCase):
    def test_param_counts_1m1m(self) -> None:
        m = FozenModel(get_preset("fozen2-1m1m"), seed=1)
        counts = m.param_counts()
        self.assertGreaterEqual(counts["slow_params"], 950_000)
        self.assertLessEqual(counts["slow_params"], 1_150_000)
        self.assertGreaterEqual(counts["plastic_params"], 950_000)
        self.assertLessEqual(counts["plastic_params"], 1_150_000)
        self.assertEqual(counts["total_params"], counts["slow_params"] + counts["plastic_params"])

    def test_progressive_growth_and_compact_fp16(self) -> None:
        c1 = get_preset("fozen2-t1")
        c1.vocab_size = 256
        m1 = FozenModel(c1, seed=11)
        x = np.arange(16, dtype=np.uint16).reshape(2, 8) % 256
        y = ((np.arange(16, dtype=np.int32).reshape(2, 8) + 1) % 256)
        m1.train_batch(x, y, lr=3e-3)
        ev1 = m1.eval_batch(x, y)

        c2 = get_preset("fozen2-t2")
        c2.vocab_size = 256
        m2 = m1.grow_to(c2, seed=22)
        ev2 = m2.eval_batch(x, y)
        self.assertLess(abs(ev1["lm_loss"] - ev2["lm_loss"]), 1e-3)
        self.assertGreater(m2.param_counts()["total_params"], m1.param_counts()["total_params"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "grown_fp16.fzn"
            m2.save(p, compact_fp16=True)
            m3 = FozenModel.load(p)
            avg_nll, _ = m3.score_sequence([1, 2, 3, 4, 5])
            self.assertTrue(np.isfinite(avg_nll))

    def test_tokenizer_utf8_roundtrip(self) -> None:
        sample = [
            "# Neuroplasticity\nNeuroplasticity is the ability of neural networks in the brain to change.",
            "Code sample: def fozen_step(x): return x * 0.35 + 1.0 # 100% UTF-8!",
        ]
        tok = FozenTokenizer.train(sample, vocab_size=512)
        self.assertLessEqual(tok.vocab_size, 512)
        for s in sample:
            ids = tok.encode(s, add_bos=True, add_eos=True)
            decoded = tok.decode(ids, skip_special_tokens=True)
            self.assertEqual(decoded, s)

    def test_pipeline_train_finetune_sleep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wiki_txt = root / "wiki.txt"
            extra_txt = root / "notes.txt"
            wiki_articles = "\n\n".join(
                f"# Topic {i}\nTopic {i} is an important scientific concept in Project Infinity and brain plasticity number {i}."
                for i in range(40)
            )
            wiki_txt.write_text(wiki_articles, encoding="utf-8")
            extra_txt.write_text("Project Infinity builds Fozen-2 with slow and plastic neurons.\n\n" * 15, encoding="utf-8")

            shards_dir = root / "shards"
            meta = prepare_shards(
                [
                    DataSource(name="wiki", path=str(wiki_txt), weight=1.0),
                    DataSource(name="notes", path=str(extra_txt), weight=1.0),
                ],
                out_dir=shards_dir,
                vocab_size=512,
                val_ratio=0.1,
            )
            self.assertGreater(meta["train_tokens"], 500)

            ckpt_path = root / "ckpt" / "nano.fzn"
            train_res = train_model(
                TrainConfig(
                    data_dir=str(shards_dir),
                    out_path=str(ckpt_path),
                    preset="fozen2-nano",
                    steps=30,
                    batch_size=4,
                    seq_len=32,
                    lr=4e-3,
                    warmup_steps=5,
                    eval_every=15,
                    save_every=30,
                ),
                verbose=False,
            )
            self.assertLess(
                train_res["final_val"]["val_lm_loss"],
                train_res["init_val"]["val_lm_loss"],
            )

            # Generate SFT pairs from wiki text and verify -100 masking
            sft_path = root / "wiki_sft.jsonl"
            n_pairs = generate_wiki_sft_from_text(wiki_txt, sft_path, max_pairs=20)
            self.assertGreaterEqual(n_pairs, 10)
            tok = FozenTokenizer.load(shards_dir / "tokenizer.json")
            sx, sy = load_sft_pairs(sft_path, tok, seq_len=48)
            self.assertTrue(np.any(sy == -100))
            self.assertTrue(np.any(sy >= 0))

            # Plastic fine-tuning must keep slow_norm fixed while reducing SFT loss
            m_before = FozenModel.load(ckpt_path)
            slow_before = m_before.layer_stats()["slow_norm"]

            ft_ckpt = root / "ckpt" / "nano_ft.fzn"
            ft_rep = finetune_model(
                FinetuneConfig(
                    ckpt_path=str(ckpt_path),
                    data_path=str(sft_path),
                    out_path=str(ft_ckpt),
                    replay_dir=str(shards_dir),
                    mode="plastic",
                    steps=25,
                    batch_size=4,
                    seq_len=48,
                    lr=5e-3,
                    replay_ratio=0.5,
                ),
                verbose=False,
            )
            self.assertLess(ft_rep["sft_loss_after"], ft_rep["sft_loss_before"])
            self.assertAlmostEqual(ft_rep["layer_stats"]["slow_norm"], slow_before, places=4)
            self.assertGreater(ft_rep["layer_stats"]["plastic_norm"], 0.0)

            # Live reward + sleep consolidation + reload parity
            m_live = FozenModel.load(ft_ckpt)
            for t in [10, 20, 30, 40, 50]:
                m_live.forward_token(t, reward_signal=0.6, plastic_update=True)
            m_live.apply_reward(0.8)
            m_live.save(ft_ckpt)

            sleep_res = run_sleep(ft_ckpt, anchor_dir=shards_dir, alpha_transfer=0.1, omega_gain=0.8, replay_lr=0.0)
            self.assertGreater(sleep_res["avg_omega"], 0.0)
            m_reloaded = FozenModel.load(ft_ckpt)
            l1, _, _ = m_reloaded.forward_token(12, plastic_update=False)
            self.assertTrue(np.all(np.isfinite(l1)))

    def test_cli_info(self) -> None:
        rc = cli_main(["info"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
