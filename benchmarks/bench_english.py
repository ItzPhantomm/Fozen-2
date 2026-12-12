"""Objective English Grammar (BLiMP minimal pairs), Greeting, and Conversation evaluator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from fozen.native import FozenModel
from fozen.tokenizer import BOS_ID, EOS_ID, SEP_ID, FozenTokenizer

HELD_OUT_DIALOGUE_PAIRS = [
    ("User: Hello! How are you?\nAssistant: I am doing well, thank you! How can I help you today?",
     "User: Hello! How are you?\nAssistant: Apple banana table runs yesterday purple box."),
    ("User: Good morning!\nAssistant: Good morning! I hope you have a great day ahead.",
     "User: Good morning!\nAssistant: They was going morning yesterday never."),
    ("User: Thank you very much!\nAssistant: You are very welcome! Let me know if you need anything else.",
     "User: Thank you very much!\nAssistant: Welcomes the thank of from is."),
    ("User: Nice to meet you.\nAssistant: Nice to meet you too! What would you like to talk about?",
     "User: Nice to meet you.\nAssistant: Meeting you was an a the book."),
    ("User: Can you help me practice English?\nAssistant: Yes, of course! Let us practice clear grammar together.",
     "User: Can you help me practice English?\nAssistant: No help are is do can."),
    ("User: Goodbye, see you soon!\nAssistant: Goodbye! Take care and have a wonderful day.",
     "User: Goodbye, see you soon!\nAssistant: Hello morning yesterday running."),
    ("User: She goes to school every morning.\nAssistant: That sentence is grammatically correct.",
     "User: She go to school every morning.\nAssistant: That sentence is grammatically correct."),
    ("User: They were waiting outside the building.\nAssistant: Yes, 'were' agrees with the plural subject 'They'.",
     "User: They was waiting outside the building.\nAssistant: Yes, 'were' agrees with the plural subject 'They'."),
]


def evaluate_english_capabilities(
    ckpt_path: str | Path,
    tokenizer_path: str | Path,
    blimp_jsonl: Optional[str | Path] = None,
) -> dict[str, object]:
    model = FozenModel.load(ckpt_path)
    tok = FozenTokenizer.load(tokenizer_path)

    def score_text(txt: str) -> tuple[float, float]:
        ids = [BOS_ID] + tok.encode(txt) + [EOS_ID]
        return model.score_sequence(ids)

    # 1. BLiMP Grammar Minimal-Pair Accuracy
    blimp_results: dict[str, dict[str, float]] = {}
    blimp_total = 0
    blimp_correct = 0
    if blimp_jsonl and Path(blimp_jsonl).exists():
        by_suite: dict[str, list[int]] = {}
        with Path(blimp_jsonl).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                suite = str(rec.get("suite", "unknown"))
                _, lp_good = score_text(rec["good"])
                _, lp_bad = score_text(rec["bad"])
                win = 1 if lp_good > lp_bad else 0
                by_suite.setdefault(suite, []).append(win)
                blimp_total += 1
                blimp_correct += win
        for suite, wins in by_suite.items():
            blimp_results[suite] = {
                "pairs": len(wins),
                "acc": round(sum(wins) / max(1, len(wins)), 4),
            }

    # 2. Greeting & Conversational Discrimination Accuracy
    conv_wins = 0
    for good_d, bad_d in HELD_OUT_DIALOGUE_PAIRS:
        _, lp_g = score_text(good_d)
        _, lp_b = score_text(bad_d)
        if lp_g > lp_b:
            conv_wins += 1

    # 3. Live Multi-Prompt Generation Samples
    prompts = [
        "Hello!",
        "Good morning! How are you?",
        "What is your name?",
        "Fix the grammar: 'He go to school.'",
    ]
    samples = []
    for p in prompts:
        model.reset_fast_state()
        p_ids = [BOS_ID] + tok.encode(f"User: {p}\nAssistant: ") + [SEP_ID]
        out_ids, tel = model.generate(
            p_ids,
            max_new=36,
            temperature=0.60,
            top_k=30,
            min_p=0.07,
            rep_penalty=1.14,
            plastic_online=True,
            eos_id=EOS_ID,
            stop_tokens=[EOS_ID],
        )
        reply = tok.decode(out_ids, skip_special_tokens=True).split("User:")[0].strip()
        samples.append({"prompt": p, "reply": reply, "surprise": round(tel["surprise"], 3)})

    return {
        "checkpoint": str(ckpt_path),
        "params": model.param_counts(),
        "blimp_overall_acc": round(blimp_correct / max(1, blimp_total), 4) if blimp_total else None,
        "blimp_pairs": blimp_total,
        "blimp_suites": blimp_results,
        "greeting_dialogue_acc": round(conv_wins / len(HELD_OUT_DIALOGUE_PAIRS), 4),
        "greeting_dialogue_pairs": len(HELD_OUT_DIALOGUE_PAIRS),
        "samples": samples,
    }
