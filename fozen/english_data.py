"""Compact English grammar, greetings, and conversational dataset builder + BLiMP eval fetcher."""

from __future__ import annotations

import io
import json
import random
import re
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

from fozen.data import USER_AGENT, check_disk_headroom

BLIMP_SUITES = [
    "determiner_noun_agreement_1",
    "regular_plural_subject_verb_agreement_1",
    "anaphor_gender_agreement",
    "irregular_past_participle_verbs",
]


def _clean_ptb_spacing(text: str) -> str:
    text = re.sub(r"\s+([,.!?;:%])", r"\1", text)
    text = re.sub(r"\s+'(s|t|re|ve|ll|d|m)\b", r"'\1", text)
    text = re.sub(r"\bn\s+'\s*t\b", "n't", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def fetch_tinystories(out_path: str | Path, max_mb: float = 3.5, offset: int = 0) -> dict[str, object]:
    """Fetch bounded clean English stories directly via HTTP Range from TinyStoriesV2-GPT4-valid.txt."""
    out = Path(out_path)
    check_disk_headroom(out, min_free_mb=250)
    max_bytes = int(max_mb * 1024 * 1024)
    url = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
    end_byte = offset + max_bytes + 4096
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Range": f"bytes={offset}-{end_byte}"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8", errors="ignore")

    stories = [s.strip() for s in raw.split("<|endoftext|>") if len(s.strip()) >= 80]
    if len(stories) > 2:
        stories = stories[:-1]  # drop truncated trailing story at range boundary

    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    kept = 0
    with out.open("w", encoding="utf-8") as f:
        for s in stories:
            block = s + "\n\n"
            b = block.encode("utf-8")
            if written + len(b) > max_bytes:
                break
            f.write(block)
            written += len(b)
            kept += 1
    return {"out_path": str(out), "stories": kept, "mb": round(written / (1024 * 1024), 3)}


def fetch_smoltalk_conversations(
    out_txt_path: str | Path,
    out_sft_jsonl: str | Path,
    max_mb: float = 2.0,
    max_turns: int = 6,
    offset: int = 0,
) -> dict[str, object]:
    """Fetch clean everyday multi-turn English conversations from DailyDialog (train.zip, 1.85 MB)."""
    out_txt = Path(out_txt_path)
    out_sft = Path(out_sft_jsonl)
    check_disk_headroom(out_txt, min_free_mb=250)
    max_bytes = int(max_mb * 1024 * 1024)

    url = "https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/train.zip"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        zip_bytes = resp.read()

    written = 0
    conv_count = 0
    sft_count = 0
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_sft.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        raw_txt = zf.read("train/dialogues_train.txt").decode("utf-8", errors="ignore")

    lines = [ln.strip() for ln in raw_txt.splitlines() if "__eou__" in ln]
    with out_txt.open("w", encoding="utf-8") as ft, out_sft.open("w", encoding="utf-8") as fs:
        for ln in lines[offset:]:
            turns = [_clean_ptb_spacing(t) for t in ln.split("__eou__")]
            turns = [t for t in turns if t]
            if len(turns) < 2:
                continue
            turns = turns[:max_turns]
            formatted = []
            for idx, turn in enumerate(turns):
                role = "User" if (idx % 2 == 0) else "Assistant"
                formatted.append(f"{role}: {turn}")
            block = "\n".join(formatted) + "\n\n"
            b = block.encode("utf-8")
            if written + len(b) > max_bytes:
                break
            ft.write(block)
            written += len(b)
            conv_count += 1

            for idx in range(0, len(turns) - 1, 2):
                fs.write(
                    json.dumps(
                        {"prompt": turns[idx], "response": turns[idx + 1]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                sft_count += 1

    return {
        "out_txt": str(out_txt),
        "out_sft": str(out_sft),
        "conversations": conv_count,
        "sft_pairs": sft_count,
        "mb": round(written / (1024 * 1024), 3),
    }


def fetch_blimp_eval(out_jsonl: str | Path, per_suite: int = 50) -> dict[str, object]:
    """Fetch held-out BLiMP minimal-pair English grammar evaluation benchmark from GitHub JSONL."""
    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for suite in BLIMP_SUITES:
        url = f"https://raw.githubusercontent.com/alexwarstadt/blimp/master/data/{suite}.jsonl"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                lines = resp.read().decode("utf-8", errors="ignore").splitlines()
        except Exception as exc:
            print(f"[blimp] warning fetching {suite}: {exc}")
            continue
        for line in lines[:per_suite]:
            if not line.strip():
                continue
            r = json.loads(line)
            good = str(r.get("sentence_good", "")).strip()
            bad = str(r.get("sentence_bad", "")).strip()
            if good and bad:
                records.append({"suite": suite, "good": good, "bad": bad})

    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"out_path": str(out), "pairs": len(records)}


def build_grammar_and_greetings_curriculum(
    out_txt_path: str | Path,
    out_sft_jsonl: str | Path,
    seed: int = 42,
) -> dict[str, int | str]:
    """Generate structured English grammar lessons, greetings, and multi-turn conversation pairs."""
    rng = random.Random(seed)
    greetings = [
        ("Hello!", "Hello! How are you doing today?"),
        ("Hi there!", "Hi! It is great to talk with you. How can I help today?"),
        ("Hey!", "Hey there! What is on your mind today?"),
        ("Good morning!", "Good morning! I hope your day is off to a great start."),
        ("Good afternoon!", "Good afternoon! How is your day going so far?"),
        ("Good evening!", "Good evening! How was your day today?"),
        ("How are you?", "I am doing well, thank you for asking! How are you feeling today?"),
        ("How is it going?", "Everything is going smoothly! How are things going for you?"),
        ("What is your name?", "I am Fozen-2, an adaptive AI assistant built for Project Infinity."),
        ("Who made you?", "I am Fozen-2, part of Project Infinity, designed with plastic brain-like neurons."),
        ("Nice to meet you!", "Nice to meet you too! I look forward to chatting and learning with you."),
        ("Thank you!", "You are very welcome! Let me know anytime you need help."),
        ("Thanks so much!", "Happy to help! Feel free to ask anything else."),
        ("Goodbye!", "Goodbye! Have a wonderful rest of your day."),
        ("See you later!", "See you later! Take care and come back anytime."),
        ("Good night!", "Good night! Sleep well and have a peaceful rest."),
        ("Can you help me?", "Of course! Tell me what you are working on and we can solve it together."),
        ("Sorry for the mistake.", "No problem at all! Making mistakes is part of learning."),
        ("I am tired today.", "It sounds like you could use some rest. Take a short break and drink some water."),
        ("I feel happy today!", "That is wonderful to hear! What made your day so good?"),
    ]

    # Grammar agreement templates (pronouns, tense, articles, questions, polite corrections)
    subjects_sg = ["She", "He", "The student", "My friend", "The scientist", "This model", "A teacher"]
    subjects_pl = ["They", "We", "The students", "My friends", "Scientists", "These models", "Teachers"]
    verbs_pair = [
        ("reads", "read", "is reading", "was reading", "will read"),
        ("writes", "write", "is writing", "was writing", "will write"),
        ("learns", "learn", "is learning", "was learning", "will learn"),
        ("speaks", "speak", "is speaking", "was speaking", "will speak"),
        ("studies", "study", "is studying", "was studying", "will study"),
        ("helps", "help", "is helping", "was helping", "will help"),
        ("builds", "build", "is building", "was building", "will build"),
    ]
    objects = [
        "clear English sentences every morning.",
        "a useful guide for beginners.",
        "careful questions during class.",
        "new words and proper grammar.",
        "better ideas with patience and focus.",
    ]
    articles_nouns = [
        ("an", "apple"), ("an", "idea"), ("an", "hour"), ("an", "example"), ("an", "umbrella"),
        ("a", "book"), ("a", "university"), ("a", "question"), ("a", "friend"), ("a", "sentence"),
    ]

    prose_blocks: list[str] = []
    sft_pairs: list[dict[str, str]] = []

    # 1. Multiply clean greeting & multi-turn templates with natural variations
    user_names = ["Alex", "Sam", "Maya", "Liam", "Nora", "Jordan", "Tariq", "Elena"]
    topics = ["science", "reading", "music", "coding", "English grammar", "history", "learning"]
    for _ in range(12):
        for p, r in greetings:
            sft_pairs.append({"prompt": p, "response": r})
            prose_blocks.append(f"User: {p}\nAssistant: {r}")

    for name in user_names:
        for topic in topics:
            p1 = f"Hi, my name is {name}."
            r1 = f"Hello {name}! It is nice to meet you. What would you like to talk about today?"
            p2 = f"I want to practice {topic} with you."
            r2 = f"That sounds great, {name}! Let us explore {topic} step by step together."
            sft_pairs.append({"prompt": p1, "response": r1})
            sft_pairs.append({"prompt": f"{p1}\nAssistant: {r1}\nUser: {p2}", "response": r2})
            sft_pairs.append({"prompt": f"My name is {name}.\nAssistant: Nice to meet you, {name}!\nUser: What is my name?", "response": f"Your name is {name}!"})
            sft_pairs.append({"prompt": p2, "response": f"That sounds great! Let us explore {topic} step by step together."})
            prose_blocks.append(f"User: {p1}\nAssistant: {r1}\nUser: {p2}\nAssistant: {r2}")

    # 2. Grammar & agreement drills + conversational Q&A corrections
    for sg in subjects_sg:
        for v_sg, v_pl, v_prog_sg, v_past_sg, v_fut in verbs_pair:
            obj = rng.choice(objects)
            s1 = f"{sg} {v_sg} {obj}"
            s2 = f"{sg} {v_prog_sg} {obj}"
            s3 = f"{sg} {v_past_sg} {obj}"
            s4 = f"{sg} {v_fut} {obj}"
            prose_blocks.append(f"{s1} {s2} {s3} {s4}")
            sft_pairs.append({
                "prompt": f"Fix the grammar: '{sg} {v_pl} {obj}'",
                "response": f"The correct sentence is: '{s1}'",
            })

    for pl in subjects_pl:
        for _, v_pl, _, _, v_fut in verbs_pair:
            obj = rng.choice(objects)
            s_present = f"{pl} {v_pl} {obj}"
            s_were = f"{pl} were happy when they finished {obj}"
            s_are = f"{pl} are ready to practice today."
            s_fut = f"{pl} {v_fut} {obj}"
            prose_blocks.append(f"{s_present} {s_are} {s_were} {s_fut}")
            sft_pairs.append({
                "prompt": f"Is '{pl} are ready' grammatically correct?",
                "response": f"Yes, '{pl} are ready' uses the plural verb 'are' to match '{pl}'.",
            })

    for art, noun in articles_nouns:
        wrong_art = "a" if art == "an" else "an"
        sft_pairs.append({
            "prompt": f"Should I say '{wrong_art} {noun}' or '{art} {noun}'?",
            "response": f"Use '{art} {noun}' because of the starting sound of '{noun}'.",
        })
        prose_blocks.append(f"In English grammar, we say {art} {noun}, never {wrong_art} {noun}.")

    # Additional common English grammar Q&A
    grammar_qa = [
        ("What is the past tense of 'go'?", "The past tense of 'go' is 'went', as in 'She went to school yesterday.'"),
        ("What is the past tense of 'write'?", "The past tense of 'write' is 'wrote', and the past participle is 'written'."),
        ("When do I use 'there', 'their', and 'they're'?", "'There' indicates a place, 'their' shows possession, and 'they're' means 'they are'."),
        ("When do I use 'your' vs 'you're'?", "'Your' shows possession, such as 'your book', while 'you're' is short for 'you are'."),
        ("How do I ask a polite question in English?", "Start with 'Could you please', 'Would you mind', or 'May I ask' followed by a clear request."),
        ("How do I greet someone politely in the morning?", "You can say 'Good morning! How are you doing today?' or 'Hello! Nice to see you this morning.'"),
        ("Fix this sentence: 'He don't like apples.'", "The correct sentence is: 'He does not like apples.' or 'He doesn't like apples.'"),
        ("Fix this sentence: 'They was waiting for me.'", "The correct sentence is: 'They were waiting for me.'"),
        ("Fix this sentence: 'Me and him went home.'", "The correct sentence is: 'He and I went home.'"),
        ("What is a complete English sentence?", "A complete sentence needs a subject and a predicate verb expressing a full thought, starting with a capital letter and ending with punctuation."),
    ]
    for _ in range(8):
        for p, r in grammar_qa:
            sft_pairs.append({"prompt": p, "response": r})
            prose_blocks.append(f"User: {p}\nAssistant: {r}")

    rng.shuffle(prose_blocks)
    rng.shuffle(sft_pairs)

    out_txt = Path(out_txt_path)
    out_sft = Path(out_sft_jsonl)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_sft.parent.mkdir(parents=True, exist_ok=True)

    out_txt.write_text("\n\n".join(prose_blocks) + "\n", encoding="utf-8")
    with out_sft.open("w", encoding="utf-8") as f:
        for item in sft_pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {"prose_blocks": len(prose_blocks), "sft_pairs": len(sft_pairs)}
