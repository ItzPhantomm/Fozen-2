"""Wikipedia & modular multi-source data pipeline with disk-safety caps."""

from __future__ import annotations

import bz2
import hashlib
import json
import re
import shutil
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from fozen.tokenizer import BOS_ID, EOS_ID, SEP_ID, FozenTokenizer

USER_AGENT = "Fozen-2-ProjectInfinity/0.1 (mobile-ai-research)"

DEFAULT_WIKI_TOPICS = [
    "Artificial intelligence",
    "Human brain",
    "Neuroplasticity",
    "Synaptic plasticity",
    "Machine learning",
    "Neural network",
    "Physics",
    "Mathematics",
    "Computer science",
    "Biology",
    "Chemistry",
    "Astronomy",
    "Solar System",
    "Earth",
    "Evolution",
    "History of science",
    "Electricity",
    "Algorithm",
    "Python (programming language)",
    "Operating system",
]


@dataclass
class DataSource:
    name: str
    path: str
    weight: float = 1.0
    kind: str = "text"  # "text" | "jsonl"


def check_disk_headroom(target_path: Path, min_free_mb: int = 250) -> float:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target_path.parent)
    free_mb = usage.free / (1024 * 1024)
    if free_mb < min_free_mb:
        raise RuntimeError(
            f"Low disk headroom ({free_mb:.1f} MB free < {min_free_mb} MB floor). "
            "Free space or lower --max-mb before downloading more data."
        )
    return free_mb


def clean_wiki_text(text: str) -> str:
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [ln.strip() for ln in text.splitlines()]
    # Drop empty section headings with no following content or stub lines
    cleaned = "\n".join(ln for ln in lines if not ln.startswith("== External links") and not ln.startswith("== References"))
    return cleaned.strip()


def _wiki_api_get(lang: str, params: dict[str, str], timeout: int = 15) -> dict:
    base = f"https://{lang}.wikipedia.org/w/api.php"
    query = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    req = urllib.request.Request(f"{base}?{query}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _hf_wiki_rows(lang: str, offset: int, length: int = 100, timeout: int = 20) -> list[dict]:
    config = f"20231101.{lang}"
    url = (
        "https://datasets-server.huggingface.co/rows?"
        + urllib.parse.urlencode(
            {
                "dataset": "wikimedia/wikipedia",
                "config": config,
                "split": "train",
                "offset": str(offset),
                "length": str(length),
            }
        )
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [item["row"] for item in data.get("rows", []) if isinstance(item, dict) and "row" in item]


def fetch_wikipedia_api(
    out_path: str | Path,
    max_mb: float = 10.0,
    lang: str = "simple",
    topics: Optional[list[str]] = None,
    min_chars: int = 220,
    min_free_mb: int = 250,
    sleep_s: float = 0.2,
    offset: int = 0,
    source: str = "auto",
) -> dict[str, int | float | str]:
    """Stream plain-text Wikipedia articles up to max_mb via HF dataset API or MediaWiki API."""
    out = Path(out_path)
    free_mb = check_disk_headroom(out, min_free_mb=min_free_mb)
    cap_mb = min(max_mb, max(0.5, free_mb - min_free_mb))
    max_bytes = int(cap_mb * 1024 * 1024)

    seen_titles: set[str] = set()
    written_bytes = 0
    article_count = 0
    used_source = source

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        # Primary fast path: HuggingFace wikimedia/wikipedia clean rows (100 articles per request)
        if source in ("auto", "hf") and not topics:
            cur_offset = max(0, offset)
            stalls = 0
            while written_bytes < max_bytes and stalls < 3:
                try:
                    rows = _hf_wiki_rows(lang, offset=cur_offset, length=100)
                except Exception as exc:
                    stalls += 1
                    if used_source == "auto" and article_count == 0:
                        used_source = "mediawiki"
                        break
                    print(f"[wiki] HF fetch warning at offset {cur_offset}: {exc}")
                    time.sleep(0.5)
                    continue
                if not rows:
                    break
                used_source = "hf"
                cur_offset += len(rows)
                for row in rows:
                    title = str(row.get("title", "")).strip()
                    txt = clean_wiki_text(str(row.get("text", "")))
                    if not title or title in seen_titles or len(txt) < min_chars:
                        continue
                    seen_titles.add(title)
                    block = f"# {title}\n{txt}\n\n"
                    b = block.encode("utf-8")
                    if written_bytes + len(b) > max_bytes:
                        if article_count == 0:
                            f.write(block[:max_bytes].decode("utf-8", errors="ignore"))
                            written_bytes = max_bytes
                            article_count += 1
                        else:
                            written_bytes = max_bytes
                        break
                    f.write(block)
                    written_bytes += len(b)
                    article_count += 1
                time.sleep(sleep_s)

        # Fallback or explicit topic search via MediaWiki Action API
        if (used_source == "mediawiki" or topics) and written_bytes < max_bytes:
            used_source = "mediawiki"
            seed_topics = list(topics) if topics else list(DEFAULT_WIKI_TOPICS)
            for i in range(0, len(seed_topics), 5):
                if written_bytes >= max_bytes:
                    break
                batch = seed_topics[i : i + 5]
                try:
                    data = _wiki_api_get(
                        lang,
                        {
                            "action": "query",
                            "titles": "|".join(batch),
                            "prop": "extracts",
                            "exlimit": "20",
                            "explaintext": "1",
                            "redirects": "1",
                        },
                    )
                except Exception as exc:
                    print(f"[wiki] warning fetching seed batch {batch}: {exc}")
                    continue
                for pg in data.get("query", {}).get("pages", []):
                    title = pg.get("title", "").strip()
                    txt = clean_wiki_text(pg.get("extract", ""))
                    if not title or title in seen_titles or len(txt) < min_chars:
                        continue
                    seen_titles.add(title)
                    block = f"# {title}\n{txt}\n\n"
                    b = block.encode("utf-8")
                    if written_bytes + len(b) > max_bytes:
                        written_bytes = max_bytes
                        break
                    f.write(block)
                    written_bytes += len(b)
                    article_count += 1
                time.sleep(max(0.5, sleep_s))

            stalls = 0
            while written_bytes < max_bytes and stalls < 4 and not topics:
                try:
                    data = _wiki_api_get(
                        lang,
                        {
                            "action": "query",
                            "generator": "random",
                            "grnnamespace": "0",
                            "grnlimit": "10",
                            "prop": "extracts",
                            "exlimit": "10",
                            "explaintext": "1",
                        },
                    )
                except Exception as exc:
                    stalls += 1
                    print(f"[wiki] warning during random batch: {exc}")
                    time.sleep(1.0 * stalls)
                    continue
                added = 0
                for pg in data.get("query", {}).get("pages", []):
                    title = pg.get("title", "").strip()
                    txt = clean_wiki_text(pg.get("extract", ""))
                    if not title or title in seen_titles or len(txt) < min_chars:
                        continue
                    seen_titles.add(title)
                    block = f"# {title}\n{txt}\n\n"
                    b = block.encode("utf-8")
                    if written_bytes + len(b) > max_bytes:
                        written_bytes = max_bytes
                        break
                    f.write(block)
                    written_bytes += len(b)
                    article_count += 1
                    added += 1
                stalls = 0 if added > 0 else stalls + 1
                time.sleep(max(0.5, sleep_s))

    actual_bytes = out.stat().st_size if out.exists() else 0
    return {
        "out_path": str(out),
        "lang": lang,
        "source": used_source,
        "articles": article_count,
        "bytes": actual_bytes,
        "mb": round(actual_bytes / (1024 * 1024), 3),
    }


def extract_local_wikipedia_dump(
    dump_path: str | Path,
    out_path: str | Path,
    max_mb: float = 50.0,
    min_chars: int = 200,
) -> dict[str, int | float | str]:
    """Stream-extract clean plain text from local .xml, .xml.bz2, .jsonl, or .txt Wikipedia dump."""
    src = Path(dump_path)
    out = Path(out_path)
    check_disk_headroom(out, min_free_mb=250)
    max_bytes = int(max_mb * 1024 * 1024)
    written = 0
    articles = 0
    out.parent.mkdir(parents=True, exist_ok=True)

    opener = bz2.open if src.suffix == ".bz2" else open
    with out.open("w", encoding="utf-8") as fout:
        if src.name.endswith(".jsonl") or src.name.endswith(".jsonl.bz2"):
            with opener(src, "rt", encoding="utf-8", errors="ignore") as fin:
                for line in fin:
                    if written >= max_bytes:
                        break
                    obj = json.loads(line)
                    title = str(obj.get("title", "Article")).strip()
                    text = clean_wiki_text(str(obj.get("text", "")))
                    if len(text) < min_chars:
                        continue
                    block = f"# {title}\n{text}\n\n"
                    fout.write(block)
                    written += len(block.encode("utf-8"))
                    articles += 1
        elif ".xml" in src.name:
            with opener(src, "rb") as fin:
                for event, elem in ET.iterparse(fin, events=("end",)):
                    if elem.tag.endswith("page"):
                        title = elem.findtext("./{*}title", default="")
                        text = elem.findtext("./{*}revision/{*}text", default="")
                        elem.clear()
                        if title.startswith("Wikipedia:") or text.lower().startswith("#redirect"):
                            continue
                        # Strip basic wiki markup
                        text = re.sub(r"\{\{[^}]*\}\}", "", text)
                        text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", text)
                        text = re.sub(r"'{2,}", "", text)
                        text = clean_wiki_text(text)
                        if len(text) >= min_chars:
                            block = f"# {title}\n{text}\n\n"
                            fout.write(block)
                            written += len(block.encode("utf-8"))
                            articles += 1
                        if written >= max_bytes:
                            break
        else:
            with opener(src, "rt", encoding="utf-8", errors="ignore") as fin:
                for chunk in iter(lambda: fin.read(65536), ""):
                    if written >= max_bytes:
                        break
                    fout.write(chunk)
                    written += len(chunk.encode("utf-8"))
                    articles += chunk.count("\n\n")

    return {"out_path": str(out), "articles": articles, "mb": round(written / (1024 * 1024), 3)}


def save_sources_manifest(manifest_path: str | Path, sources: list[DataSource]) -> None:
    p = Path(manifest_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([asdict(s) for s in sources], indent=2), encoding="utf-8")


def load_sources_manifest(manifest_path: str | Path) -> list[DataSource]:
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return [DataSource(**item) for item in raw]


def _iter_source_docs(src: DataSource) -> Iterable[str]:
    p = Path(src.path)
    if p.is_dir():
        files = sorted(list(p.rglob("*.txt")) + list(p.rglob("*.md")) + list(p.rglob("*.jsonl")))
    else:
        files = [p]
    for fp in files:
        if fp.suffix == ".jsonl" or src.kind == "jsonl":
            with fp.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    txt = obj.get("text") or obj.get("content") or ""
                    if not txt and "prompt" in obj and "response" in obj:
                        txt = f"User: {obj['prompt']}\nAssistant: {obj['response']}"
                    if txt:
                        yield str(txt)
        else:
            text = fp.read_text(encoding="utf-8", errors="ignore")
            for doc in text.split("\n\n"):
                d = doc.strip()
                if d:
                    yield d


def prepare_shards(
    sources: list[DataSource],
    out_dir: str | Path,
    vocab_size: int = 512,
    val_ratio: float = 0.05,
    tokenizer_path: Optional[str | Path] = None,
    dedup: bool = True,
) -> dict[str, object]:
    """Mix weighted sources, fit or load byte-BPE tokenizer, and write compact uint16 shards."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    check_disk_headroom(out / "train.bin", min_free_mb=200)

    seen_hashes: set[bytes] = set()
    docs: list[str] = []
    for src in sources:
        src_docs = list(_iter_source_docs(src))
        repeats = max(1, int(round(src.weight)))
        for _ in range(repeats):
            for d in src_docs:
                if dedup and repeats == 1:
                    h = hashlib.blake2b(d.encode("utf-8"), digest_size=12).digest()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                docs.append(d)

    if not docs:
        raise ValueError("No documents found across configured sources.")

    tok_file = Path(tokenizer_path) if tokenizer_path else (out / "tokenizer.json")
    if tokenizer_path and tok_file.exists():
        tok = FozenTokenizer.load(tok_file)
    else:
        tok = FozenTokenizer.train(docs, vocab_size=vocab_size)
        tok.save(out / "tokenizer.json")

    # Deterministic shuffle for clean train/val split
    rng = np.random.default_rng(42)
    order = rng.permutation(len(docs))
    n_val_docs = max(1, int(round(len(docs) * val_ratio))) if len(docs) > 10 else 1
    val_idx = set(order[:n_val_docs].tolist())

    train_ids: list[int] = []
    val_ids: list[int] = []
    batch_size = 512
    for start in range(0, len(docs), batch_size):
        chunk = docs[start : start + batch_size]
        encoded = tok.encode_batch(chunk)
        for offset, ids in enumerate(encoded):
            seq = [BOS_ID] + ids + [EOS_ID]
            if (start + offset) in val_idx:
                val_ids.extend(seq)
            else:
                train_ids.extend(seq)

    if not val_ids:
        split = max(1, int(len(train_ids) * 0.9))
        val_ids = train_ids[split:]
        train_ids = train_ids[:split]

    train_arr = np.asarray(train_ids, dtype=np.uint16)
    val_arr = np.asarray(val_ids, dtype=np.uint16)
    train_arr.tofile(out / "train.bin")
    val_arr.tofile(out / "val.bin")

    meta = {
        "vocab_size": tok.vocab_size,
        "tokenizer_path": str(out / "tokenizer.json"),
        "train_tokens": int(train_arr.size),
        "val_tokens": int(val_arr.size),
        "documents": len(docs),
        "sources": [asdict(s) for s in sources],
    }
    (out / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def format_sft_example(obj: dict) -> tuple[str, str]:
    if "messages" in obj and isinstance(obj["messages"], list):
        prompt_parts = []
        resp = ""
        for msg in obj["messages"]:
            role = msg.get("role", "user")
            content = str(msg.get("content", "")).strip()
            if role == "assistant":
                resp = content
            else:
                prompt_parts.append(f"{role.capitalize()}: {content}")
        prompt = "\n".join(prompt_parts) + "\nAssistant:"
        return prompt, resp

    if "prompt" in obj and "response" in obj:
        return f"User: {str(obj['prompt']).strip()}\nAssistant:", str(obj["response"]).strip()

    if "instruction" in obj and "output" in obj:
        inp = str(obj.get("input", "")).strip()
        p = f"User: {str(obj['instruction']).strip()}"
        if inp:
            p += f"\nContext: {inp}"
        p += "\nAssistant:"
        return p, str(obj["output"]).strip()

    raise ValueError(f"Unsupported SFT JSONL record keys: {list(obj.keys())}")


def load_sft_pairs(
    jsonl_path: str | Path,
    tok: FozenTokenizer,
    seq_len: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Load SFT JSONL into padded (inputs, targets) with -100 prompt loss masking."""
    inputs_list: list[list[int]] = []
    targets_list: list[list[int]] = []

    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            prompt_str, resp_str = format_sft_example(obj)
            p_ids = [BOS_ID] + tok.encode(prompt_str + " ") + [SEP_ID]
            r_ids = tok.encode(resp_str) + [EOS_ID]
            full = (p_ids + r_ids)[: seq_len + 1]
            if len(full) < 3:
                continue

            x = full[:-1]
            y = full[1:]
            # Mask prompt tokens before response starts
            mask_until = max(0, len(p_ids) - 1)
            masked_y = [(-100 if idx < mask_until else int(val)) for idx, val in enumerate(y)]

            pad_len = seq_len - len(x)
            if pad_len > 0:
                x = x + [0] * pad_len
                masked_y = masked_y + [-100] * pad_len
            inputs_list.append(x)
            targets_list.append(masked_y)

    if not inputs_list:
        raise ValueError(f"No valid SFT records found in {jsonl_path}")

    return np.asarray(inputs_list, dtype=np.uint16), np.asarray(targets_list, dtype=np.int32)


def generate_wiki_sft_from_text(wiki_txt: str | Path, out_jsonl: str | Path, max_pairs: int = 500) -> int:
    """Create factual summary Q&A SFT examples directly from ingested Wikipedia articles."""
    text = Path(wiki_txt).read_text(encoding="utf-8", errors="ignore")
    pairs: list[dict[str, str]] = []
    for block in text.split("\n\n"):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2 or not lines[0].startswith("# "):
            continue
        title = lines[0][2:].strip()
        body = " ".join(lines[1:])
        first_sent = body.split(". ")[0].strip()
        if len(first_sent) < 25:
            continue
        if not first_sent.endswith("."):
            first_sent += "."
        pairs.append({"prompt": f"What is {title}?", "response": first_sent})
        if len(pairs) >= max_pairs:
            break

    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    return len(pairs)
