"""Unified CLI for Fozen-2 (Project Infinity / Frozen)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Optional

from fozen.config import PRESETS, get_preset
from fozen.data import (
    DataSource,
    extract_local_wikipedia_dump,
    fetch_wikipedia_api,
    generate_wiki_sft_from_text,
    load_sources_manifest,
    prepare_shards,
    save_sources_manifest,
)
from fozen.english_data import (
    build_grammar_and_greetings_curriculum,
    fetch_blimp_eval,
    fetch_smoltalk_conversations,
    fetch_tinystories,
)
from fozen.finetuner import FinetuneConfig, finetune_model
from fozen.grow import TIER_ORDER, ProgressiveConfig, run_progressive_training
from fozen.native import FozenModel
from fozen.sleep import run_sleep
from fozen.tokenizer import BOS_ID, EOS_ID, SEP_ID, FozenTokenizer
from fozen.trainer import TrainConfig, train_model


def _cmd_info(args: argparse.Namespace) -> None:
    usage = shutil.disk_usage(Path.cwd())
    print(f"Free disk: {usage.free / (1024 * 1024):.1f} MB")
    for name in PRESETS:
        cfg = get_preset(name)
        m = FozenModel(cfg, seed=1)
        counts = m.param_counts()
        print(
            f"- {name:12s}: slow={counts['slow_params']:>9,}  "
            f"plastic={counts['plastic_params']:>9,}  "
            f"total={counts['total_params']:>9,} "
            f"(syn={counts['plastic_synapses']:,}, omega={counts['omega_params']:,}, "
            f"lpss={counts['working_state_params']:,}, lm={counts['landmark_params']:,})"
        )


def _cmd_fetch_wiki(args: argparse.Namespace) -> None:
    if args.local_dump:
        res = extract_local_wikipedia_dump(args.local_dump, args.out, max_mb=args.max_mb)
    else:
        topics = [t.strip() for t in args.topics.split(",") if t.strip()] if args.topics else None
        res = fetch_wikipedia_api(
            args.out,
            max_mb=args.max_mb,
            lang=args.lang,
            topics=topics,
            offset=args.offset,
            source=args.source,
        )
    print(json.dumps(res, indent=2))


def _cmd_add_source(args: argparse.Namespace) -> None:
    mp = Path(args.manifest)
    sources = load_sources_manifest(mp) if mp.exists() else []
    sources = [s for s in sources if s.name != args.name]
    sources.append(DataSource(name=args.name, path=args.path, weight=args.weight, kind=args.kind))
    save_sources_manifest(mp, sources)
    print(f"Updated manifest {mp} with {len(sources)} source(s).")


def _cmd_prepare_data(args: argparse.Namespace) -> None:
    sources: list[DataSource] = []
    if args.manifest and Path(args.manifest).exists():
        sources.extend(load_sources_manifest(args.manifest))
    for i, sp in enumerate(args.sources or []):
        kind = "jsonl" if sp.endswith(".jsonl") else "text"
        sources.append(DataSource(name=f"src_{i}", path=sp, weight=1.0, kind=kind))
    if not sources:
        raise SystemExit("Provide --sources or --manifest with at least one existing data source.")
    meta = prepare_shards(
        sources=sources,
        out_dir=args.out_dir,
        vocab_size=args.vocab_size,
        val_ratio=args.val_ratio,
        tokenizer_path=args.tokenizer,
    )
    print(json.dumps(meta, indent=2))


def _cmd_make_wiki_sft(args: argparse.Namespace) -> None:
    n = generate_wiki_sft_from_text(args.wiki_txt, args.out, max_pairs=args.max_pairs)
    print(f"Generated {n} Wikipedia Q&A SFT examples -> {args.out}")


def _cmd_train(args: argparse.Namespace) -> None:
    tcfg = TrainConfig(
        data_dir=args.data_dir,
        out_path=args.out,
        preset=args.preset,
        resume_ckpt=args.resume,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        eval_every=args.eval_every,
        save_every=args.save_every,
        seed=args.seed,
        update_plastic_live=args.plastic_live,
    )
    res = train_model(tcfg, verbose=True)
    print(
        f"Training finished in {res['elapsed_s']}s "
        f"(avg {res['avg_tok_s']:,.0f} tok/s), best_val_loss={res['best_val_loss']:.4f}, "
        f"saved -> {res['checkpoint']}"
    )


def _cmd_finetune(args: argparse.Namespace) -> None:
    fcfg = FinetuneConfig(
        ckpt_path=args.ckpt,
        data_path=args.data,
        out_path=args.out,
        tokenizer_path=args.tokenizer,
        replay_dir=args.replay_dir,
        mode=args.mode,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        replay_ratio=args.replay_ratio,
        seed=args.seed,
    )
    rep = finetune_model(fcfg, verbose=True)
    print(json.dumps(rep, indent=2))


def _cmd_sleep(args: argparse.Namespace) -> None:
    stats = run_sleep(
        ckpt_path=args.ckpt,
        out_path=args.out,
        anchor_dir=args.anchor_dir,
        alpha_transfer=args.alpha_transfer,
        omega_gain=args.omega_gain,
        plastic_decay=args.plastic_decay,
        replay_lr=args.replay_lr,
    )
    print(json.dumps(stats, indent=2))


def _cmd_chat(args: argparse.Namespace) -> None:
    ckpt = Path(args.ckpt)
    model = FozenModel.load(ckpt)
    if args.quantize:
        model.quantize_fast(True)

    tok_path: Optional[Path] = Path(args.tokenizer) if args.tokenizer else (ckpt.parent / "tokenizer.json")
    if tok_path and tok_path.exists():
        tok = FozenTokenizer.load(tok_path)
    else:
        tok = FozenTokenizer.create_byte_fallback(model.config.vocab_size)

    print("Fozen-2 Interactive Plastic Chat")
    print("Commands: /good, /fix <answer>, /sleep, /stats, /reset, /save <path>, /quit")

    turn_count = 0
    while True:
        try:
            user_in = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_in:
            continue
        if user_in == "/quit":
            break
        if user_in == "/good":
            model.apply_reward(1.0)
            print("[plastic] +1.0 reward applied to active synapses.")
            continue
        if user_in.startswith("/fix "):
            correction = user_in[5:].strip()
            model.apply_reward(-0.5)
            corr_ids = [BOS_ID] + tok.encode(correction) + [EOS_ID]
            for cid in corr_ids:
                model.forward_token(cid, reward_signal=0.8, plastic_update=True)
            print("[plastic] correction wired into plastic synapses.")
            continue
        if user_in == "/stats":
            print(json.dumps({**model.layer_stats(), "episodes": model.episodic_count()}, indent=2))
            continue
        if user_in == "/reset":
            model.reset_fast_state()
            turn_count = 0
            print("[state] reset fast working state (kept plastic synapses & Omega).")
            continue
        if user_in == "/sleep":
            st = model.sleep_consolidate()
            model.save(ckpt)
            print(f"[sleep] consolidated: {st}")
            continue
        if user_in.startswith("/save "):
            dst = user_in[6:].strip()
            model.save(dst)
            print(f"[save] saved checkpoint to {dst}")
            continue

        if args.raw:
            prompt_ids = [BOS_ID] + tok.encode(user_in)
        elif turn_count == 0:
            prompt_ids = [BOS_ID] + tok.encode(f"User: {user_in}\nAssistant: ") + [SEP_ID]
        else:
            prompt_ids = tok.encode(f"\nUser: {user_in}\nAssistant: ") + [SEP_ID]
        turn_count += 1
        out_ids, tel = model.generate(
            prompt_ids,
            max_new=args.max_tokens,
            temperature=args.temp,
            top_k=args.top_k,
            min_p=args.min_p,
            rep_penalty=args.rep_penalty,
            plastic_online=True,
            eos_id=EOS_ID,
            stop_tokens=[EOS_ID],
        )
        reply = tok.decode(out_ids, skip_special_tokens=True).split("User:")[0].strip()
        print(f"fozen-2> {reply}")
        if args.telemetry:
            tok_s = (len(prompt_ids) + len(out_ids)) / max(1e-4, tel["elapsed_ms"] / 1000.0)
            print(
                f"  [surp={tel['surprise']:.3f} ponder={tel['ponder_steps']:.2f} "
                f"sparsity={tel['active_sparsity']*100:.0f}% dPlastic={tel['plastic_delta_norm']:.4f} "
                f"landmarks+={tel['landmark_writes']:.0f} {tok_s:.1f} tok/s]"
            )


def _cmd_prepare_english(args: argparse.Namespace) -> None:
    data_root = Path(args.data_root)
    raw_dir = data_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    cur_res = build_grammar_and_greetings_curriculum(
        raw_dir / "grammar_greetings.txt",
        data_root / "curriculum_sft.jsonl",
    )
    ts_res = fetch_tinystories(raw_dir / "tinystories.txt", max_mb=args.stories_mb)
    st_res = fetch_smoltalk_conversations(
        raw_dir / "smoltalk.txt",
        data_root / "smoltalk_sft.jsonl",
        max_mb=args.smoltalk_mb,
    )
    blimp_res = fetch_blimp_eval(data_root / "eval" / "blimp_eval.jsonl", per_suite=40)

    # Combine curriculum + smoltalk SFT into unified English dialogue SFT file
    combined_sft = data_root / "english_sft.jsonl"
    combined_lines = (
        (data_root / "curriculum_sft.jsonl").read_text(encoding="utf-8").splitlines()
        + (data_root / "smoltalk_sft.jsonl").read_text(encoding="utf-8").splitlines()
    )
    combined_sft.write_text("\n".join(combined_lines) + "\n", encoding="utf-8")

    sources = [
        DataSource(name="grammar_greetings", path=str(raw_dir / "grammar_greetings.txt"), weight=2.0, kind="text"),
        DataSource(name="smoltalk", path=str(raw_dir / "smoltalk.txt"), weight=2.0, kind="text"),
        DataSource(name="tinystories", path=str(raw_dir / "tinystories.txt"), weight=1.0, kind="text"),
    ]
    if args.wiki_txt and Path(args.wiki_txt).exists():
        sources.append(DataSource(name="wikipedia", path=args.wiki_txt, weight=1.0, kind="text"))

    save_sources_manifest(data_root / "english_sources.json", sources)
    shard_meta = prepare_shards(sources, out_dir=data_root / "english_shards", vocab_size=args.vocab_size)
    print(
        json.dumps(
            {
                "curriculum": cur_res,
                "tinystories": ts_res,
                "smoltalk": st_res,
                "blimp": blimp_res,
                "sft_total_lines": len(combined_lines),
                "shards": shard_meta,
            },
            indent=2,
        )
    )


def _cmd_grow_train(args: argparse.Namespace) -> None:
    pcfg = ProgressiveConfig(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        start_tier=args.start_tier,
        max_tier=args.max_tier,
        max_total_steps=args.steps,
        min_steps_per_tier=args.min_tier_steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        min_lr=args.min_lr,
        eval_every=args.eval_every,
        patience=args.patience,
        min_delta=args.min_delta,
        max_ram_mb=args.max_ram_mb,
        min_free_disk_mb=args.min_free_disk_mb,
        resume=args.resume,
        seed=args.seed,
    )
    res = run_progressive_training(pcfg, verbose=True)
    print(
        json.dumps(
            {k: v for k, v in res.items() if k != "history"},
            indent=2,
        )
    )


def _cmd_eval_english(args: argparse.Namespace) -> None:
    from benchmarks.bench_english import evaluate_english_capabilities

    ckpt = Path(args.ckpt)
    tok_p = Path(args.tokenizer) if args.tokenizer else (ckpt.parent / "tokenizer.json")
    blimp_p = Path(args.blimp) if args.blimp else None
    res = evaluate_english_capabilities(ckpt, tok_p, blimp_jsonl=blimp_p)
    print(json.dumps(res, indent=2))


def _cmd_bench(args: argparse.Namespace) -> None:
    from benchmarks.run_benchmarks import run_all_benchmarks

    res = run_all_benchmarks(suite=args.suite, max_ctx=args.max_ctx)
    print(json.dumps(res, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fozen", description="Fozen-2 (Project Infinity / Frozen) CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show model presets, 1M+1M param counts, and disk headroom")

    pw = sub.add_parser("fetch-wiki", help="Fetch bounded Wikipedia text corpus safely")
    pw.add_argument("--out", default="data/wiki_raw.txt")
    pw.add_argument("--max-mb", type=float, default=10.0)
    pw.add_argument("--lang", default="simple", help="Wikipedia language edition (e.g., simple or en)")
    pw.add_argument("--topics", default="", help="Comma-separated priority Wikipedia article titles")
    pw.add_argument("--offset", type=int, default=0, help="Dataset row offset for incremental Wikipedia pulls")
    pw.add_argument("--source", default="auto", choices=["auto", "hf", "mediawiki"], help="Wikipedia fetch backend")
    pw.add_argument("--local-dump", default="", help="Optional path to local .xml/.xml.bz2/.jsonl/.txt dump")

    pa = sub.add_parser("add-source", help="Register a text/jsonl/directory source into sources.json")
    pa.add_argument("--manifest", default="data/sources.json")
    pa.add_argument("--name", required=True)
    pa.add_argument("--path", required=True)
    pa.add_argument("--weight", type=float, default=1.0)
    pa.add_argument("--kind", default="text", choices=["text", "jsonl"])

    pd = sub.add_parser("prepare-data", help="Fit byte-BPE tokenizer and write uint16 train/val shards")
    pd.add_argument("--sources", nargs="*", help="Input text/jsonl files or folders")
    pd.add_argument("--manifest", default="", help="Optional sources.json manifest")
    pd.add_argument("--out-dir", default="data/shards")
    pd.add_argument("--vocab-size", type=int, default=512)
    pd.add_argument("--val-ratio", type=float, default=0.05)
    pd.add_argument("--tokenizer", default="", help="Optional existing tokenizer.json")

    ps = sub.add_parser("make-wiki-sft", help="Build starter Q&A SFT JSONL from Wikipedia text")
    ps.add_argument("--wiki-txt", default="data/wiki_raw.txt")
    ps.add_argument("--out", default="data/wiki_sft.jsonl")
    ps.add_argument("--max-pairs", type=int, default=500)

    pt = sub.add_parser("train", help="Pretrain Fozen-2 on token shards")
    pt.add_argument("--data-dir", default="data/shards")
    pt.add_argument("--out", default="checkpoints/fozen2_wiki.fzn")
    pt.add_argument("--preset", default="fozen2-1m1m", choices=list(PRESETS))
    pt.add_argument("--resume", default=None)
    pt.add_argument("--steps", type=int, default=300)
    pt.add_argument("--batch-size", type=int, default=16)
    pt.add_argument("--seq-len", type=int, default=128)
    pt.add_argument("--lr", type=float, default=2e-3)
    pt.add_argument("--min-lr", type=float, default=2e-4)
    pt.add_argument("--warmup-steps", type=int, default=30)
    pt.add_argument("--eval-every", type=int, default=50)
    pt.add_argument("--save-every", type=int, default=150)
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--plastic-live", action="store_true")

    pf = sub.add_parser("finetune", help="Fine-tune Fozen-2 on SFT JSONL or custom source")
    pf.add_argument("--ckpt", required=True)
    pf.add_argument("--data", required=True)
    pf.add_argument("--out", default="checkpoints/fozen2_finetuned.fzn")
    pf.add_argument("--tokenizer", default=None)
    pf.add_argument("--replay-dir", default=None)
    pf.add_argument("--mode", default="plastic", choices=["plastic", "hybrid", "full"])
    pf.add_argument("--steps", type=int, default=120)
    pf.add_argument("--batch-size", type=int, default=8)
    pf.add_argument("--seq-len", type=int, default=128)
    pf.add_argument("--lr", type=float, default=3e-3)
    pf.add_argument("--replay-ratio", type=float, default=0.25)
    pf.add_argument("--seed", type=int, default=77)

    psl = sub.add_parser("sleep", help="Run slow biological sleep consolidation on a checkpoint")
    psl.add_argument("--ckpt", required=True)
    psl.add_argument("--out", default=None)
    psl.add_argument("--anchor-dir", default=None)
    psl.add_argument("--alpha-transfer", type=float, default=0.08)
    psl.add_argument("--omega-gain", type=float, default=0.5)
    psl.add_argument("--plastic-decay", type=float, default=0.90)
    psl.add_argument("--replay-lr", type=float, default=1e-4)

    pc = sub.add_parser("chat", help="Interactive chat with live plastic synapses")
    pc.add_argument("--ckpt", required=True)
    pc.add_argument("--tokenizer", default=None)
    pc.add_argument("--max-tokens", type=int, default=80)
    pc.add_argument("--temp", type=float, default=0.7)
    pc.add_argument("--top-k", type=int, default=40)
    pc.add_argument("--min-p", type=float, default=0.06)
    pc.add_argument("--rep-penalty", type=float, default=1.15)
    pc.add_argument("--quantize", action="store_true")
    pc.add_argument("--telemetry", action="store_true")
    pc.add_argument("--raw", action="store_true", help="Raw text completion mode (no User/Assistant template)")

    pe = sub.add_parser("prepare-english", help="Build English grammar, greeting, conversation & BLiMP dataset")
    pe.add_argument("--data-root", default="data")
    pe.add_argument("--stories-mb", type=float, default=3.5)
    pe.add_argument("--smoltalk-mb", type=float, default=2.5)
    pe.add_argument("--wiki-txt", default="data/wiki_raw.txt")
    pe.add_argument("--vocab-size", type=int, default=2048)

    pg = sub.add_parser("grow-train", help="Plateau-triggered progressive Net2Wider/Net2Deeper training")
    pg.add_argument("--data-dir", default="data/english_shards")
    pg.add_argument("--out-dir", default="checkpoints/progressive")
    pg.add_argument("--start-tier", default="fozen2-t1", choices=TIER_ORDER)
    pg.add_argument("--max-tier", default="fozen2-t3", choices=TIER_ORDER)
    pg.add_argument("--steps", type=int, default=240)
    pg.add_argument("--min-tier-steps", type=int, default=50)
    pg.add_argument("--batch-size", type=int, default=16)
    pg.add_argument("--seq-len", type=int, default=128)
    pg.add_argument("--lr", type=float, default=2.5e-3)
    pg.add_argument("--min-lr", type=float, default=3e-4)
    pg.add_argument("--eval-every", type=int, default=20)
    pg.add_argument("--patience", type=int, default=2)
    pg.add_argument("--min-delta", type=float, default=0.02)
    pg.add_argument("--max-ram-mb", type=float, default=3500.0)
    pg.add_argument("--min-free-disk-mb", type=float, default=350.0)
    pg.add_argument("--resume", default="", help="Optional .fzn checkpoint to resume/continue growth from")
    pg.add_argument("--seed", type=int, default=42)

    pev = sub.add_parser("eval-english", help="Run BLiMP grammar minimal-pair & greeting/dialogue evaluation")
    pev.add_argument("--ckpt", required=True)
    pev.add_argument("--tokenizer", default=None)
    pev.add_argument("--blimp", default="data/eval/blimp_eval.jsonl")

    pb = sub.add_parser("bench", help="Run Fozen-2 vs ~2M Transformer benchmark suite")
    pb.add_argument("--suite", default="all", choices=["all", "speed", "continual", "longctx", "sleep"])
    pb.add_argument("--max-ctx", type=int, default=2048)

    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "info": _cmd_info,
        "fetch-wiki": _cmd_fetch_wiki,
        "add-source": _cmd_add_source,
        "prepare-data": _cmd_prepare_data,
        "make-wiki-sft": _cmd_make_wiki_sft,
        "train": _cmd_train,
        "finetune": _cmd_finetune,
        "sleep": _cmd_sleep,
        "chat": _cmd_chat,
        "prepare-english": _cmd_prepare_english,
        "grow-train": _cmd_grow_train,
        "eval-english": _cmd_eval_english,
        "bench": _cmd_bench,
    }
    dispatch[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
