import argparse
from pathlib import Path

import yaml

import main_utils as mnu
from data.hidden import make_hidden
from data.raw_readers import CoinCo, Gutenberg, NaturalStories, OpenSubtitles


def read_data():
    readers = (Gutenberg, OpenSubtitles, CoinCo, NaturalStories)
    for cls in readers:
        reader = cls()
        path = reader.save_dir / f"{reader.name}.jsonl"
        if path.exists():
            print(f"[{reader.name.upper()}] Already exists, skip ({path})")
            continue
        reader.stream_and_save()


def run_llm(dataset: str, backbone: str, cuda: int, family: str | None = None):
    with open("configs.yaml") as f:
        cfg = yaml.safe_load(f)

    llm = cfg["backbones"][backbone]
    family = family or llm["family"]  # override, else the backbone's configured default
    hidden_cfg = {**cfg["hidden"], **llm.get("hidden", {})}  # global defaults, then override per backbone
    # int for train corpus, None (use all) otherwise. The ctx jsonl already is the sampled subset in sample_id order
    # (playground/ctx_records.py), so it is read as is: sampling it again would reshuffle sample_id.
    n_sample = None if "ctx" in family else cfg["n_sample"].get(dataset)

    device = mnu.resolve_device(cuda)

    # suffix out_dir only when family deviates from the configured default, so the
    # existing cache for the default family keeps its original path
    variant = backbone if family == llm["family"] else f"{backbone}_{family}"

    # ctx families read the context-augmented records (data/jsonl/<ds>_ctx.jsonl, built by playground/ctx_records.py)
    # but cache under the same dataset dir as the sentence-level families: data/hidden/<ds>/<backbone>_<family>
    jsonl_name = f"{dataset}_ctx" if "ctx" in family else dataset

    make_hidden(
        jsonl_path=Path("data/jsonl") / f"{jsonl_name}.jsonl",
        family=family,
        backbone=llm["hf_id"],
        out_dir=Path("data/hidden") / dataset / variant,
        **hidden_cfg,
        n_sample=n_sample,
        seed=cfg["sample_seed"],
        device=device,
    )


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("read_data")

    run_llm_parser = sub.add_parser("run_llm")
    run_llm_parser.add_argument("dataset")
    run_llm_parser.add_argument("backbone")
    run_llm_parser.add_argument("--cuda", type=int, default=0)
    run_llm_parser.add_argument("--family", default=None)

    args = parser.parse_args()
    if args.command == "read_data":
        read_data()
    elif args.command == "run_llm":
        run_llm(args.dataset, args.backbone, args.cuda, args.family)


if __name__ == "__main__":
    main()
