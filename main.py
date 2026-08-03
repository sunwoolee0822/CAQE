import argparse
from pathlib import Path

import torch
import yaml

from data.hidden import make_hidden
from data.raw_readers import CoinCo, Gutenberg, NaturalStories, OpenSubtitles

READERS = (Gutenberg, OpenSubtitles, CoinCo, NaturalStories)


def read_data():
    for cls in READERS:
        reader = cls()
        path = reader.save_dir / f"{reader.name}.jsonl"
        if path.exists():
            print(f"[{reader.name.upper()}] Already exists, skip ({path})")
            continue
        reader.stream_and_save()


def run_llm(dataset: str, backbone: str, cuda: int):
    with open("configs.yaml") as f:
        cfg = yaml.safe_load(f)

    llm = cfg["backbones"][backbone]
    hidden_cfg = {**cfg["hidden"], **llm.get("hidden", {})}  # global defaults, then override per backbone
    n_sample = cfg["n_sample"].get(dataset)  # int for train corpus, None (use all) otherwise

    device = torch.device(f"cuda:{cuda}" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("\033[33m[WARN] CUDA not available, running on CPU (extraction will be very slow)\033[0m")
    else:
        print(f"\033[32m[INFO] Using GPU {cuda}\033[0m")

    make_hidden(
        jsonl_path=Path("data/jsonl") / f"{dataset}.jsonl",
        family=llm["family"],
        backbone=llm["hf_id"],
        out_dir=Path("data/hidden") / dataset / backbone,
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

    args = parser.parse_args()
    if args.command == "read_data":
        read_data()
    elif args.command == "run_llm":
        run_llm(args.dataset, args.backbone, args.cuda)


if __name__ == "__main__":
    main()
