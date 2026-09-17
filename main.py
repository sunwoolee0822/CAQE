import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

import main_utils as mnu
from data.chunk_loader import make_loader, split_chunks
from data.hidden import make_hidden
from data.raw_readers import CoinCo, Gutenberg, NaturalStories, OpenSubtitles
from train.logger import Logger
from train.model import VQCAE
from train.trainer import Trainer

_KST = timezone(timedelta(hours=9))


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
    n_sample = cfg["n_sample"].get(dataset)  # int for train corpus, None (use all) otherwise

    device = mnu.resolve_device(cuda)

    # suffix out_dir only when family deviates from the configured default, so the
    # existing cache for the default family keeps its original path
    variant = backbone if family == llm["family"] else f"{backbone}_{family}"

    make_hidden(
        jsonl_path=Path("data/jsonl") / f"{dataset}.jsonl",
        family=family,
        backbone=llm["hf_id"],
        out_dir=Path("data/hidden") / dataset / variant,
        **hidden_cfg,
        n_sample=n_sample,
        seed=cfg["sample_seed"],
        device=device,
    )


def train(args):
    with open("configs.yaml") as f:
        cfg = yaml.safe_load(f)
    train_cfg, model_cfg = cfg["train"], cfg["model"]

    if args.n_e is not None:
        model_cfg["n_e"] = args.n_e

    train_datasets = list(cfg["n_sample"])  # train corpora (gutenberg, opensubtitles)
    chunk_dirs = [Path("data/hidden") / ds / args.backbone for ds in train_datasets]
    model_cfg["h_dim"], model_cfg["vocab_size"] = mnu.read_backbone_dims(train_datasets, chunk_dirs)

    mnu.set_seed(train_cfg["seed"])

    train_chunks, val_chunks = split_chunks(chunk_dirs, train_cfg["val_ratio"])
    train_loader = make_loader(train_chunks, train_cfg["batch_size"], train_cfg["num_workers"], shuffle=True)
    val_loader = make_loader(val_chunks, train_cfg["batch_size"], train_cfg["num_workers"], shuffle=False)

    device = mnu.resolve_device(args.cuda)
    model = VQCAE(model_cfg).to(device)

    timestamp = datetime.now(_KST).strftime("%m%d%H%M")
    re_tag = f"n{model_cfg['n_e']}_re{train_cfg['reinit_steps']}_ep{train_cfg['n_epochs']}"
    tag = f"{args.run_name}_{re_tag}" if args.run_name else re_tag
    run_name = f"{args.backbone}_{tag}_{timestamp}"

    # codebook K-Means cache is per backbone (over all train corpora), with backbone in the filename to avoid collision
    cbook_cache_path = Path("data/hidden") / (
        f"codebook_{args.backbone}_ne{model_cfg['n_e']}_s{train_cfg['seed']}"
        f"_kms{train_cfg['km_seed']}_kmni{train_cfg['km_n_init']}_kmbs{train_cfg['km_batch_size']}.pt"
    )

    wandb_key, wandb_entity = mnu.load_credentials()
    logger = Logger(
        run_name,
        train_cfg,
        model_cfg,
        wandb_key=wandb_key,
        wandb_entity=wandb_entity,
    )
    trainer = Trainer(
        model,
        train_cfg,
        model_cfg,
        train_loader,
        val_loader,
        run_name,
        cbook_cache_path,
        device,
        logger,
    )

    trainer.train()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("read_data")

    run_llm_parser = sub.add_parser("run_llm")
    run_llm_parser.add_argument("dataset")
    run_llm_parser.add_argument("backbone")
    run_llm_parser.add_argument("--cuda", type=int, default=0)
    run_llm_parser.add_argument("--family", default=None)

    train_parser = sub.add_parser("train")
    train_parser.add_argument("backbone")
    train_parser.add_argument("--cuda", type=int, default=0)
    train_parser.add_argument("--run_name", default=None)
    train_parser.add_argument("--n_e", type=int, default=None)

    args = parser.parse_args()
    if args.command == "read_data":
        read_data()
    elif args.command == "run_llm":
        run_llm(args.dataset, args.backbone, args.cuda, args.family)
    elif args.command == "train":
        train(args)


if __name__ == "__main__":
    main()
