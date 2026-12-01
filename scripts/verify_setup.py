import argparse
import glob
import json
import os

import pyarrow.parquet as pq
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="/mnt/volume_d2wey28/projects/nkrane-ghana-gemma/ghana_train_config.json")
    args = p.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    print("CONFIG", json.dumps(cfg, indent=2))
    for key in ["tokenizer", "train_dir", "val_dir", "output_dir"]:
        print("PATH", key, cfg[key], os.path.exists(cfg[key]))
    tokenizer_files = sorted(os.listdir(cfg["tokenizer"])) if os.path.isdir(cfg["tokenizer"]) else []
    print("TOKENIZER_FILES", tokenizer_files)
    train_files = sorted(glob.glob(os.path.join(cfg["train_dir"], "**", "*.parquet"), recursive=True))
    val_files = sorted(glob.glob(os.path.join(cfg["val_dir"], "**", "*.parquet"), recursive=True))
    print("TRAIN_FILES", len(train_files))
    print("VAL_FILES", len(val_files))
    for name, files in [("train", train_files), ("validation", val_files)]:
        if not files:
            print("NO_FILES", name)
            continue
        table = pq.read_table(files[0])
        print("SAMPLE", name, files[0], table.num_rows, table.column_names)
        row = table.slice(0, 1).to_pylist()[0]
        print("ROW", json.dumps(row, ensure_ascii=False)[:700])
    print("CUDA_AVAILABLE", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU", torch.cuda.get_device_name(0))
        print("VRAM_FREE_GB", round(torch.cuda.mem_get_info(0)[0] / 1e9, 1))
    print("READY_NO_TRAINING_STARTED")


if __name__ == "__main__":
    main()
