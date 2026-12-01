import hashlib
import json
import os
import random
import re
import shutil
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

sys.path.insert(0, "/mnt/volume_d2wey28/projects/africa-corpus-builder")

base = "/mnt/volume_d2wey28/projects/afrikrane-mt/data/hf"
variants = ["small", "large"]

ghana_codes = set("abr ads adq ade aha aka kpo anf cko any avn afu bim bib kzc xxb bwu cli cll cpn ncu dag ada mzw ntr doy nnu sfw ewe gur gaa gpe gse acd gjn gwx hag jwi jmr xkt xsm xon kma kph kye kus lar lef lig lgq maw nfr naw nlu nkq nko bud nyb nzi sig saf lip snw akp biv dga tcd tpm sil bov vag wlx wss ssl tw twi fat".split())
alias_to_canonical = {"tw": "twi"}
keep_sources = {"en", "zh"}

registry = json.load(
    open("/mnt/volume_d2wey28/projects/nkrane-africa-gemma/african_languages_registry.json", encoding="utf-8")
)["languages"]

schema = pa.schema(
    [
        ("instruction", pa.string()),
        ("response", pa.string()),
        ("lang", pa.string()),
        ("direction", pa.string()),
        ("verse", pa.string()),
        ("source_repo", pa.string()),
        ("source_variant", pa.int32()),
        ("target_variant", pa.int32()),
    ]
)
word_re = re.compile(r"[^\W_]+", re.UNICODE)
started = time.time()


def clean(text):
    text = re.sub(r"\*", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    if len(text) < 10 or len(text) > 600 or len(word_re.findall(text)) > 100:
        return ""
    return text


def normalize_tw_row(row):
    row["lang"] = "twi" if row["lang"] == "tw" else row["lang"]
    row["direction"] = row["direction"].replace("2tw", "2twi").replace("tw2", "twi2")
    row["instruction"] = re.sub(r"\b(?:TW|Tw)\b", "Twi", row["instruction"] or "")
    return row


def keep_direction(direction, src_code):
    parts = str(direction or "").split("2")
    if len(parts) != 2:
        return False
    return (parts[0] in keep_sources and parts[1] == src_code) or (parts[1] in keep_sources and parts[0] == src_code)


def is_val(verse):
    return int(hashlib.md5(verse.encode()).hexdigest(), 16) % 20 == 0


def write_rows(rows, path):
    pq.write_table(
        pa.Table.from_pylist(rows, schema=schema),
        path,
        compression="zstd",
        compression_level=1,
    )
    return len(rows)


def yaml_list(values, indent):
    pad = " " * indent
    return "\n".join(f"{pad}- {json.dumps(v)}" for v in values)


print("DOWNLOADING_PRISTINE_TWI_SENTENCES", flush=True)
pristine_pairs = []
for i in range(6):
    fname = f"data/train-{i:05d}-of-00006.parquet"
    path = hf_hub_download("ghanaopenai/pristine-twi-english-parallel-sentences", fname, repo_type="dataset")
    table = pq.read_table(path, columns=["twi", "english"])
    for idx, row in enumerate(table.to_pylist()):
        tw = clean(row["twi"] or "")
        en = clean(row["english"] or "")
        if not tw or not en:
            continue
        pristine_pairs.append((tw, en, f"pristine-sentences:{i}:{idx}"))
    print("PRISTINE_SHARD_DONE", i, len(pristine_pairs), flush=True)

canonical_codes = None
results = {}
pristine_results = {}

for variant in variants:
    out_root = os.path.join(base, f"ghana-{variant}")
    source_root = os.path.join(base, variant, "data")
    source_stats = json.load(open(os.path.join(base, variant, "stats.json"), encoding="utf-8"))["configs"]
    available = set(source_stats)
    present = sorted(ghana_codes & available)
    canon_sources = {}
    for c in present:
        canonical = alias_to_canonical.get(c, c)
        canon_sources.setdefault(canonical, []).append(c)
    if canonical_codes is None:
        canonical_codes = sorted(canon_sources)

    shutil.rmtree(out_root, ignore_errors=True)
    os.makedirs(os.path.join(out_root, "data"), exist_ok=True)

    stats = {
        "variant": variant,
        "configs": {},
        "total": {"train": 0, "validation": 0, "total": 0},
        "samples": [],
    }

    print("BUILD_VARIANT", variant, "LANGS", len(canonical_codes), flush=True)
    for i, code in enumerate(canonical_codes, 1):
        target_dir = os.path.join(out_root, "data", code)
        os.makedirs(target_dir, exist_ok=True)
        sources = canon_sources[code]
        repos = sorted({r for s in sources for r in source_stats[s]["repos"]})

        if code == "twi":
            rows = {"train": [], "validation": []}
            for src_code in sources:
                for split in ["train", "validation"]:
                    p = os.path.join(source_root, src_code, f"{split}.parquet")
                    if not os.path.exists(p):
                        continue
                    for row in pq.read_table(p).to_pylist():
                        if not keep_direction(row.get("direction"), src_code):
                            continue
                        rows[split].append(normalize_tw_row(row))
            n_train = write_rows(rows["train"], os.path.join(target_dir, "train.parquet"))
            n_val = write_rows(rows["validation"], os.path.join(target_dir, "validation.parquet"))
            sample_source = rows["train"]
        else:
            src_code = sources[0]
            filtered = {}
            for split in ["train", "validation"]:
                src = os.path.join(source_root, src_code, f"{split}.parquet")
                dst = os.path.join(target_dir, f"{split}.parquet")
                rows = []
                if os.path.exists(src):
                    for row in pq.read_table(src).to_pylist():
                        if keep_direction(row.get("direction"), src_code):
                            rows.append(row)
                filtered[split] = rows
                write_rows(rows, dst)
            n_train = len(filtered["train"])
            n_val = len(filtered["validation"])
            sample_source = filtered["train"]

        total = n_train + n_val
        stats["configs"][code] = {
            "train": n_train,
            "validation": n_val,
            "total": total,
            "repos": sorted(set(repos)),
            "source_codes": sources,
        }
        stats["total"]["train"] += n_train
        stats["total"]["validation"] += n_val
        stats["total"]["total"] += total
        if len(stats["samples"]) < 3 and sample_source:
            stats["samples"] = sample_source[:3]

        if i % 10 == 0:
            print(
                "PROGRESS",
                variant,
                i,
                "/",
                len(canonical_codes),
                code,
                "TOTAL",
                stats["total"]["total"],
                "ELAPSED_S",
                round(time.time() - started),
                flush=True,
            )

    corpus_rows = stats["total"]["total"]
    target_rows = round(corpus_rows * 0.5)
    target_pairs = (target_rows + 1) // 2
    sample_count = min(target_pairs, len(pristine_pairs))
    rng = random.Random(42 if variant == "small" else 43)
    chosen = sorted(rng.sample(range(len(pristine_pairs)), sample_count))
    pristine_rows = {"train": [], "validation": []}
    for idx in chosen:
        tw, en, verse = pristine_pairs[idx]
        split = "validation" if is_val(verse) else "train"
        common = {
            "verse": verse,
            "source_repo": "pristine-twi-english-parallel-sentences",
            "source_variant": 0,
            "target_variant": 0,
        }
        pristine_rows[split].extend(
            [
                {
                    "instruction": f"Translate the text to Twi:  {en}",
                    "response": tw,
                    "lang": "twi",
                    "direction": "en2twi",
                    **common,
                },
                {
                    "instruction": f"Translate the text to English:  {tw}",
                    "response": en,
                    "lang": "en",
                    "direction": "twi2en",
                    **common,
                },
            ]
        )
    added_rows = 0
    for split in ["train", "validation"]:
        path = os.path.join(out_root, "data", "twi", f"{split}.parquet")
        existing = pq.read_table(path).to_pylist()
        write_rows(existing + pristine_rows[split], path)
        added_rows += len(pristine_rows[split])
        stats["configs"]["twi"][split] += len(pristine_rows[split])
    stats["configs"]["twi"]["total"] += added_rows
    stats["total"]["train"] += len(pristine_rows["train"])
    stats["total"]["validation"] += len(pristine_rows["validation"])
    stats["total"]["total"] += added_rows
    cfg = stats["configs"]["twi"]
    cfg["repos"] = sorted(set(cfg["repos"] + ["pristine-twi-english-parallel-sentences"]))
    cfg["source_codes"] = sorted(set(cfg["source_codes"] + ["pristine"]))
    stats["corpus_rows"] = corpus_rows
    stats["pristine_rows"] = added_rows
    print(
        "PRISTINE_ADDED",
        variant,
        "CORPUS_ROWS",
        corpus_rows,
        "TARGET_ROWS",
        target_rows,
        "ADDED_ROWS",
        added_rows,
        flush=True,
    )

    metadata_langs = sorted(set(canonical_codes) | {"en", "zh"})
    tags = ["translation", "machine-translation", "multilingual", "africa", "ghana", "cc-by-nc-4.0"] + metadata_langs
    configs_yaml = []
    for code in canonical_codes:
        configs_yaml.extend(
            [
                f"- config_name: {json.dumps(code)}",
                "  data_files:",
                f"  - split: train\n    path: {json.dumps('data/' + code + '/train.parquet')}",
                f"  - split: validation\n    path: {json.dumps('data/' + code + '/validation.parquet')}",
            ]
        )

    title = f"Ghana MT Corpus {variant.title()}"
    construction = (
        "Small variant pairs alternate source/target versions one-to-one."
        if variant == "small"
        else "Large variant pairs every source version with every target version."
    )
    readme = [
        "---",
        f"pretty_name: {json.dumps(title)}",
        "license: cc-by-nc-4.0",
        "license_link: https://creativecommons.org/licenses/by-nc/4.0/",
        "task_categories:",
        "- translation",
        "language:",
        yaml_list(metadata_langs, 0),
        "tags:",
        yaml_list(tags, 0),
        "configs:",
        "\n".join(configs_yaml),
        "---",
        "",
        f"# {title}",
        "",
        f"Collection: `ghana-mt-corpus`. Variant: `{variant}`.",
        "",
        f"Ghana-focused subset of `AfriSpeech/africa-mt-corpus-{variant}` with JW `tw` merged into canonical `twi` and sentence-level Twi-English pairs from `ghanaopenai/pristine-twi-english-parallel-sentences`. The Pristine portion is sized to 50% of the corpus rows from the other Ghana configs. Only English and Chinese are kept as high-resource pivots; Chinese is available only in the Bible source.",
        "",
        f"{construction} All pairs are included in both directions.",
        "Rows use `instruction`, `response`, `lang`, `direction`, `verse`, `source_repo`, `source_variant`, and `target_variant`.",
        "Validation keys are held out by stable hash.",
        "",
        "## Actual sample counts",
        "",
        f"Total rows: **{stats['total']['total']:,}**. Train rows: **{stats['total']['train']:,}**. Validation rows: **{stats['total']['validation']:,}**.",
        "",
        "| config | source codes | repos | train | validation | total |",
        "|---|---|---|---:|---:|---:|",
    ]
    for code in canonical_codes:
        c = stats["configs"][code]
        readme.append(
            f"| `{code}` | {', '.join(c['source_codes'])} | {', '.join(c['repos']) or '-'} | {c['train']:,} | {c['validation']:,} | {c['total']:,} |"
        )
    readme.extend(["", "## Example rows", "", "```json"])
    for sample in stats["samples"]:
        readme.append(json.dumps(sample, ensure_ascii=False))
    readme.extend(["```", ""])

    with open(os.path.join(out_root, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(readme))
    with open(os.path.join(out_root, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    results[variant] = stats["total"]
    pristine_results[variant] = {
        "corpus_rows": stats["corpus_rows"],
        "pristine_rows": stats["pristine_rows"],
        "pristine_ratio": round(stats["pristine_rows"] / stats["corpus_rows"], 6),
    }
    print("VARIANT_DONE", variant, stats["total"], pristine_results[variant], flush=True)

summary = {
    "languages": len(canonical_codes),
    "codes": canonical_codes,
    "totals": results,
    "pristine": pristine_results,
    "elapsed_s": round(time.time() - started),
}
with open("/tmp/ghana_datasets_build_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("DONE", summary["languages"], results, "ELAPSED_S", summary["elapsed_s"], flush=True)
