"""Test the pinned frozen VideoMAE encoder with explicit eager attention."""
import argparse
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/replication_campaign/videomae-eager"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["extract", "fit", "all"], default="all")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or (args.shards != 1 and args.phase != "extract"):
        parser.error("Use nonoverlapping shard indices during extraction, then fit once")
    import extract_videomae_embeddings as enc
    cache = OUT / "features"
    cache.mkdir(parents=True, exist_ok=True)
    with enc.MANIFEST.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 332 or len({r["child_id"] for r in rows}) != 332:
        raise ValueError("Expected 332 unique source videos")
    if args.phase in ("extract", "all"):
        if not enc.torch.cuda.is_available():
            raise RuntimeError("The attention comparison uses the reference run's CUDA precision")
        device = enc.torch.device("cuda:0")
        processor = enc.VideoMAEImageProcessor.from_pretrained(enc.CHECKPOINT, revision=enc.REVISION)
        model = enc.VideoMAEModel.from_pretrained(enc.CHECKPOINT, revision=enc.REVISION,
                                                  attn_implementation="eager").eval().to(device)
        if model.config._attn_implementation != "eager":
            raise RuntimeError("Requested eager attention was not enabled")
        for i, row in enumerate(rows[args.shard::args.shards], 1):
            dest = cache / (row["child_id"] + ".npz")
            if not dest.exists():
                sequence = enc.extract(model, processor, enc.read_clips(ROOT / row["video_path"]), device, 4)
                with NamedTemporaryFile(dir=cache, delete=False) as f:
                    tmp = Path(f.name)
                    try:
                        np.savez_compressed(f, sequence=sequence.astype(np.float16))
                        f.flush()
                        os.replace(tmp, dest)
                    finally:
                        if tmp.exists():
                            tmp.unlink()
            if i % 10 == 0:
                print(f"Shard {args.shard} processed {i} videos", flush=True)
    if args.phase in ("fit", "all"):
        if {p.stem for p in cache.glob("*.npz")} != {r["child_id"] for r in rows}:
            raise ValueError("Incomplete eager-attention extraction")
        for p in cache.glob("*.npz"):
            with np.load(p) as payload:
                seq = payload["sequence"]
                if seq.shape != (12, 768) or not np.isfinite(seq).all():
                    raise ValueError("Invalid VideoMAE embedding")
        features = OUT / "videomae_base_features.csv"
        enc.merge(cache, features, "videomae_eager")
        import run_videomae_baselines as heads
        heads.main(features, OUT)


if __name__ == "__main__":
    main()
