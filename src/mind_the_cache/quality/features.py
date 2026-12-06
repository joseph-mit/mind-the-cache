"""Save per-image Inception features for a paired FID bootstrap (model-studies fid-uncertainty).

Uses torch-fidelity's FID extractor (inception-v3-compat, 2048-d pool features), the
same features behind --eval_fid's FID and the ADM reference statistics. Images are the
numbered PNGs written by mind_the_cache.evaluation.evaluate ("00000.png", ...). Image i has class
i // (N / classes), so two runs generated with the same seed pair by image id.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image


@torch.inference_mode()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image_dir")
    p.add_argument("out_npz")
    p.add_argument("--classes", type=int, default=1000)
    p.add_argument("--batch", type=int, default=250)
    a = p.parse_args(argv)

    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

    paths = sorted(Path(a.image_dir).glob("*.png"), key=lambda q: int(q.stem))
    if not paths:
        raise SystemExit(f"No PNGs in {a.image_dir}")
    ids = np.array([int(q.stem) for q in paths], dtype=np.int64)
    n = len(ids)
    if n % a.classes:
        raise SystemExit(f"{n} images do not divide evenly into {a.classes} classes")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fe = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).to(dev).eval()
    feats = np.empty((n, 2048), dtype=np.float64)
    for s in range(0, n, a.batch):
        batch = [np.asarray(Image.open(q).convert("RGB")) for q in paths[s:s + a.batch]]
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).contiguous().to(dev)  # uint8 NCHW
        feats[s:s + len(batch)] = fe(x)[0].double().cpu().numpy()
        if (s // a.batch) % 20 == 0:
            print(f"  {s + len(batch)}/{n}", flush=True)

    np.savez(a.out_npz, features=feats, image_ids=ids, class_ids=ids // (n // a.classes))
    print(f"Saved {n} x 2048 features to {a.out_npz}")
