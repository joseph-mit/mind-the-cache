"""Request manifests on the CPU: input digests and matched guidance, no CUDA or real weights."""
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest

from mind_the_cache.benchmarks.request import manifest
from mind_the_cache.cache.schedule import load_groups
from mind_the_cache.records import write


class ManifestTests(unittest.TestCase):
    def test_input_digests_and_matched_guidance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "weights").write_bytes(b"constructed fixture; not model weights")
            write(root / "orders.json", [list(range(256))])
            files = dict(checkpoint=root / "weights", tokenizer=root / "weights", orders=root / "orders.json")
            opts = Namespace(resolution=256, steps=20, group_order="released", cfg=4.8,
                             blocks=7, warmups=2, batch=1, order_offset=0, seed=41,
                             cells=["HH-masked"], logit_atol=.15, cache_atol=.08, rtol=.02)
            first = manifest(opts, files, load_groups(256, 20))
            opts.steps = 32
            second = manifest(opts, files, load_groups(256, 32))
            self.assertEqual(first["inputs"], second["inputs"])
            self.assertEqual(first["run"]["cfg"], second["run"]["cfg"])
            self.assertEqual(first["run"]["internal_batch"], 2)
            self.assertNotIn("platform", first)
            write(root / "orders.json", [[0] * 256])
            with self.assertRaisesRegex(ValueError, "permutation"):
                manifest(opts, files, load_groups(256, 32))


if __name__ == "__main__":
    unittest.main()
