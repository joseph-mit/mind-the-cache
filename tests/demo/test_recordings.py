"""Verify the timing and agreement claims against the recordings shipped with the demo."""
import base64
import hashlib
from importlib import resources
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest

from PIL import Image

ROOT = resources.files("mind_the_cache.demo")
ASSETS = ROOT.joinpath("demo_assets")


def recording(cid):
    script = ASSETS.joinpath(f"run-{cid}.js").read_text(encoding="utf8").strip()
    run, images = json.loads("[" + script.removeprefix("addRecording(").removesuffix(");") + "]")
    return run, images


class RecordingTests(unittest.TestCase):
    def test_page_assets(self):
        html = ROOT.joinpath("lab.html").read_text(encoding="utf8")
        files = re.findall(r'(?:src|href)="demo_assets/([\w.-]+)(?:\?v=[0-9a-f]+)?"', html)
        versions = dict(re.findall(r'demo_assets/([\w.-]+)\?v=([0-9a-f]+)"', html))
        self.assertEqual(set(versions), set(files))
        for asset, version in versions.items():
            digest = hashlib.sha256(ASSETS.joinpath(asset).read_bytes()).hexdigest()
            self.assertEqual(version, digest[:12], asset)
        self.assertEqual(len(set(files)), len(files))
        self.assertEqual(sum(f.startswith("run-") for f in files), 6)
        for filename in files:
            self.assertTrue(ASSETS.joinpath(filename).is_file(), filename)

    def test_subject_photographs(self):
        gallery = ASSETS.joinpath("gallery.js").read_text(encoding="utf8")
        photos = json.loads(gallery.split("const PORTRAITS = ", 1)[1].strip().removesuffix(";"))
        self.assertEqual(set(photos), {"292", "258", "88", "96", "33", "437"})
        hero = Path(__file__).resolve().parents[2] / "docs" / "figures" / "hero.svg"
        banner = hero.read_text(encoding="utf8")
        for cid, url in photos.items():
            with self.subTest(cid=cid):
                if cid in {"292", "258", "88"}:
                    self.assertIn(url, banner)
                data = base64.b64decode(url.split(",", 1)[1], validate=True)
                with Image.open(io.BytesIO(data)) as photo:
                    photo.verify()

    def test_six_subjects_and_nine_methods(self):
        for cid in (292, 437, 88, 96, 33, 258):
            run, images = recording(cid)
            with self.subTest(cid=cid):
                self.assertEqual(run["cid"], cid)
                self.assertEqual(run["boundary"], "after_sample")
                self.assertEqual(len(run["groups"]), 32)
                self.assertEqual(sum(run["groups"]), 256)
                self.assertEqual(sorted(run["order"]), list(range(256)))
                rows = {r["id"]: r for r in run["rows"]}
                self.assertEqual(len(rows), 9)
                digests = []
                for data in images:
                    with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as im:
                        self.assertEqual((im.mode, im.size), ("RGB", (256, 256)))
                        digests.append(hashlib.sha256(im.tobytes()).hexdigest())
                for row in rows.values():
                    self.assertEqual(row["hashes"], [digests[row["image"]]])
                    self.assertEqual(len(row["tokens"][0]), 256)
                    self.assertEqual(len(row["marks"]), 32)
                    self.assertEqual(row["marks"], sorted(row["marks"]))
                    self.assertGreater(row["total"], row["marks"][-1])
                    self.assertEqual(row["times"], [row["total"]])
                for name in ("ranged_writes", "ml_patch"):
                    self.assertEqual(rows[name]["tokens"], rows["baseline"]["tokens"])
                    self.assertEqual(rows[name]["hashes"], rows["baseline"]["hashes"])

    def test_first_difference(self):
        run, _ = recording(258)
        tokens = {row["id"]: row["tokens"][0] for row in run["rows"]}
        self.assertEqual(run["seed"], 42)
        changed = [tokens["baseline"][p] != tokens["fused_reader"][p] for p in run["order"]]
        self.assertEqual(sum(changed[:sum(run["groups"][:14])]), 0)
        self.assertEqual(sum(changed[:sum(run["groups"][:15])]), 1)
        self.assertEqual(sum(changed), 117)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for the playback checks")
    def test_playback(self):
        script = Path(__file__).with_name("playback.cjs")
        subprocess.run(["node", str(script), str(ASSETS)], check=True)


if __name__ == "__main__":
    unittest.main()
