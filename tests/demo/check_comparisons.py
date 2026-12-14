"""Optional Chromium check of the packaged or static demo. No network or GPU required."""
import json
import os
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright

DEFAULT = Path(__file__).resolve().parents[2] / "src/mind_the_cache/demo/lab.html"


def recording(root, cid):
    js = (root / f"demo_assets/run-{cid}.js").read_text(encoding="utf8")
    data, images = json.loads("[" + js.strip().removeprefix("addRecording(").removesuffix(");") + "]")
    for row in data["rows"]:
        row["images"] = ["data:image/png;base64," + images[row.pop("image")]]
    return data


def check(page, html):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.set_default_timeout(8000)
    page.goto(html.as_uri() + "#race")
    assert not page.is_visible("#gpu")

    def inspect(run, label):
        rows = {row["id"]: row for row in run["rows"]}
        a, b = rows["baseline"], rows["split_unified_fixed"]
        diff = [p for p in run["order"] if a["tokens"][0][p] != b["tokens"][0][p]]
        first = next(i for i in range(1, len(run["groups"]) + 1)
                     if diff[0] in run["order"][:sum(run["groups"][:i])])
        page.click('#chapters [data-go="difference"]')
        page.click('.sections [data-go="pairs"]')
        assert label in page.inner_text("h1")
        assert page.input_value("#reader") == "fused_reader"
        for method, row in rows.items():
            if method == "baseline":
                continue
            page.select_option("#reader", method)
            count = sum(x != y for x, y in zip(a["tokens"][0], row["tokens"][0]))
            assert f"{count} of 256" in page.inner_text("#pairStats")
            assert label in page.inner_text(".provenance")
            assert "golden retriever" not in page.inner_text("main").lower()
        page.select_option("#reader", "fused_reader")
        page.click('.sections [data-go="retriever"]')
        assert label in page.inner_text("h1") and label in page.inner_text(".provenance")
        assert "golden retriever" not in page.inner_text("main").lower()
        assert f"{len(diff)} of 256" in page.inner_text("#pairStats")
        assert f"step {first}." in page.inner_text("#pairStats")
        for row in (a, b):
            assert f'{row["total"]:.2f} ms' in page.inner_text("#outcome")
        page.uncheck("#showMarks")
        # Disregard just the selected square and its outline, then compare all other pixels.
        for selector, row in (("#pairA", a), ("#pairB", b)):
            page.wait_for_function("""async ([selector,src,p])=>{
                const board = document.querySelector(selector), side = board.width, w = side / 16;
                const source = new Image();
                source.src = src;
                await source.decode();
                const ref = document.createElement("canvas");
                ref.width = ref.height = side;
                ref.getContext("2d").drawImage(source,0,0,side,side);
                const rgba = c => c.getContext("2d").getImageData(0,0,side,side).data;
                const a = rgba(board), b = rgba(ref);
                for(let i=0;i<a.length;i++){
                    const pixel=i>>2;
                    if(a[i]!==b[i] && (Math.abs(pixel%side-(p%16+.5)*w)>w/2+6 ||
                        Math.abs(Math.floor(pixel/side)-((p>>4)+.5)*w)>w/2+6))return false;
                }
                return true;
            }""", arg=[selector, row["images"][0], diff[0]])
        page.click("#nextPatch")
        assert f"2 / {len(diff)}" == page.inner_text("#patchIndex")
        page.click('[data-note="retriever"]')
        assert label in page.inner_text("#body") and "L40S" not in page.inner_text("#body")
        page.click("#dismiss")
        page.click("#openStudy")
        assert "Golden retriever" in page.inner_text("h1")
        assert page.locator(".readerMaps strong").all_text_contents() == [
            f"{n} of 256 differ" for n in (29, 9, 71)]
        page.click("#nextPatch")
        assert page.inner_text("#patchIndex").startswith("2 / ")
        page.click('[data-note="splitStudy"]')
        assert "golden retriever" in page.inner_text("#body").lower()
        page.click("#dismiss")
        page.click("#backToRun")
        assert label in page.inner_text("h1")
        page.click('.sections [data-go="pairs"]')
        assert page.input_value("#reader") == "split_unified_fixed"
        assert f"{len(diff)} of 256" in page.inner_text("#pairStats")
        page.click('.sections [data-go="difference"]')
        assert page.input_value("#reading") == "split_unified_fixed"
        page.click("#end")
        assert f"{len(diff)} of 256" in page.text_content("#differenceCount"), page.text_content("#differenceCount")

    for cid in (258, 88, 437, 33, 96, 292):
        page.click('#chapters [data-go="home"]')
        button = page.locator(f'[data-photo="{cid}"]')
        label = button.get_attribute("aria-label")
        button.click()
        inspect(recording(html.parent, cid), label)

    # Substitute a non-gallery class to test routing when reopening a GPU file.
    saved = recording(html.parent, 258)
    saved["cid"] = 89
    page.click('#chapters [data-go="race"]')
    page.click('.sections [data-go="runs"]')
    page.click("#savedRuns")
    page.set_input_files("#local", {"name": "sample.json", "mimeType": "application/json",
                                    "buffer": json.dumps(saved).encode()})
    page.wait_for_selector("#modal", state="hidden")
    assert "cockatoo" in page.inner_text(".provenance").lower()
    inspect(saved, "cockatoo")
    page.click('#chapters [data-go="home"]')
    assert "cockatoo" in page.inner_text(".choose").lower()
    assert page.get_attribute("#subjectPhoto", "src") == saved["rows"][0]["images"][0]
    assert not page.locator('[data-photo][aria-pressed="true"]').count()
    page.click("#replayIntro")
    assert page.get_attribute(".titleShot img", "src") == saved["rows"][0]["images"][0]
    page.click("#skipTitle")
    page.click("#begin")
    page.click("#pauseTour")
    assert "cockatoo" in page.inner_text(".provenance").lower()
    page.click('.sections [data-go="proof"]')
    assert "cockatoo" in page.inner_text("h1").lower()
    page.click('#chapters [data-go="home"]')
    page.click('.highlights [data-go="difference"]')
    page.click('.sections [data-go="retriever"]')
    page.reload()
    page.wait_for_selector("#pairA")
    assert "cockatoo" in page.inner_text("h1").lower()
    assert "golden retriever" not in page.inner_text("main").lower()
    page.click('#chapters [data-go="home"]')
    page.click('[data-photo="258"]')
    page.click('#chapters [data-go="difference"]')
    page.click('.sections [data-go="retriever"]')
    assert "Samoyed" in page.inner_text("h1")
    assert "77 of 256" in page.inner_text("#pairStats")
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
        for path in (sys.argv[1:] or [DEFAULT]):
            tab = browser.new_page(reduced_motion="reduce")
            check(tab, Path(path).resolve())
            tab.close()
            print(f"{path} passed six recorded comparisons and a saved non-gallery run.")
        browser.close()
