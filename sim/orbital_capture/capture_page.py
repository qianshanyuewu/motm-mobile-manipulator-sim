"""Build a local comparison page. Use --standalone to embed both videos."""

import argparse
import base64
import json
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
OUT = HERE / "generated"


def publish(source_dir, standalone):
    stats = source_dir or HERE / "results"
    media = source_dir or HERE / "media"
    # This document describes these particular trials. Revisit the written account if they change.
    data = json.loads((stats / "checks.json").read_text(encoding="utf-8"))
    trials = data["trials"]
    c = trials["capture"]
    if (
        c["outcome"] != "held"
        or c["both_ms"] != 2605
        or c["first_pad_ms"] != 2604
        or round(c["final_shift_mm"], 3) != 0.507
        or round(c["pin_rise_mm"], 1) != 55.6
        or trials["open"]["first_target_contact_ms"] is not None
        or trials["fixed_wrist"]["first_forbidden_ms"] != 5118
        or trials["spin_check"]["outcome"] != "held"
    ):
        raise ValueError("Trial results changed. Revise the report and films before bundling.")
    source = (
        (HERE / "RESEARCH.md")
        .read_text(encoding="utf-8")
        .split("<!-- report -->")[1]
        .split("<!-- files -->")[0]
    )
    article = markdown.markdown(source, extensions=["tables"])
    article = article.replace("<table>", '<div class="scroll" tabindex="0"><table>').replace(
        "</table>", "</table></div>"
    )
    for section in ("01", "02", "03", "04", "05"):
        article = article.replace("<h2>" + section, f'<h2 id="s{section}">' + section)
    page = (HERE / "capture_page.html").read_text(encoding="utf-8").replace("__REPORT__", article)
    for key, film in [("__A__", "capture.mp4"), ("__B__", "open.mp4")]:
        path = media / film
        if not path.is_file():
            raise FileNotFoundError(path)
        if standalone:
            url = "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        else:
            url = film if source_dir else "media/" + film
        page = page.replace(key, url)
    folder = source_dir or (OUT if standalone else HERE)
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "demo.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="directory containing regenerated checks and movies"
    )
    parser.add_argument(
        "--standalone", action="store_true", help="embed videos for single-file playback"
    )
    args = parser.parse_args()
    publish(args.source, args.standalone)
