"""Extract Fig. 7 GraphCR-2000 bar tops from the local PDF with PyMuPDF."""
from pathlib import Path
import hashlib
import json

import pymupdf

pdf = Path("paper/graphCR.pdf")
doc = pymupdf.open(pdf)
page = doc[17]
paths = page.get_drawings()
color = (27 / 255, 79 / 255, 14 / 255)
rectangles = sorted((p["rect"] for p in paths if p["fill"] and
                     all(abs(a - b) < 0.012 for a, b in zip(p["fill"], color))
                     and p["rect"].height > 30), key=lambda r: (r.y0 > 180, r.x0))
panels = (("dexter_c0", (0.3, 0.5, 0.7)), ("dexter_c50", (0.3, 0.5, 0.7)),
          ("dexter_c100", (0.3, 0.5, 0.7)), ("musicbrainz", (0.35, 0.4, 0.45)),
          ("wdc", (-1,)))
bars = []
i = 0
for dataset, thresholds in panels:
    top, bottom = ((85.022, 175.922) if dataset.startswith("dexter")
                   else (206.594, 297.494))
    # The upper and lower axis box rules coincide with ticks 1.0 and 0.5.
    # Verify the bounds come from horizontal vector lines on the PDF page.
    for y in (top, bottom):
        assert any(item[0] == "l" and abs(item[1].y-y) < 0.002 and
                   abs(item[2].y-y) < 0.002 and abs(item[2].x-item[1].x) > 100
                   for p in paths for item in p["items"])
    for threshold in thresholds:
        rect = rectangles[i]
        i += 1
        f1 = 1 - 0.5 * (rect.y0 - top) / (bottom - top)
        bars.append(dict(id=f"{dataset}_{threshold}_31", dataset=dataset, threshold=threshold,
                         f1=f1, digitization_tolerance=0.001, legacy_plot_tolerance=0.01,
                         bar_top_y=rect.y0, bar_left_x=rect.x0, y_at_1=top, y_at_point5=bottom))
assert i == len(rectangles) == 13
out = dict(doi="10.1145/3735511", pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
           figure=7, physical_page=18, article_page="7:18", chart_method="GraphCR-2000",
           unit="PDF point", estimate="Vector digitization, not published numerical data", bars=bars)
Path("research/reports/GRAPHCR_FIGURE7_DIGITIZATION.json").write_text(
    json.dumps(out, indent=2) + "\n", encoding="utf-8")
print([(b["id"], round(b["f1"], 6)) for b in bars])

