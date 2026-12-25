"""Vector Table 7 and Figure 4. Uses only the saved predictions and aggregate CSVs."""

import argparse
import csv
import math
import os
from pathlib import Path

import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from . import DEFAULT_OUTPUT, METHODS, SEEDS, N

FONTDIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
fonts = ["Times-Roman", "Times-Bold", "Times-Italic", "Helvetica", "Helvetica-Bold"]
for i, f in enumerate(("times", "timesbd", "timesi", "arial", "arialbd")):
    q = FONTDIR / (f + ".ttf")
    if q.is_file():
        fonts[i] = "Book" + str(i)
        pdfmetrics.registerFont(TTFont(fonts[i], str(q)))
W = 1200
INK = "#101115"
SUB = "#444953"
BLUE = "#184AD7"
RED = "#E82026"
ORANGE = "#EE8900"
CONNECT = "#FF6953"


def load(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


keys = ["lmin", "soft_lmin", "Spacing", "Sparsity", "HV", "IP", "Cross Angle", "PBI", "Span"]
higher = {0, 1, 4, 8}
order = ["COSMOS", "Agg-LS", "SmoothTche", "Agg-Tche", "EPO", "PMGDA"]


class PaperFigures:
    def __init__(self, output):
        self.output = output
        self.table = load(output / "Table7.csv")
        self.predictions = load(output / "predictions.csv")
        if [row["Method"] for row in self.table] != list(METHODS) or len(self.predictions) != len(
            METHODS
        ) * N * len(SEEDS):
            raise ValueError("Expected the full VLMOP2 benchmark output")

    def text(self, x, y, s, sz=15, face=0, align="center", color=INK):
        self.c.setFillColor(HexColor(color))
        self.c.setFont(fonts[face], sz)
        {
            "left": self.c.drawString,
            "center": self.c.drawCentredString,
            "right": self.c.drawRightString,
        }[align](x, self.height - y, s)

    def line(self, x, y, X, Y, color=INK, lw=1):
        self.c.setLineWidth(lw)
        self.c.setStrokeColor(HexColor(color))
        self.c.line(x, self.height - y, X, self.height - Y)

    def path(self, points, col, w):
        p = self.c.beginPath()
        p.moveTo(points[0][0], self.height - points[0][1])
        for x, y in points[1:]:
            p.lineTo(x, self.height - y)
        self.c.setLineWidth(w)
        self.c.setStrokeColor(HexColor(col))
        self.c.drawPath(p, stroke=1, fill=0)

    def dot(self, x, y, r, col):
        self.c.setFillColor(HexColor(col))
        self.c.circle(x, self.height - y, r, fill=1, stroke=0)

    def direction(self, x, y, up):
        sign = -1 if up else 1
        self.line(x, y - sign * 4, x, y + sign * 4, SUB, 0.9)
        self.path(
            [(x - 2.6, y + sign * 1.1), (x, y + sign * 4.3), (x + 2.6, y + sign * 1.1)], SUB, 0.9
        )

    def table_at(self, t):
        self.text(600, t + 26, "Table 7.  Pareto set learning results on VLMOP2", 21)
        left = 23
        widths = [111, 110, 114, 112, 116, 108, 108, 128, 119, 128]
        assert sum(widths) + 2 * left == W
        edges = [left + sum(widths[:k]) for k in range(len(widths) + 1)]
        mid = [(a + b) / 2 for a, b in zip(edges, edges[1:])]
        self.line(left, t + 41, W - left, t + 41, lw=1.85)
        self.line(left, t + 75, W - left, t + 75, lw=1.05)
        self.text(left + 5, t + 63, "Method", 17, 0, "left")
        for k, name in enumerate(keys):
            x = mid[k + 1]
            if k in (0, 1):
                prefix = "l" if k == 0 else "sl"
                self.text(x - 14, t + 63, prefix, 18.2, 2)
                self.text(x - 10, t + 66.5, "min", 11.6, 0, "left")
                self.direction(x + 15, t + 58, k in higher)
            else:
                width = pdfmetrics.stringWidth(name, fonts[0], 16.8)
                self.text(x - 6, t + 63, name, 16.8)
                self.direction(x + width / 2 + 2, t + 58, k in higher)
        for x in edges[1:-1]:
            self.line(x, t + 49, x, t + 68, "#373B40", 1)
            self.line(x, t + 81, x, t + 215, "#565A61", 0.72)
        for j, row in enumerate(self.table):
            y = t + 96 + j * 22.7
            self.text(left + 5, y, row["Method"], 16.6, 0, "left")
            for k, key in enumerate(keys):
                mean = float(row[key + "_mean"])
                std = float(row[key + "_std"])
                best = (max if k in higher else min)(float(r[key + "_mean"]) for r in self.table)
                label = f"{mean:.3f} ({std:.3f})"
                face = int(mean == best)
                assert pdfmetrics.stringWidth(label, fonts[face], 15.9) < widths[k + 1] - 4
                self.text(mid[k + 1], y, label, 15.9, face)
        self.line(left, t + 221, W - left, t + 221, lw=1.85)
        self.text(
            left + 3,
            t + 241,
            "Mean (population SD) over 5 seeds.  Bold indicates the best unrounded mean in each column.",
            13.1,
            0,
            "left",
            SUB,
        )
        self.text(
            W - left - 3,
            t + 241,
            "Spacing and Sparsity × 100.  Cross Angle in degrees.  HV reference (1, 1).",
            13.1,
            0,
            "right",
            SUB,
        )

    def axis_label(self, x, y, i, rotate=False):
        self.c.saveState()
        self.c.translate(x, self.height - y)
        if rotate:
            self.c.rotate(90)
        self.c.setFont(fonts[2], 13.2)
        self.c.setFillColor(HexColor(INK))
        self.c.drawString(-4, 0, "f")
        self.c.setFont(fonts[0], 9)
        self.c.drawString(0.7, -2, str(i))
        self.c.restoreState()

    def panel(self, t, i, name):
        pts = [r for r in self.predictions if r["Method"] == name and int(r["Seed"]) == 0]
        assert [int(r["Index"]) for r in pts] == list(range(1, 21))
        x0 = 43 + i * 196
        w = 159.5
        unit = w / 1.46
        h = 1.09 * unit
        y0 = t + 12

        def xy(x, y):
            return x0 + (x + 0.23) * unit, y0 + (1.04 - y) * unit

        self.c.setLineCap(0)
        for k in range(-1, 7):
            x = xy(k / 5, 0)[0]
            self.line(x, y0 + h, x, y0 + h + 3, lw=0.78)
            self.text(x, y0 + h + 12.6, f"{k / 5:.1f}", 8.35, 3)
        for k in range(6):
            y = xy(0, k / 5)[1]
            self.line(x0 - 3, y, x0, y, lw=0.78)
            self.text(x0 - 4.8, y + 2.8, f"{k / 5:.1f}", 8.35, 3, "right")
        self.axis_label(x0 + w / 2, y0 + h + 26, 1)
        self.axis_label(x0 - 22, y0 + h / 2, 2, True)
        p = [xy(0.4 * float(r["p1"]), 0.4 * float(r["p2"])) for r in pts]
        f = [xy(float(r["f1"]), float(r["f2"])) for r in pts]
        front = [
            xy(1.0 - math.exp(-((v - 1) ** 2)), 1.0 - math.exp(-((v + 1) ** 2)))
            for v in (1 - j / 300 for j in range(601))
        ]
        self.c.setLineJoin(1)
        for a, b in zip(p, f):
            self.line(*a, *b, CONNECT, 0.58)
        self.path(front, RED, 1.55)
        self.path(p, BLUE, 1.05)
        self.path(f, ORANGE, 0.74)
        for a in p:
            self.dot(*a, 1.29, BLUE)
        for b in f:
            self.dot(*b, 1.81, "#BC4A00")
            self.dot(*b, 1.4, "#FFAC0B")
        self.c.setStrokeColor(HexColor(INK))
        self.c.setLineWidth(0.83)
        self.c.rect(x0, self.height - y0 - h, w, h, fill=0, stroke=1)
        # Keep the same scales and the same three legend entries on all axes.
        lx = x0 + w - 70
        ly = y0 + 4.5
        self.c.setStrokeColor(HexColor("#B8BDC2"))
        self.c.setFillColor(HexColor("#FFFFFF"))
        self.c.setLineWidth(0.56)
        self.c.roundRect(lx, self.height - ly - 32.8, 65.8, 32.8, 2.1, fill=1, stroke=1)
        for j, (label, col) in enumerate(
            [("Preference", BLUE), ("Objectives", ORANGE), ("True PF", RED)]
        ):
            yy = ly + 7.2 + 9.2 * j
            self.line(lx + 4, yy, lx + 19, yy, col, 1.25)
            if j < 2:
                self.dot(lx + 11.5, yy, 1.4, col)
            self.text(lx + 22, yy + 2.55, label, 8.05, 3, "left")
        self.text(x0 + w / 2, y0 + h + 52, "(" + chr(97 + i) + ") " + name, 20.7)

    def figure_at(self, t):
        for i, name in enumerate(order):
            self.panel(t, i, name)
        self.text(
            W / 2,
            t + 221,
            "Figure 4.  Predicted Pareto solutions by six PSL solvers on VLMOP2",
            22.5,
        )
        self.text(
            W / 2,
            t + 243,
            "Seed 0.  Each line joins a preference (scaled by 0.4 for display) to its predicted objectives.  The red curve is the analytical Pareto front.",
            14,
            0,
            "center",
            SUB,
        )

    def export(self, name, height, with_table, with_fig):
        self.height = height
        file = self.output / (name + ".pdf")
        self.c = canvas.Canvas(str(file), pagesize=(W, self.height), pageCompression=1, invariant=1)
        self.c.setTitle("VLMOP2 Pareto set learning | " + name)
        self.c.setAuthor("LibMOON+ reproduction")
        if with_table:
            self.table_at(2)
        if with_fig:
            self.figure_at(271 if with_table else 8)
        self.c.showPage()
        self.c.save()
        with pdfium.PdfDocument(str(file)) as doc:
            page = doc[0]
            bitmap = page.render(scale=3.5)
            bitmap.to_pil().save(self.output / (name + ".png"), dpi=(252, 252))
            bitmap.close()
            page.close()
        print("Exported", name)

    def render(self):
        self.export("Table7", 257, True, False)
        self.export("Figure4", 266, False, True)
        self.export("VLMOP2-PSL", 532, True, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    PaperFigures(parser.parse_args().output).render()
