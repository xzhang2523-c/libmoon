"""Extract tick-calibrated coordinates from the Ours row of Xu et al. Fig. 9."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

URL = "https://people.csail.mit.edu/jiex/papers/PGMORL/supp.pdf"


def extract(path):
    import pymupdf
    with pymupdf.open(path) as doc:
        paths = doc[8].get_drawings()
    # The figure uses PDF points, top-left origin. Identify tick marks by orientation.
    panels = {"Ant": (317, [1000, 2000, 3000], range(0, 2501, 500)),
              "HalfCheetah": (74, range(500, 2501, 500), range(500, 2501, 500)),
              "Swimmer": (236, [0, 100, 200], range(20, 141, 20))}
    result = {}
    for task, (left, xticks, yticks) in panels.items():
        marks, xs, ys = [], [], []
        for item in paths:
            r = item["rect"]
            if not (left - 2 < r.x0 < left + 60 and 84 < r.y0 < 151):
                continue
            if len(item["items"]) == 8 and np.allclose(item["fill"], [1, 99/255, 71/255]):
                marks.append(((r.x0+r.x1)/2, (r.y0+r.y1)/2))
            elif r.width < 0.01 and 1 < r.height < 2 and r.y0 > 150:
                xs.append(r.x0)
            elif r.height < 0.01 and 1 < r.width < 2 and r.x0 < left:
                ys.append(r.y0)
        xfit = np.polyfit(sorted(xs), list(xticks), 1)
        yfit = np.polyfit(sorted(ys, reverse=True), list(yticks), 1)
        m = np.array(marks)
        points = np.column_stack((np.polyval(xfit, m[:, 0]), np.polyval(yfit, m[:, 1])))
        ends = points[[points[:, 0].argmin(), points[:, 0].argmax()]]
        result[task] = ends.round(2).tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help=URL)
    args = parser.parse_args()
    print(hashlib.sha256(args.pdf.read_bytes()).hexdigest())
    print(extract(args.pdf))
