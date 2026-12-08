"""Fixed-view CAD inspection sample. Requires Pillow >= 10.1 and NumPy.

python inspect_parts.py AI_sample_CAD --out inspection
python inspect_parts.py AI_sample_CAD/TestCase2 --out inspection/case2

Input views must already approximately match. Scores and thresholds are
development heuristics. An absent_at_site result assumes the site is clear
and visible. It cannot rule out displacement or occlusion. The JSON includes
all stencil IDs. The image labels only contours large enough to score.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


COLORS = {"present": "#19dc88", "absent_at_site": "#ff495d", "review": "#ffc34b"}
LANCZOS = Image.Resampling.LANCZOS


def gray_array(image, blur):
    return np.asarray(image.convert("L").filter(ImageFilter.GaussianBlur(blur)), dtype=np.float32)


def contour(mask):
    padded = np.pad(mask, 1, constant_values=False)
    inner = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return mask & ~inner


def make_template(mask, allowed_neighbor):
    boundary = contour(mask)
    # Use only boundaries owned by the inspected feature (e.g. outer washer rim).
    nearby = Image.fromarray(allowed_neighbor).filter(ImageFilter.MaxFilter(3))
    y, x = np.where(boundary & np.asarray(nearby))
    step = max(1, len(x) // 700)
    x, y = x[::step], y[::step]
    gy, gx = np.gradient(gray_array(Image.fromarray(mask), 1.2))
    gx, gy = gx[y, x], gy[y, x]
    norm = np.maximum(1, np.hypot(gx, gy))
    return x, y, gx / norm, gy / norm


def match(template, gradients, center, radius):
    x, y, nx, ny = template
    gy, gx = gradients
    height, width = gx.shape
    best_score, best_offset = -1, center
    # Visit the nearest offsets first so ties favor the calibrated pose.
    offsets = sorted(((i, j) for i in range(-radius, radius+1) for j in range(-radius, radius+1)),
                     key=lambda pair: pair[0]**2 + pair[1]**2)
    for i, j in offsets:
        dx, dy = center[0]+i, center[1]+j
        xx, yy = np.clip(x+dx, 0, width-1), np.clip(y+dy, 0, height-1)
        strength = np.abs(gx[yy, xx]*nx + gy[yy, xx]*ny)
        # Saturation keeps a single specular highlight from dominating the fit.
        score = np.minimum(strength / 12, 1).mean()
        if score > best_score:
            best_score, best_offset = float(score), (dx, dy)
    return best_score, best_offset


def hole_support(gray, points, center, radius):
    # A dark circular bore inside the expected head is positive evidence of
    # empty mounting hardware. Measure the outward intensity step around it.
    angles = np.arange(32) * (2*np.pi/32)
    unit_x, unit_y = np.cos(angles), np.sin(angles)
    cx, cy = points[0] + center[0], points[1] + center[1]
    if min(cx, cy, gray.shape[1]-1-cx, gray.shape[0]-1-cy) < radius + 6:
        return 0.0
    best = 0.0
    for dx in range(-4, 5, 2):
        for dy in range(-4, 5, 2):
            for ratio in (0.58, 0.68, 0.78):
                def ring(r):
                    x = np.rint(cx + dx + r*unit_x).astype(int)
                    y = np.rint(cy + dy + r*unit_y).astype(int)
                    return gray[y, x]
                step = ring(radius*ratio+2.5) - ring(radius*ratio-2.5)
                best = max(best, float((step >= 5).mean()))
    return best


def reference(case):
    mapping = json.loads((case / "0000.json").read_text())
    name, rows = next(iter(mapping.items()))
    mask_path = case / name
    if not mask_path.is_file():
        candidates = list(case.glob("*[Mm]ask*.bmp"))
        if len(candidates) != 1:
            raise ValueError("Specify a case with one matching stencil bitmap")
        mask_path = candidates[0]
    with Image.open(mask_path) as bmp:
        red = bmp.getchannel("R")
    counts = np.bincount(np.asarray(red).ravel(), minlength=256)
    cad = Image.open(case / "FG_00.png").convert("RGB")
    if red.size != cad.size:
        raise ValueError("CAD and stencil sizes differ")
    size = (min(1280, cad.width), round(cad.height*min(1280, cad.width)/cad.width))
    labels = np.asarray(red.resize(size, Image.Resampling.NEAREST))
    areas = np.bincount(labels.ravel(), minlength=256)
    housing = max(rows, key=lambda row: counts[row["StencilValue"]])["StencilValue"]
    items = []
    for row in rows:
        idx = row["StencilValue"]
        mask = labels == idx
        # A washer's inner border also belongs to the head. Score its outer rim
        # against the mounting surface so a surviving head cannot verify the washer.
        if "washer" in row["Name"].lower() or areas[idx] >= 0.05 * labels.size:
            allowed = (labels == 0) | (areas[labels] > areas[idx])
        else:
            allowed = ~mask
        y, x = np.where(mask)
        if not len(x):
            items.append((row, int(counts[idx]), None, False, None, None))
            continue
        left, right = max(0, x.min()-6), x.max()+7
        top, bottom = max(0, y.min()-6), y.max()+7
        crop = np.s_[top:bottom, left:right]
        local = mask[crop]
        tx, ty, nx, ny = make_template(local, allowed[crop])
        tmpl = (tx+left, ty+top, nx, ny)
        core = Image.fromarray(local).filter(ImageFilter.MinFilter(5))
        measurable = bool(tmpl is not None and len(tmpl[0]) >= 30 and core.getbbox())
        shape = ((float(x.mean()), float(y.mean())), np.sqrt(len(x)/np.pi))
        ey, ex = np.where(contour(local))
        items.append((row, int(counts[idx]), tmpl, measurable, shape, (ex+left, ey+top)))
    anchor = make_template(labels == housing, labels == 0)
    if not len(anchor[0]):
        raise ValueError("Housing has no silhouette for alignment")
    return cad.size, cad.resize(size, LANCZOS), items, anchor


def inspect(photo, ref, out):
    start = time.perf_counter()
    native_size, cad, items, anchor = ref
    with Image.open(photo) as source:
        if source.size != native_size:
            raise ValueError("Photo dimensions differ from this fixed-view reference")
        real = source.convert("RGB").resize(cad.size, LANCZOS)
    gray = gray_array(real, 0.9)
    gradients = np.gradient(gray)
    alignment, center = match(anchor, gradients, (0, 0), 15)
    overlays = [cad.copy(), real.copy()]
    rows, marks = [], []
    for row, pixels, template, measurable, shape, outline in items:
        idx = row["StencilValue"]
        bore = None
        status, reason, score, offset = "review", "insufficient visible geometry", None, center
        if not pixels:
            status, reason = "not_visible_in_cad", "zero stencil pixels"
        elif alignment < 0.38 or max(map(abs, center)) == 15:
            reason = "housing alignment failed"
        elif measurable:
            score, offset = match(template, gradients, center, 5)
            status, reason = "review", "partial or ambiguous contour evidence"
            if "bolt" in row["Name"].lower() or "hex nut style" in row["Name"].lower():
                bore = hole_support(gray, shape[0], center, shape[1])
            if score >= 0.43:
                status, reason = "present", "supported contour near projected site"
            elif score < 0.32 and bore is not None and bore >= 0.85:
                status, reason = "absent_at_site", "weak head contour and smaller dark circular opening"
            elif score < 0.12:
                status, reason = "absent_at_site", "very weak contour in aligned fixed view"
        rows.append({**row, "cad_visible_pixels": pixels, "status": status,
                     "reason": reason, "contour_score": None if score is None else round(score, 3),
                     "bore_support": bore, "offset_preview_px": list(offset)})
        if pixels and measurable:
            marks.append((status, idx, outline, offset))
    for status, idx, (x, y), offset in sorted(marks, key=lambda mark: mark[0] == "absent_at_site"):
        for panel, (dx, dy) in zip(overlays, [(0, 0), offset if status == "present" else center]):
            draw = ImageDraw.Draw(panel)
            points = list(zip((x+dx).tolist(), (y+dy).tolist()))
            draw.point(points, fill=COLORS[status])
            draw.point([(a+1, b) for a,b in points], fill=COLORS[status])
            pos = (int(np.median(x)+dx), int(np.percentile(y, 10)+dy))
            draw.text(pos, str(idx), fill=COLORS[status], stroke_width=1, stroke_fill="black")
    w, h = cad.size
    sheet = Image.new("RGB", (2*w, h+82), "#17242c")
    for k, panel in enumerate(overlays):
        sheet.paste(panel, (k*w, 42))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 8), "CAD reference  /  stencil IDs", fill="white", font_size=22)
    draw.text((w+12, 8), "Inspected photo  /  " + photo.name, fill="white", font_size=22)
    draw.text((12, h+50), "Green  /  present      Red  /  absent at expected site      Amber  /  review",
              fill="white", font_size=19)
    missing = ", ".join(str(r["StencilValue"]) for r in rows if r["status"] == "absent_at_site")
    draw.text((w+12, h+50), "Flagged stencil IDs   " + (missing or "none"), fill="white", font_size=19)
    sheet.save(out / (photo.stem + ".jpg"), quality=90)
    result = {"photo": photo.name, "preview_size": cad.size, "alignment_score": round(alignment, 3),
              "alignment_offset_preview_px": center, "parts": rows,
              "elapsed_seconds_including_overlay": round(time.perf_counter()-start, 3)}
    (out / (photo.stem + ".json")).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    ref = reference(args.case)
    for path in sorted(args.case.glob("BG_*.png")):
        inspect(path, ref, args.out)
