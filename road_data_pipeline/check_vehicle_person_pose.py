"""Validate the exported pose dataset and render a combined annotation example."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

import label_store

CAR = [(0,1),(2,3),(0,2),(1,3),(4,5),(6,7),(4,6),(5,7),
       (8,9),(10,11),(8,10),(9,11),(0,4),(1,5),(2,6),(3,7),
       (4,8),(5,9),(6,10),(7,11)]
PERSON = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
          (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]


def draw_preview(image_path, rows, target):
    with Image.open(image_path) as src:
        image = src.convert("RGB")
    draw = ImageDraw.Draw(image)
    w,h = image.size
    for cls,box,points in rows:
        edges,color = [(CAR,"gold"),(PERSON,"deepskyblue"),
                       ([(i,i+1) for i in range(14)],"lime"),([],"magenta"),
                       (CAR,"orangered"),([],"violet")][cls]
        cx,cy,bw,bh = box
        draw.rectangle(((cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h),outline=color,width=1)
        for a,b in edges:
            x,y,v = points[a]
            xx,yy,vv = points[b]
            if v and vv:
                draw.line((x*w,y*h,xx*w,yy*h),fill=color,width=2)
        for x,y,v in points:
            if v:
                draw.ellipse((x*w-2,y*h-2,x*w+2,y*h+2),fill="white" if v==2 else "orange")
        if cls in (0,4) and points[12][2] and points[13][2]:
            rx,ry,_ = points[12]
            fx,fy,_ = points[13]
            dx,dy = (fx-rx)*w,(fy-ry)*h
            length = math.hypot(dx,dy)
            ux,uy = dx/length,dy/length
            tx,ty = fx*w+12*ux,fy*h+12*uy
            draw.line((rx*w,ry*h,tx,ty),fill="turquoise",width=4)
            draw.polygon([(tx,ty),(tx-9*ux+4*uy,ty-9*uy-4*ux),
                          (tx-9*ux-4*uy,ty-9*uy+4*ux)],fill="turquoise")
    image.save(target,quality=92)


def read_rows(lines, file):
    rows = []
    for line in lines:
        values = line.split()
        # 0 car, 1 person, 2 roadlane, 3 traffic_sign, 4 truck (car points), 5 motorcycle (box)
        if len(values) != 56 or values[0] not in {"0","1","2","3","4","5"}:
            raise ValueError(f"Invalid pose row: {file}")
        cls = int(values[0])
        box = list(map(float,values[1:5]))
        if not (all(0<=n<=1 for n in box) and min(box[2:])>0):
            raise ValueError(f"Invalid box: {file}")
        points = []
        for i in range(17):
            x,y,v = map(float,values[5+3*i:8+3*i])
            if not (0<=x<=1 and 0<=y<=1 and v in (0,1,2)
                    and (v or (x==y==0)) and (i < (14,17,15,0,14,0)[cls] or v==0)):
                raise ValueError(f"Invalid point: {file}")
            points.append((x,y,v))
        if cls in (0,4):
            if points[12][2] != points[13][2]:
                raise ValueError(f"Incomplete heading: {file}")
            if points[12][2]:
                for slot,a,b in ((12,2,3),(13,0,1)):
                    if not points[a][2] or not points[b][2] or any(
                        abs(points[slot][k]-(points[a][k]+points[b][k])/2)>2e-7 for k in (0,1)):
                        raise ValueError(f"Heading midpoint mismatch: {file}")
        rows.append((cls,box,points))
    return rows


def check(root, preview_only, only_built=False, on_package=None):
    """only_built: validate the packages that have a build marker and list the rest
    under "unbuilt_packages" instead of failing (partial / per-package runs)."""
    plan = json.loads((root/"split_plan.json").read_text())
    counts = Counter()
    unbuilt = []
    if only_built:
        unbuilt = [n for n in plan if not label_store.read_marker(root, n)]
        plan = {n: s for n, s in plan.items() if n not in unbuilt}
    chosen = None
    best = 0
    for name,split in plan.items():
        path = label_store.label_path(root,split,name)
        frames = label_store.read_labels(path)
        report = label_store.read_marker(root,name)
        images = label_store.image_dir(root,name,report)
        if not preview_only:
            if not report or report.get("label_format") != label_store.FORMAT:
                raise ValueError(f"Missing or legacy package marker: {name}")
            on_disk = {p.name for p in images.glob("*.jpg") if not p.name.startswith("._")}
            skipped = {s_[0] for s_ in report["skipped"]}
            if (not set(frames) <= on_disk or len(frames) != report["counts"].get("images",0)
                    or set(frames) & skipped or len(frames)+len(skipped) != report["candidates"]):
                raise ValueError(f"Coverage mismatch: {name}")
        for image_name, lines in frames.items():
            rows = read_rows(lines, f"{path}#{image_name}")
            counts[split+"_images"] += 1
            counts[split+"_instances"] += len(rows)
            counts[split+"_vehicle_headings"] += sum(cls in (0,4) and pts[12][2]>0 for cls,box,pts in rows)
            for cls,_,_ in rows:
                counts[f"{split}_{('car','person','roadlane','traffic_sign','truck','motorcycle')[cls]}"] += 1
            if {0,1}.issubset({cls for cls,_,_ in rows}):
                counts[split+"_both_classes"] += 1
                quality = max(box[3]*sum(v==2 for x,y,v in pts) for cls,box,pts in rows if cls==1)
                if quality > best:
                    best = quality
                    chosen = (images/image_name,rows)
            if preview_only and chosen and counts[split+"_images"]>=160:
                break
        if on_package:
            on_package(name, len(plan))
        if preview_only and chosen:
            break
    if chosen:
        draw_preview(*chosen,root/"preview.jpg")
    if not preview_only:
        counts["packages"] = len(plan)
        report = dict(counts) | ({"unbuilt_packages": unbuilt} if unbuilt else {})
        (root/"validation.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    if not chosen:
        counts["preview"] = "no_joint_vehicle_person_image"
    print(dict(counts))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--preview-only",action="store_true")
    args = parser.parse_args()
    check(args.root,args.preview_only)
