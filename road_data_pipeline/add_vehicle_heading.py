"""Add ordered rear/front midpoints in car slots 13/14 (cars and trucks) to a packed package."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import math
from pathlib import Path

from PIL import Image

import label_store


def add_heading(fields, width, height):
    def pair(start):
        pts = [fields[i:i+3] for i in (start,start+3)]
        if not all(float(v)>0 for x,y,v in pts):
            return None
        return [(float(pts[0][k])+float(pts[1][k]))/2 for k in (0,1)]

    front = pair(5)
    rear = pair(11)
    if front is None or rear is None:
        return "missing_base_point"
    if math.hypot((front[0]-rear[0])*width,(front[1]-rear[1])*height)<4:
        return "short_projection"
    for slot,point in ((12,rear),(13,front)):
        fields[5+3*slot:8+3*slot] = [f"{point[0]:.7f}",f"{point[1]:.7f}","2"]
    return "ok"


VEHICLES = ("0 ", "4 ")  # car and truck rows carry the 12 car points


def finish_package(root, package):
    split = package["split"]
    name = package["package"]
    output = root/"heading_reports"
    output.mkdir(exist_ok=True)
    marker = output/(name+".json")
    path = label_store.label_path(root, split, name)
    if marker.exists():
        report = json.loads(marker.read_text())
        if report.get("labels_mtime") == path.stat().st_mtime_ns:
            return report["counts"]
    frames = label_store.read_labels(path)
    images = label_store.image_dir(root, name, package)
    size = None
    counts = Counter()
    changed = False
    for image_name, lines in frames.items():
        if not any(line.startswith(VEHICLES) for line in lines):
            continue
        if size is None:  # one camera per package
            with Image.open(images/image_name) as image:
                size = image.size
        width,height = size
        for i,line in enumerate(lines):
            if line.startswith(VEHICLES):
                fields = line.split()
                status = add_heading(fields,width,height)
                counts[status] += 1
                if status=="ok" and lines[i] != " ".join(fields):
                    lines[i] = " ".join(fields)
                    changed = True
    expected = package["counts"].get("car",0) + package["counts"].get("truck",0)
    if sum(counts.values()) != expected:
        raise ValueError(f"Vehicle count mismatch in {name}: {sum(counts.values())} != {expected}")
    if changed:
        label_store.write_labels(path, frames)
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps({"counts": dict(counts), "labels_mtime": path.stat().st_mtime_ns}), encoding="utf8")
    tmp.replace(marker)
    return counts


def finish_job(job):
    root, package = job
    return finish_package(root, package)


if __name__ == "__main__":
    import time
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("--wait",action="store_true",help="process packages as generation completes")
    parser.add_argument("--workers",type=int,default=4,help="parallel package workers")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    plan = json.loads((args.dataset/"split_plan.json").read_text())
    done = set()
    totals = Counter()
    while len(done)<len(plan):
        jobs = []
        for name in plan:
            marker = args.dataset/"packages"/(name+".json")
            if name not in done and marker.is_file():
                jobs.append((args.dataset,json.loads(marker.read_text())))
        if jobs:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for name, result in zip((package["package"] for _,package in jobs),pool.map(finish_job,jobs),strict=True):
                    totals.update(result)
                    done.add(name)
        if len(done)<len(plan):
            if not args.wait:
                raise RuntimeError("Dataset generation has not finished")
            time.sleep(10)
    (args.dataset/"heading_summary.json").write_text(json.dumps(dict(totals),indent=2),encoding="utf8")
    print(dict(totals))
