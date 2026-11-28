"""Compact on-disk label store for the pose dataset (standard library only).

Why: the external drive is exFAT with 256 KiB clusters, so one 1 KB YOLO .txt per frame
costs 256 KiB (plus a 256 KiB macOS ._ sidecar). 117k frames took 39 GB for 0.2 GB of
text, and copying every JPEG into pose_dataset/images took another 51 GB. Now:

    pose_dataset/
      split_plan.json                    {package: "train" | "val"}
      packages/<package>.json            build marker; "image_dir" points at the raw frames
      labels/<split>/<package>.txt       ONE file per package (format below)
      ...reports, tracks/, world/ ...

    labels/<split>/<package>.txt:
      # <image file name>                one header per frame, in time order (also for
      <class> <cx> <cy> <w> <h> <x y v>*17   frames without objects), followed by that
      ...                                frame's YOLO-pose rows (unchanged 56-field lines)

Images are never copied: the marker's "image_dir" is the raw package folder (relative to
the pose dataset when possible, e.g. "../../dataset1116/compress/<package>"). Training
data in the usual images/ + labels/ YOLO layout is produced on demand by the viewer's
"export dataset" (or export_yolo below) on a disk with small clusters.

Every pipeline step reads with read_labels() and writes with write_labels() (atomic).
read_final() applies the viewer's web_edits (final labels); labels_sha1() is a cache stamp;
frame_time_ns() parses the timestamp in the image name. The build marker should also record
"image_size": [w, h] (all current frames are 1280x720).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

FORMAT = "packed-v1"

# Training export only.  The on-disk annotation format deliberately remains the
# 56-field / 17-slot format documented above.
TRAINING_CLASS_NAMES = ("car", "truck", "person", "motorcycle")
TRAINING_CLASS_MAP = {0: 0, 4: 1, 1: 2, 5: 3}
POSE12_FLIP_IDX = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10)
POSE12_OKS_SIGMAS = (0.079, 0.079, 0.072, 0.072, 0.062, 0.062,
                     0.107, 0.107, 0.087, 0.087, 0.089, 0.089)
_POSE12_SLOTS = {0: tuple(range(12)), 4: tuple(range(12)),
                 1: tuple(range(5, 17)), 5: ()}


def label_path(pose: Path, split: str, package: str) -> Path:
    return Path(pose) / "labels" / split / f"{package}.txt"


def read_labels(path: Path) -> dict[str, list[str]]:
    """{image name: [YOLO lines]} in file (time) order. Missing file -> {}."""
    frames: dict[str, list[str]] = {}
    path = Path(path)
    if not path.is_file():
        return frames
    current = None
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith("# "):
            current = line[2:].strip()
            frames[current] = []
        elif line.strip():
            if current is None:
                raise ValueError(f"{path}: label row before the first '# <image>' header")
            frames[current].append(line.strip())
    return frames


def dump_labels(frames: dict[str, list[str]]) -> str:
    out = []
    for name, rows in frames.items():
        if "\n" in name or not name:
            raise ValueError(f"Invalid image name {name!r}")
        out.append(f"# {name}\n")
        out.extend(row.strip() + "\n" for row in rows if row.strip())
    return "".join(out)


def write_labels(path: Path, frames: dict[str, list[str]]) -> None:
    """Atomic replace; a reader never sees a half-written package."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(dump_labels(frames), encoding="ascii")
    tmp.replace(path)


def read_marker(pose: Path, package: str) -> dict:
    path = Path(pose) / "packages" / f"{package}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def relative_image_dir(pose: Path, image_dir: Path) -> str:
    """Store the raw folder relative to the pose dataset when they share a drive."""
    try:
        return os.path.relpath(Path(image_dir).resolve(), Path(pose).resolve()).replace(os.sep, "/")
    except ValueError:  # different Windows drives
        return str(Path(image_dir).resolve())


def image_dir(pose: Path, package: str, marker: dict | None = None) -> Path:
    marker = marker if marker is not None else read_marker(pose, package)
    raw = marker.get("image_dir")
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else (Path(pose) / p).resolve()
    split = marker.get("split", "")
    return Path(pose) / "images" / split / package  # legacy copied layout


def packages(pose: Path):
    """(name, split, marker) for every built package, sorted by name."""
    pose = Path(pose)
    plan_path = pose / "split_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else {}
    for marker_path in sorted((pose / "packages").glob("*.json")):
        if marker_path.name.startswith("._"):
            continue
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        name = marker.get("package", marker_path.stem)
        yield name, marker.get("split", plan.get(name, "")), marker


def labels_sha1(path: Path) -> str:
    """Content hash of a package's packed labels (cache stamp for later steps)."""
    import hashlib
    path = Path(path)
    return hashlib.sha1(path.read_bytes()).hexdigest() if path.is_file() else ""


def frame_time_ns(image_name: str) -> int | None:
    """Image names are '<source_utc_ns>_<index>.jpg'; can_context rows join on the file name."""
    head = Path(image_name).stem.split("_", 1)[0]
    return int(head) if head.isdigit() else None


def output_row(line: str) -> str:
    """Keypoints edited outside the image in the viewer (web_edits may hold x/y in
    [-0.5, 1.5]) leave as valid YOLO-pose: pulled onto the image border, visibility 0.
    An out-of-image point must not contribute pose loss."""
    v = line.split()
    if len(v) != 56:
        return line.strip()
    for i in range(5, 56, 3):
        x, y, vis = float(v[i]), float(v[i + 1]), int(float(v[i + 2]))
        if vis and not (0 <= x <= 1 and 0 <= y <= 1):
            v[i], v[i + 1], v[i + 2] = f"{min(1.0, max(0.0, x)):.7f}", f"{min(1.0, max(0.0, y)):.7f}", "0"
    return " ".join(v)


def export_training_row(line: str, spec: str = "12") -> str | None:
    """Return one training label row, or None when the class is not in *spec*.

    ``12`` is the object-pose training contract. ``17``/``legacy`` preserves the
    old internal-class, 17-slot row for compatibility.  This is shared by the
    viewer and command-line exporter so their labels cannot silently diverge.
    """
    spec = str(spec).lower()
    row = output_row(line)
    if spec in ("17", "legacy"):
        return row
    if spec != "12":
        raise ValueError("spec must be '12', '17', or 'legacy'")
    fields = row.split()
    if len(fields) != 56:
        return None
    try:
        internal_class = int(fields[0])
    except ValueError:
        return None
    exported_class = TRAINING_CLASS_MAP.get(internal_class)
    if exported_class is None:
        return None  # roadlane and traffic_sign are separate/not exported
    points = []
    if internal_class == 5:  # motorcycle is intentionally box-only for now
        points = ["0", "0", "0"] * 12
    else:
        for slot in _POSE12_SLOTS[internal_class]:
            start = 5 + slot * 3
            points.extend(fields[start:start + 3])
    return " ".join([str(exported_class), *fields[1:5], *points])


def training_data_yaml(path: str, spec: str = "12", names=None) -> str:
    """Ultralytics dataset YAML for an export specification."""
    spec = str(spec).lower()
    if spec in ("17", "legacy"):
        names = tuple(names or ("car", "person", "roadlane", "traffic_sign", "truck", "motorcycle"))
        return (f"path: {path}\ntrain: images/train\nval: images/val\n"
                "names: {" + ", ".join(f"{i}: {name}" for i, name in enumerate(names)) + "}\n"
                "kpt_shape: [17, 3]\n")
    if spec != "12":
        raise ValueError("spec must be '12', '17', or 'legacy'")
    return (f"path: {path}\ntrain: images/train\nval: images/val\n"
            "names: {" + ", ".join(f"{i}: {name}" for i, name in enumerate(TRAINING_CLASS_NAMES)) + "}\n"
            "kpt_shape: [12, 3]\n"
            "flip_idx: [" + ", ".join(map(str, POSE12_FLIP_IDX)) + "]\n"
            "kpt_oks_sigmas: [" + ", ".join(map(str, POSE12_OKS_SIGMAS)) + "]\n")


def read_final(pose: Path, split: str, package: str, edits: Path | None = None):
    """{image: (rows, edited)}: teacher rows with the viewer's web_edits overrides applied
    (off-image keypoints converted by output_row). edits defaults to <pose>/../web_edits
    (web_edits/<split>/<package>/<stem>.txt)."""
    edits = Path(edits) if edits else Path(pose).parent / "web_edits"
    out = {}
    for image, rows in read_labels(label_path(pose, split, package)).items():
        override = edits / split / package / f"{Path(image).stem}.txt"
        if override.is_file():
            out[image] = ([output_row(r) for r in override.read_text(encoding="ascii").splitlines() if r.strip()], True)
        else:
            out[image] = (rows, False)
    return out


def export_yolo(pose: Path, out: Path, frames_filter=None, link=False, spec: str = "12"):
    """Expand to the classic Ultralytics layout (images/<split>/..., labels/<split>/...).
    Meant for a training disk; the viewer's export dataset feature adds class filters
    and subsampling on top of the same reader."""
    pose, out = Path(pose), Path(out)
    for name, split, marker in packages(pose):
        frames = read_labels(label_path(pose, split, name))
        src = image_dir(pose, name, marker)
        for image, rows in frames.items():
            if frames_filter and not frames_filter(name, image, rows):
                continue
            img_out = out / "images" / split / name / image
            lab_out = out / "labels" / split / name / (Path(image).stem + ".txt")
            img_out.parent.mkdir(parents=True, exist_ok=True)
            lab_out.parent.mkdir(parents=True, exist_ok=True)
            if not img_out.exists():
                if link:
                    os.link(src / image, img_out)
                else:
                    img_out.write_bytes((src / image).read_bytes())
            exported = (export_training_row(r, spec) for r in rows)
            lab_out.write_text("".join(r + "\n" for r in exported if r is not None), encoding="ascii")
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.yaml").write_text(training_data_yaml(str(out), spec), encoding="utf-8")
