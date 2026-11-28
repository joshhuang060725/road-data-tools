#!/usr/bin/env python3
"""Cross-platform auto-label pipeline runner (macOS MPS / Windows CUDA / CPU).

    python run_pipeline.py --source SRC --output OUT [--stages audit,links,build,heading,check,tracks,keyframes,world]
                           [--packages P ...] [--device auto|mps|cuda|cpu] [--workers 3]
                           [--threads 2] [--cpu-workers 4] [--force-unlock]

SRC holds compress/ and can_staging/; OUT is the *_finish root (pose dataset in OUT/pose_dataset).

Stages (default: all, always run in this order):
  audit    mac_dataset_audit.py: join camera/CAN -> OUT/recording_audit.json, OUT/can_context/
  links    find complete camera packages (manifest status "complete", frames.jsonl, not
           *.inprogress). No symlinks are made: the build reads SRC/compress/<pkg> directly.
  build    teachers -> labels/<split>/<pkg>.txt + packages/<pkg>.json   (build_vehicle_person_pose)
  heading  rear/front midpoints for car/truck rows -> heading_reports/   (add_vehicle_heading)
  check    validate every built package -> validation.json, preview.jpg (check_vehicle_person_pose)
  tracks   cross-frame track ids -> tracks/<split>/<pkg>.json            (add_track_ids)
  keyframes  frames to label by hand (CAN distance/turn) -> keyframes/<split>/<pkg>.json (select_keyframes)
  world    road-plane 3D positions -> world/<split>/<pkg>.jsonl, world_reports/ (add_world_positions)
--packages limits links/build and every later stage to those packages (check still
validates all built packages, it is cheap). Every stage skips packages whose outputs are
already up to date, so re-running is cheap and resumes after a cancel.

Progress protocol (stdout): lines "@@progress {json}"; every other line is plain log.
  {"stage": s, "state": "start" | "done" | "error" | "skip", "message"?: str}
  {"stage": s, "package": name, "done": k, "total": n}           (build/heading/check/tracks/world)
Lock: OUT/pose_dataset/.pipeline_lock.json {pid, host, started, stages, packages} while
running; a lock held by a live process -> exit code 3. SIGTERM/SIGINT cancel: worker
processes are terminated; all label/marker writes are atomic (temp file + rename) and a
package's marker is written after its outputs, so a cancelled package is simply redone.
Exit codes: 0 ok, 1 stage error, 2 bad arguments, 3 locked, 143 cancelled.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("ROAD_MODEL_DIR", str(HERE / "models"))
os.environ.setdefault("ROAD_POSE_PROJECT", str(HERE / "pose_project"))
os.environ["ROAD_FRAME_PROGRESS"] = "1"  # build workers report frames inside a package (@@progress)

STAGES = ("audit", "links", "build", "heading", "check", "tracks", "keyframes", "world")
LOCK_NAME = ".pipeline_lock.json"


class Cancelled(Exception):
    pass


def progress(**event):
    print("@@progress " + json.dumps(event, ensure_ascii=False), flush=True)


def log(*args):
    print(*args, flush=True)


# ---------------------------------------------------------------- lock

def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class _Guard:
    """Exclusive OS lock on pose/.pipeline_lock.guard while the JSON lock is checked and taken.
    Without it two runners that both find a stale lock could each delete the other's fresh
    lock and run the same packages twice. The OS drops the lock if the process dies."""

    def __init__(self, path: Path):
        self.stream = open(path, "a+")

    def __enter__(self):
        if os.name == "nt":
            import msvcrt
            self.stream.seek(0)
            while True:
                try:
                    msvcrt.locking(self.stream.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:  # LK_LOCK gives up after ~10 s; keep waiting
                    continue
        else:
            import fcntl
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        try:
            if os.name == "nt":
                import msvcrt
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        finally:
            self.stream.close()


def acquire_lock(pose: Path, stages, packages, force=False) -> Path:
    pose.mkdir(parents=True, exist_ok=True)
    with _Guard(pose / (LOCK_NAME[:-len(".json")] + ".guard")):
        return _acquire_lock(pose, stages, packages, force)


def _acquire_lock(pose: Path, stages, packages, force=False) -> Path:
    lock = pose / LOCK_NAME
    if lock.exists():
        try:
            held = json.loads(lock.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            held = {}
        same_host = held.get("host") == socket.gethostname()
        live = (pid_alive(int(held.get("pid", 0))) if same_host else bool(held))
        if live and not force:
            where = "" if same_host else f" on host {held.get('host')} (use --force-unlock if it is gone)"
            log(f"Pipeline already running: pid {held.get('pid')}{where}, started {held.get('started')}, "
                f"stages {held.get('stages')}")
            sys.exit(3)
        lock.unlink(missing_ok=True)
    info = {"pid": os.getpid(), "host": socket.gethostname(),
            "started": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "stages": list(stages), "packages": list(packages) if packages else None}
    try:
        with open(lock, "x", encoding="utf-8") as stream:
            json.dump(info, stream)
    except FileExistsError:
        log("Another pipeline took the lock at the same moment")
        sys.exit(3)
    return lock


def release_lock(lock: Path):
    try:
        held = json.loads(lock.read_text(encoding="utf-8"))
        if held.get("pid") == os.getpid():
            lock.unlink()
    except (OSError, ValueError):
        pass


# ---------------------------------------------------------------- helpers

def pick_device(device: str) -> str:
    if device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_pool(stage, fn, jobs, workers, initializer=None, initargs=()):
    """jobs: list of (package, arg). Yields (package, result) as packages finish; emits progress.
    On error/cancel the worker processes are terminated (no half-written outputs survive:
    every writer replaces files atomically and writes its marker last)."""
    total = len(jobs)
    if not total:
        return
    pool = ProcessPoolExecutor(max(1, min(workers, total)), initializer=initializer, initargs=initargs)
    clean = False
    try:
        futures = {pool.submit(fn, arg): name for name, arg in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            name = futures[future]
            result = future.result()
            progress(stage=stage, package=name, done=done, total=total)
            yield name, result
        clean = True
    finally:
        if not clean:
            for proc in list((getattr(pool, "_processes", None) or {}).values()):
                try:
                    proc.terminate()
                except Exception:
                    pass
        pool.shutdown(wait=True, cancel_futures=True)


def run_command(cmd):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
        code = proc.wait()
    except BaseException:
        proc.terminate()
        proc.wait()
        raise
    if code:
        raise RuntimeError(f"{Path(cmd[1]).name} exited with {code}")


def complete_packages(source: Path):
    """Same rule as the old adapter links: manifest status complete, frames.jsonl, not .inprogress."""
    found = []
    for manifest in sorted((source / "compress").glob("*/manifest.json")):
        package = manifest.parent
        if package.name.startswith("._") or package.name.endswith(".inprogress"):
            continue
        try:
            status = json.loads(manifest.read_text(encoding="utf-8")).get("status", "")
        except (OSError, ValueError):
            continue
        if status == "complete" and (package / "frames.jsonl").is_file():
            found.append(package)
    return found


# ---------------------------------------------------------------- stages

class Run:
    def __init__(self, args):
        self.args = args
        self.source = args.source.expanduser().resolve()
        self.out = args.output.expanduser().resolve()
        self.pose = self.out / "pose_dataset"
        self.wanted = set(args.packages) if args.packages else None
        self._parts = None

    def parts(self):
        if self._parts is None:
            if not (self.source / "compress").is_dir():
                raise RuntimeError(f"No compress/ folder under {self.source}")
            self._parts = complete_packages(self.source)
        return self._parts

    def built(self):
        """(name, split, marker) of built packages, limited to --packages."""
        import label_store
        return [(n, s, m) for n, s, m in label_store.packages(self.pose)
                if m.get("annotation_version") and (not self.wanted or n in self.wanted)]

    def audit(self):
        if not (self.source / "compress").is_dir() or not (self.source / "can_staging").is_dir():
            raise RuntimeError(f"Expected compress/ and can_staging/ under {self.source}")
        run_command([sys.executable, str(HERE / "mac_dataset_audit.py"), "--source", str(self.source),
                     "--output", str(self.out)])

    def links(self):
        parts = self.parts()
        selected = [p for p in parts if not self.wanted or p.name in self.wanted]
        missing = sorted(self.wanted - {p.name for p in parts}) if self.wanted else []
        if missing:
            log(f"not complete / not found in {self.source / 'compress'}: {missing}")
        log(f"{len(parts)} complete camera packages, {len(selected)} selected")
        return f"{len(selected)} of {len(parts)} complete packages"

    def build(self):
        import build_vehicle_person_pose as bvpp
        parts = self.parts()
        plan_file = self.pose / "split_plan.json"
        existing = json.loads(plan_file.read_text()) if plan_file.exists() else None
        (self.pose / "packages").mkdir(parents=True, exist_ok=True)
        val, plan = bvpp.plan_splits(parts, existing)  # split over ALL complete packages (stable)
        bvpp.write_plan(self.pose, plan)
        selected = [p for p in parts if not self.wanted or p.name in self.wanted]
        if not selected:
            return "skip", "no complete packages selected"
        import label_store

        def current(p):  # same test as bvpp.package()'s cache, without loading models
            m = label_store.read_marker(self.pose, p.name)
            return (m.get("annotation_version") == bvpp.ANNOTATION_VERSION and m.get("split") == plan[p.name]
                    and label_store.label_path(self.pose, plan[p.name], p.name).is_file())

        todo = [p for p in selected if not current(p)]
        device = pick_device(self.args.device) if todo else "-"
        log(f"build: {len(todo)} of {len(selected)} packages to annotate on {device}, {self.args.workers} workers")
        jobs = [(p.name, (p, plan[p.name], self.pose)) for p in todo]
        for name, report in run_pool("build", bvpp.package, jobs, self.args.workers,
                                     bvpp.init_teachers, (self.args.threads, device)):
            log(f"build {name}: {report['counts'].get('images', 0)} images, skipped {len(report['skipped'])}")
        totals = bvpp.write_summary(self.pose, val)
        return f"{len(selected)} packages; train images {totals['train'].get('images', 0)}, " \
               f"val images {totals['val'].get('images', 0)}"

    def heading(self):
        import add_vehicle_heading as heading
        from collections import Counter
        jobs = [(n, (self.pose, m)) for n, _, m in self.built()]
        if not jobs:
            return "skip", "no built packages"
        for name, counts in run_pool("heading", heading.finish_job, jobs, self.args.cpu_workers):
            pass
        totals = Counter()
        for marker in (self.pose / "heading_reports").glob("*.json"):
            if not marker.name.startswith("._"):
                report = json.loads(marker.read_text())
                totals.update(report.get("counts", report))
        (self.pose / "heading_summary.json").write_text(json.dumps(dict(totals), indent=2), encoding="utf8")
        return f"{len(jobs)} packages; {dict(totals)}"

    def check(self):
        import check_vehicle_person_pose as checker
        state = {"done": 0}

        def on_package(name, total):
            state["done"] += 1
            progress(stage="check", package=name, done=state["done"], total=total)

        counts = checker.check(self.pose, False, only_built=True, on_package=on_package)
        return f"{counts.get('packages', 0)} packages valid"

    def tracks(self):
        import add_track_ids
        pattern = re.compile(r"^\[(\d+)/(\d+)\] (\S+):")

        def relay(line):
            log(line)
            m = pattern.match(line)
            if m:
                progress(stage="tracks", package=m.group(3), done=int(m.group(1)), total=int(m.group(2)))

        add_track_ids.run(self.pose, self.wanted, log=relay)

    def keyframes(self):
        import select_keyframes
        pattern = re.compile(r"^\[(\d+)/(\d+)\] (\S+):")

        def relay(line):
            log(line)
            m = pattern.match(line)
            if m:
                progress(stage="keyframes", package=m.group(3), done=int(m.group(1)), total=int(m.group(2)))

        s = select_keyframes.run(self.pose, self.wanted, log=relay)
        return f"{s['keyframes']} / {s['frames']} frames are keyframes"

    def world(self):
        import add_world_positions as world
        import camera_model
        jobs = [(n, (self.pose, n, s, world.DEFAULT_CALIBRATION.resolve())) for n, s, _ in self.built()]
        if not jobs:
            return "skip", "no built packages"
        for _ in run_pool("world", world.process, jobs, self.args.cpu_workers):
            pass
        reports = [json.loads(p.read_text()) for p in sorted((self.pose / "world_reports").glob("*.json"))
                   if not p.name.startswith("._")]
        summary = world.summarize(reports, camera_model.load(world.DEFAULT_CALIBRATION))
        (self.pose / "world_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return json.dumps(summary["calibration_health"].get("car_width_m_p25_50_75_at_6_25m"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stages", default=",".join(STAGES))
    parser.add_argument("--packages", nargs="*")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--workers", type=int, default=3, help="build (GPU) worker processes")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads per build worker")
    parser.add_argument("--cpu-workers", type=int, default=4, help="heading/world worker processes")
    parser.add_argument("--force-unlock", action="store_true", help="ignore an existing lock")
    args = parser.parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in STAGES]
    if unknown or not stages:
        parser.error(f"unknown stages {unknown}; choose from {','.join(STAGES)}")
    if args.workers < 1 or args.cpu_workers < 1:
        parser.error("worker counts must be >= 1")
    run = Run(args)
    lock = acquire_lock(run.pose, stages, args.packages, args.force_unlock)

    def cancel(signum, _frame):
        raise Cancelled(f"cancelled by signal {signum}")

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    current, code = None, 0
    try:
        for stage in STAGES:
            if stage not in stages:
                progress(stage=stage, state="skip", message="not selected")
                continue
            current = stage
            progress(stage=stage, state="start")
            started = time.time()
            result = getattr(run, stage)()
            if isinstance(result, tuple) and result[0] == "skip":
                progress(stage=stage, state="skip", message=result[1])
            else:
                message = f"{time.time() - started:.0f}s" + (f"; {result}" if result else "")
                progress(stage=stage, state="done", message=message)
            current = None
    except Cancelled as exc:
        if current:
            progress(stage=current, state="error", message=str(exc))
        log(str(exc))
        code = 143
    except Exception as exc:  # report and stop; later stages depend on this one
        import traceback
        traceback.print_exc()
        progress(stage=current or "setup", state="error", message=f"{type(exc).__name__}: {exc}")
        code = 1
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        release_lock(lock)
    sys.exit(code)


if __name__ == "__main__":
    main()
