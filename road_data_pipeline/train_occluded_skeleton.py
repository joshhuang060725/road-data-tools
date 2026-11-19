"""Train a COCO-17 joint completion model using official occlusion labels.

Inputs are only visible joint coordinates and masks. Targets include annotated but
occluded joints. This is a pose-completion experiment, not a person detector.
"""
import argparse
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn


def load_people(archive, split):
    member = f"annotations/person_keypoints_{split}2017.json"
    with zipfile.ZipFile(archive) as source:
        data = json.loads(source.read(member))
    coords, visibility, sizes = [], [], []
    for ann in data["annotations"]:
        if ann.get("iscrowd") or ann.get("num_keypoints", 0) < 5:
            continue
        x, y, w, h = ann["bbox"]
        if w < 15 or h < 25:
            continue
        joints = np.asarray(ann["keypoints"], dtype=np.float32).reshape(17, 3)
        vis = joints[:, 2].astype(np.int8)
        xy = np.stack([(joints[:, 0]-x)/w, (joints[:, 1]-y)/h], axis=-1)
        xy[vis == 0] = 0
        xy = np.clip(xy, -0.5, 1.5)
        coords.append(xy)
        visibility.append(vis)
        sizes.append((w, h))
    return np.asarray(coords, np.float32), np.asarray(visibility, np.int8), np.asarray(sizes, np.float32)


class Completer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(51, 256), nn.ReLU(),
                                 nn.Linear(256, 256), nn.ReLU(),
                                 nn.Linear(256, 256), nn.ReLU(),
                                 nn.Linear(256, 34))

    def forward(self, xy, visible):
        values = (xy-0.5) * visible[..., None]
        x = torch.cat([values, visible[..., None]], -1).flatten(1)
        return self.net(x).view(-1, 17, 2) + 0.5


def batch_inputs(xy, vis, train=False):
    observed = vis == 2
    if train:
        # Simulate both short local limb occlusions and random missing joints.
        cut = torch.rand_like(observed.float()) < torch.empty((len(vis), 1), device=vis.device).uniform_(.1, .45)
        observed = observed & ~cut
        for group in ([5, 7, 9], [6, 8, 10], [11, 13, 15], [12, 14, 16]):
            chosen = torch.rand(len(vis), device=vis.device) < .12
            observed[chosen.nonzero().flatten()[:, None],
                     torch.tensor(group, device=vis.device)[None, :]] = False
    return observed.float(), (vis > 0) & ~observed


def score(model, xy, vis, sizes, device, batch_size=4096):
    model.eval()
    categories = {"occluded": [], "visible_masked": []}
    with torch.no_grad():
        for start in range(0, len(xy), batch_size):
            actual = torch.from_numpy(xy[start:start+batch_size]).to(device)
            labels = torch.from_numpy(vis[start:start+batch_size]).to(device)
            # Natural occlusion: only flag=2 joints are supplied as input.
            observed = (labels == 2).float()
            pred = model(actual, observed)
            box_size = torch.from_numpy(sizes[start:start+batch_size]).to(device)
            scale = box_size.max(dim=-1).values[:, None]
            distance = (torch.linalg.vector_norm((pred-actual)*box_size[:, None], dim=-1) /
                        scale).cpu().numpy()
            natural = (labels == 1).cpu().numpy()
            categories["occluded"].extend(distance[natural].tolist())
            # Artificially hide a fixed set of visible joints for a less sparse control.
            masked = labels == 2
            joint_ids = torch.arange(17, device=device)
            chosen = masked & ((joint_ids[None, :] % 4) == 0)
            observed = (masked & ~chosen).float()
            pred = model(actual, observed)
            distance = (torch.linalg.vector_norm((pred-actual)*box_size[:, None], dim=-1) /
                        scale).cpu().numpy()
            categories["visible_masked"].extend(distance[chosen.cpu().numpy()].tolist())
    return {name: {"joints": len(values), "mean_normalized_error": float(np.mean(values)),
                   "pck_0_2": float(np.mean(np.asarray(values) <= .2)),
                   "pck_0_1": float(np.mean(np.asarray(values) <= .1))}
            for name, values in categories.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, default=Path("data/coco/annotations_trainval2017.zip"))
    p.add_argument("--output", type=Path, default=Path("runs/occluded_skeleton_v1"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--limit", type=int, default=100000)
    args = p.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    train_xy, train_vis, _ = load_people(args.archive, "train")
    val_xy, val_vis, val_sizes = load_people(args.archive, "val")
    rng = np.random.default_rng(42)
    if len(train_xy) > args.limit:
        chosen = rng.choice(len(train_xy), args.limit, replace=False)
        train_xy, train_vis = train_xy[chosen], train_vis[chosen]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Completer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    args.output.mkdir(parents=True, exist_ok=True)
    history, best = [], float("inf")
    for epoch in range(1, args.epochs+1):
        model.train()
        order = rng.permutation(len(train_xy))
        losses = []
        for indices in np.array_split(order, max(1, int(np.ceil(len(order)/1024)))):
            xy = torch.from_numpy(train_xy[indices]).to(device)
            vis = torch.from_numpy(train_vis[indices]).to(device)
            observed, target = batch_inputs(xy, vis, train=True)
            pred = model(xy, observed)
            error = torch.nn.functional.smooth_l1_loss(pred, xy, reduction="none").mean(-1)
            # Natural occluded joints receive extra emphasis.
            weight = target.float() * torch.where(vis == 1, 2.0, 1.0)
            loss = (error * weight).sum() / weight.sum().clamp_min(1)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        val = score(model, val_xy, val_vis, val_sizes, device)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val": val}
        history.append(row)
        print(json.dumps(row), flush=True)
        if val["occluded"]["mean_normalized_error"] < best:
            best = val["occluded"]["mean_normalized_error"]
            torch.save(model.state_dict(), args.output / "checkpoint.pt")
    report = {"data_source": "official COCO 2017 person keypoints",
              "train_people": len(train_xy), "val_people": len(val_xy),
              "input": "visible joints only (v=2), bbox-normalized coordinates",
              "target": "annotated occluded joints (v=1) and synthetic masked joints",
              "history": history, "best_val_occluded_error": best,
              "device": device, "seed": 42}
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"best_val_occluded_error": best, "checkpoint": str(args.output / "checkpoint.pt")}), flush=True)


if __name__ == "__main__":
    main()
