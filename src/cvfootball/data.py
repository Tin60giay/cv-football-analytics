from __future__ import annotations

import configparser
import hashlib
import io
import json
import os
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = ["player", "goalkeeper", "referee", "ball"]


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 9:raise
            time.sleep(.05)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class SoccerData:
    def __init__(self, root):
        self.root = Path(root)
        self.archives = {}
        self.clips = {}
        self._gt = {}
        for split in ("train", "test"):
            path = self.root / "data/SoccerNet/tracking" / f"{split}.zip"
            if not path.exists():
                raise FileNotFoundError(path)
            z = zipfile.ZipFile(path)
            self.archives[split] = z
            for name in z.namelist():
                if not name.endswith("seqinfo.ini"):
                    continue
                pre = name[:-len("seqinfo.ini")]
                seq = pre.rstrip("/").split("/")[-1]
                si, gi = self._ini(z.read(name)), self._ini(z.read(pre + "gameinfo.ini"))
                self.clips[seq] = dict(split=split, prefix=pre, info=si, game=gi["gameid"], gameinfo=gi)

    @staticmethod
    def _ini(data):
        c = configparser.ConfigParser()
        c.read_string(data.decode("utf-8-sig"))
        return dict(c["Sequence"])

    def gt(self, seq):
        if seq not in self._gt:
            meta = self.clips[seq]
            g = pd.read_csv(io.BytesIO(self.archives[meta["split"]].read(meta["prefix"] + "gt/gt.txt")), header=None).iloc[:, :6]
            g.columns = ["frame", "gt_id", "x", "y", "w", "h"]
            labels = {int(k.split("_")[1]): v.lower().partition(";")[0]
                      for k, v in meta["gameinfo"].items() if k.startswith("trackletid_")}
            g["cls"] = g.gt_id.map(lambda t: next((r for r in ["ball", "referee", "goalkeeper", "player"]
                                                   if r in labels.get(t, "")), "other"))
            g["team"] = g.gt_id.map(lambda t: "left" if "left" in labels.get(t, "")
                                   else "right" if "right" in labels.get(t, "") else "unknown")
            g["frame"] = g.frame.astype(int) - 1
            g["x1"], g["y1"] = g.x, g.y
            g["x2"], g["y2"] = g.x + g.w, g.y + g.h
            self._gt[seq] = g
        return self._gt[seq]

    def image_bytes(self, seq, frame):
        meta = self.clips[seq]
        si = meta["info"]
        name = meta["prefix"] + si.get("imdir", "img1") + f"/{frame + 1:06d}" + si.get("imext", ".jpg")
        return self.archives[meta["split"]].read(name)

    def image(self, seq, frame):
        import cv2
        img = cv2.imdecode(np.frombuffer(self.image_bytes(seq, frame), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Cannot decode {seq}/{frame}")
        return img

    def close(self):
        for z in self.archives.values():
            z.close()


def prepare_dataset(config, smoke=False):
    root = Path(config["workspace"])
    data = SoccerData(root)
    sampling = dict(train=config["train_step"], val=config["val_step"], test=config["regression_step"])
    spec = dict(version=1, names=NAMES, train_games=config["train_games"], val_games=config["val_games"],
                regression_games=config["regression_games"], sampling=sampling, smoke=smoke,
                archives={s: dict(path=str(Path(z.filename).resolve()), size=Path(z.filename).stat().st_size,
                                  mtime_ns=Path(z.filename).stat().st_mtime_ns) for s, z in data.archives.items()})
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
    dst = root / "project_GPT/datasets" / ("smoke_" if smoke else "soccernet_") / key
    manifest = dst / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text(encoding="utf-8"))
        for sub, count in old["counts"].items():
            if len(list((dst / "labels" / sub).glob("*.txt"))) != count:
                raise RuntimeError(f"Dataset cache incomplete: {dst}/{sub}; use a new cache key")
            if len(list((dst / "images" / sub).glob("*.jpg"))) != count:
                raise RuntimeError(f"Dataset images incomplete: {dst}/{sub}")
        data.close()
        return dst / "data.yaml", old
    train = set(config["train_games"])
    val = set(config["val_games"])
    test = set(config["regression_games"])
    assert not train & val and not train & test and not val & test
    present = {x["game"] for x in data.clips.values()}
    assert train | val | test <= present
    groups = {sub: sorted(q for q, m in data.clips.items() if m["game"] in games)
              for sub, games in [("train", train), ("val", val), ("test", test)]}
    if smoke:
        # Keep several games and object types; this is a technical probe, not an accuracy estimate.
        groups["train"] = [next(q for q in groups["train"] if data.clips[q]["game"] == game) for game in sorted(train)]
        groups["val"] = groups["val"][:2]
        groups["test"] = groups["test"][:1]
        sampling = dict(train=50, val=75, test=75)
    jobs, counts, classes, dropped = [], {}, {}, Counter()
    for sub, seqs in groups.items():
        idir, ldir = dst / "images" / sub, dst / "labels" / sub
        idir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)
        counts[sub], classes[sub] = 0, Counter()
        for seq in seqs:
            meta = data.clips[seq]
            w, h, n = [int(meta["info"][k]) for k in ("imwidth", "imheight", "seqlength")]
            g = data.gt(seq)
            assert g.frame.min() >= 0 and g.frame.max() < n
            by_frame = {f: d for f, d in g.groupby("frame")}
            for frame in range(0, n, sampling[sub]):
                rows = by_frame.get(frame, g.iloc[:0])
                lines = []
                for r in rows.itertuples():
                    if r.cls not in NAMES:
                        continue
                    x1, y1, x2, y2 = np.clip([r.x1, r.y1, r.x2, r.y2], [0, 0, 0, 0], [w, h, w, h])
                    if x2 - x1 <= 1 or y2 - y1 <= 1:
                        dropped[r.cls] += 1
                        continue
                    vals = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
                    assert all(0 <= v <= 1 for v in vals)
                    lines.append(str(NAMES.index(r.cls)) + " " + " ".join(f"{v:.7f}" for v in vals))
                    classes[sub][r.cls] += 1
                name = f"{seq}_{frame + 1:06d}"
                jobs.append((seq, frame, idir / (name + ".jpg"), ldir / (name + ".txt"), "\n".join(lines)))
                counts[sub] += 1
    def put(job):
        seq, frame, ip, lp, text = job
        # Prefer a hard link to already extracted source data, otherwise read only the selected zip member.
        m = data.clips[seq]
        source = root / "data/SoccerNet/tracking" / m["split"] / m["prefix"] / "img1" / f"{frame+1:06d}.jpg"
        if not ip.exists():
            if source.exists():
                try:
                    os.link(source, ip)
                except OSError:
                    ip.write_bytes(source.read_bytes())
            else:
                ip.write_bytes(data.image_bytes(seq, frame))
        lp.write_text(text, encoding="utf-8")
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(put, jobs), 1):
            if i % 1000 == 0:
                print(f"Dataset: {i}/{len(jobs)} images", flush=True)
    yaml = f"path: {dst.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
    yaml += "".join(f"  {i}: {name}\n" for i, name in enumerate(NAMES))
    (dst / "data.yaml").write_text(yaml, encoding="utf-8")
    result = dict(spec=spec, counts=counts, class_boxes={s: dict(v) for s, v in classes.items()},
                  dropped_degenerate=dict(dropped), sequences=groups, sampling_used=sampling,
                  test_interpretation="Game 8 is a previously used regression set, not an untouched final test")
    atomic_json(manifest, result)
    data.close()
    return dst / "data.yaml", result
