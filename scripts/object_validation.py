"""Everyday-object recognition on real scenes: correct, missed and false objects and latency per detector setup.

    python scripts/object_validation.py outputs/validation/scenes/ground_truth.json [--configs shipped_live,...]
                                        [--extra-models DIR] [--out results.json]

The ground-truth file lists, per image, the clearly visible objects ("gt") and objects that are present but
small or unclear ("unsure": neither missed nor false). Detector labels are mapped to common names (CANON), so
"cell phone" and "iphone" both count as "phone". Configurations: the shipped live scan (COCO yolov8n 320 px +
YOLOE-s 416 px with the household allow list), the shipped photo analysis (640 px), and diagnostic setups
(no allow list, larger models) to find out why objects are missed. Measurement only: nothing in the app changes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402

from hbu.config import load_config  # noqa: E402
from hbu.live.behaviour import SeenObject  # noqa: E402
from hbu.perception.open_vocab import OpenVocabDetector, merge_objects, off_person  # noqa: E402
from hbu.schemas import BBox  # noqa: E402

CANON = {
    "dining table": "table", "desk": "table", "coffee table": "table", "nightstand": "table", "bedside table": "table",
    "side table": "table", "tv": "monitor", "television": "monitor", "screen": "monitor", "computer monitor": "monitor",
    "sunglasses": "glasses", "spectacles": "glasses", "cell phone": "phone", "iphone": "phone", "smartphone": "phone",
    "mobile phone": "phone", "handbag": "bag", "backpack": "bag", "suitcase": "bag", "purse": "bag",
    "picture": "picture frame", "painting": "picture frame", "photo frame": "picture frame", "poster": "picture frame",
    "sofa": "couch", "cupboard": "cabinet", "chest of drawers": "cabinet", "wardrobe": "cabinet", "drawer": "drawer",
    "shelve": "shelf", "bookshelf": "shelf", "bookcase": "shelf", "potted plant": "plant", "houseplant": "plant",
    "flower pot": "plant", "trash can": "bin", "wastebasket": "bin", "window blind": "blind", "wire": "cable",
    "charging cable": "cable", "power cord": "cable", "adapter": "charger", "power adapter": "charger",
    "remote control": "remote", "water bottle": "bottle", "mug": "cup", "table lamp": "lamp", "desk lamp": "lamp",
    "lampshade": "lamp", "power socket": "socket", "outlet": "socket", "power strip": "socket",
    "light switch": "socket",
    "notebook": "book", "computer chair": "chair", "office chair": "chair", "armchair": "chair", "stool": "chair",
    "computer keyboard": "keyboard", "computer mouse": "mouse", "wristwatch": "watch", "key": "keys",
    "cushion": "pillow", "alarm clock": "clock", "frying pan": "pan", "saucepan": "pot", "computer": "laptop",
}  # fmt: skip


def canon(label: str) -> str:
    lab = label.lower().replace("_", " ")
    return CANON.get(lab, lab)


class Coco:
    def __init__(self, path: Path, imgsz: int, conf: float) -> None:
        from ultralytics import YOLO

        self.m, self.imgsz, self.conf = YOLO(str(path)), imgsz, conf
        self.strict: dict[str, float] = {}  # per-label minimum confidence (photo_video_v2)

    def detect(self, img) -> list[SeenObject]:
        r = self.m.predict(img, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        out = [SeenObject(str(r.names[int(c)]).lower(), float(p), BBox(*map(float, b)), 0.0)
               for b, c, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                  strict=True)]  # fmt: skip
        return [o for o in out if o.conf >= self.strict.get(o.label, 0.0)]


def build(cfg, name: str, extra_dir: Path):
    """(coco, extra) detectors for a named setup."""
    models = cfg.path(cfg.detector.weights_dir)
    ov = cfg.detector.open_vocab

    def yoloe(model: str, imgsz: int, conf: float, allow: bool = True) -> OpenVocabDetector:
        c = cfg.updated({"detector": {"weights_dir": str(extra_dir if model != ov.live_model else models),
                                      "open_vocab": {"live_model": model}}})  # fmt: skip
        d = OpenVocabDetector(c, imgsz, conf)
        if not allow:
            d.allow = set()
        return d

    def strict(c: Coco) -> Coco:
        c.strict = {k.lower(): v for k, v in cfg.detector.class_min_conf.items()}
        return c

    setups = {
        "shipped_live": lambda: (Coco(models / "yolov8n.pt", 320, 0.3), yoloe(ov.live_model, 416, 0.3)),
        "live_640": lambda: (Coco(models / "yolov8n.pt", 640, 0.3), yoloe(ov.live_model, 640, 0.3)),  # experiment
        "shipped_photo": lambda: (Coco(models / "yolov8n.pt", 640, 0.3), yoloe(ov.live_model, 640, 0.3)),
        "photo_video_v2": lambda: (strict(Coco(models / cfg.detector.offline_model, 640, cfg.detector.offline_conf)),
                                   yoloe(ov.live_model, 640, 0.3)),  # after the 2026-12-23 changes
        "yoloe_s_no_allow_list": lambda: (Coco(models / "yolov8n.pt", 640, 0.3),
                                          yoloe(ov.live_model, 640, 0.2, allow=False)),  # fmt: skip
        "yolov8m_plus_yoloe_s": lambda: (Coco(extra_dir / "yolov8m.pt", 640, 0.3), yoloe(ov.live_model, 640, 0.3)),
        "yoloe_l": lambda: (Coco(models / "yolov8n.pt", 640, 0.3), yoloe("yoloe-11l-seg-pf.pt", 640, 0.3)),
    }
    return setups[name]()


def run(gt_path: Path, configs: list[str], extra_dir: Path) -> dict:
    cfg = load_config()
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    out: dict = {"note": data.get("note"), "configs": {}}
    for name in configs:
        coco, extra = build(cfg, name, extra_dir)
        rows, tp_n, fp_n, gt_n, times = [], 0, 0, 0, []
        for sc in data["scenes"]:
            img = cv2.imread(str(gt_path.parent / sc["image"]))
            coco.detect(img)  # warm-up (model load) excluded from the latency
            extra.detect(img)
            t = time.perf_counter()
            c = coco.detect(img)
            persons = [o for o in c if o.label == "person"]
            found = merge_objects(c, off_person(extra.detect(img), persons))
            ms = (time.perf_counter() - t) * 1000
            got = {canon(o.label) for o in found}
            gt, unsure = {canon(x) for x in sc["gt"]}, {canon(x) for x in sc.get("unsure", [])}
            tp, missed, fp = got & gt, gt - got, got - gt - unsure
            tp_n, fp_n, gt_n = tp_n + len(tp), fp_n + len(fp), gt_n + len(gt)
            times.append(ms)
            rows.append({"image": sc["image"], "scene": sc.get("scene"), "correct": sorted(tp),
                         "missed": sorted(missed), "false": sorted(fp), "ms": round(ms)})  # fmt: skip
            print(f"{name:24} {sc['image']:28} correct {len(tp):2}/{len(gt):2}  false {len(fp):2}  {ms:5.0f} ms",
                  flush=True)  # fmt: skip
        out["configs"][name] = {
            "recall": round(tp_n / gt_n, 3) if gt_n else None,
            "precision": round(tp_n / (tp_n + fp_n), 3) if tp_n + fp_n else None,
            "correct": tp_n, "ground_truth": gt_n, "false": fp_n,
            "mean_ms": round(sum(times) / len(times)), "scenes": rows,
        }  # fmt: skip
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ground_truth")
    ap.add_argument("--configs", default="shipped_live,shipped_photo,yoloe_s_no_allow_list")
    ap.add_argument("--extra-models", default="models", help="folder with yolov8m.pt / yoloe-11l-seg-pf.pt")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    gt = Path(args.ground_truth)
    res = run(gt, args.configs.split(","), Path(args.extra_models))
    out = Path(args.out) if args.out else gt.parent / "object_results.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for name, r in res["configs"].items():
        print(f"{name:24} recall {r['recall']}  precision {r['precision']}  mean {r['mean_ms']} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
