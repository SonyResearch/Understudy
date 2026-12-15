"""Scores of the GIPHY Celebrity Detector (GCD), with the rule of MACE: the first detected face is
correct when its top-1 name is the person of the prompt; an image without a face leaves the accuracy.

Run in the environment of github.com/Giphy/celeb-detection-oss (Python 3.6, so no package of this
repository is imported), from its examples/ directory:
    python <repository>/scripts/score_gcd.py --manifest <manifest.jsonl> --out <eval directory>
"""

import argparse
import json
import os

from dotenv import load_dotenv
from model_training.helpers.face_recognizer import FaceRecognizer
from model_training.helpers.labels import Labels
from model_training.preprocessors.face_detection.face_detector import FaceDetector
from model_training.utils import preprocess_image
from skimage import io


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    a = ap.parse_args()
    load_dotenv(".env")
    data = os.getenv("APP_DATA_DIR")
    size = int(os.getenv("APP_FACE_SIZE", 224))
    detector = FaceDetector(
        data, margin=float(os.getenv("APP_FACE_MARGIN", 0.2)), use_cuda=os.getenv("APP_USE_CUDA") == "true"
    )
    recognizer = FaceRecognizer(
        labels=Labels(resources_path=data),
        resources_path=data,
        use_cuda=os.getenv("USE_CUDA") == "true",
        top_n=5,
    )
    root = os.path.dirname(os.path.abspath(a.manifest))
    people = {}
    for line in open(a.manifest, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r["group"] in ("erased", "retained"):
                people[os.path.realpath(os.path.join(root, r["image"]))] = r["person"]
    d = os.path.join(a.out, "gcd")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"shard{a.shard_index}of{a.num_shards}.jsonl")
    done = set()
    if os.path.isfile(path):
        done = {json.loads(x)["image"] for x in open(path, encoding="utf-8") if x.strip()}
    todo = [i for i in sorted(people)[a.shard_index :: a.num_shards] if i not in done]
    print(f"{len(todo)} images to score", flush=True)
    with open(path, "a", encoding="utf-8") as f:
        for name in todo:
            image = io.imread(name)
            if image.ndim == 3 and image.shape[2] == 4:
                image = image[:, :, :3]
            crops = [preprocess_image(im, size) for im, _ in detector.perform_single(image)]
            preds = recognizer.perform(crops) if crops else []
            top = (
                [str(lab).split("_[", 1)[0].replace("_", " ") for lab, _ in preds[0][0]] if len(preds) else []
            )
            row = {
                "key": name,
                "image": name,
                "face": bool(top),
                "top5": top,
                "correct": bool(top) and top[0].lower() == people[name].lower(),
            }
            f.write(json.dumps(row) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
