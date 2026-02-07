import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from torchvision import transforms
from tqdm import tqdm

import timm
import clip

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class TrainConfig:
    dino_model: str
    clip_model: str
    batch_size: int
    max_iter: int
    seed: int
    device: str


def _load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8") or "{}")


def _parse_config(cfg: dict[str, Any]) -> TrainConfig:
    device = str(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    return TrainConfig(
        dino_model=str(cfg.get("dino_model") or "vit_small_patch14_dinov2"),
        clip_model=str(cfg.get("clip_model") or "ViT-L/14"),
        batch_size=int(cfg.get("batch_size") or 16),
        max_iter=int(cfg.get("max_iter") or 1000),
        seed=int(cfg.get("seed") or 42),
        device=device,
    )


def _find_dataset_dir(root: Path) -> Path:
    # Accept direct dataset folder or any nested folder with crop_labels.csv and crops/
    if (root / "crop_labels.csv").exists() and (root / "crops").is_dir():
        return root

    for path in root.rglob("crop_labels.csv"):
        crops_dir = path.parent / "crops"
        if crops_dir.is_dir():
            return path.parent

    raise RuntimeError("No dataset found (missing crop_labels.csv and crops/ directory)")


def _load_labels(csv_path: Path) -> list[dict[str, str]]:
    labels = []
    with csv_path.open("r", newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            labels.append({
                "filename": row.get("filename", ""),
                "sku_id": row.get("sku_id", ""),
                "split": row.get("split", "train"),
            })
    return labels


class SKUClassifierTrainer:
    def __init__(self, dataset_dir: Path, cfg: TrainConfig):
        self.dataset_dir = dataset_dir
        self.cfg = cfg
        self.device = cfg.device

        print("Loading DINO model...")
        self.dino_model = timm.create_model(cfg.dino_model, pretrained=True)
        self.dino_model.eval().to(self.device)

        print("Loading CLIP model...")
        self.clip_model, self.clip_preprocess = clip.load(cfg.clip_model, device=self.device)
        self.clip_model.eval()

        dino_cfg = self.dino_model.default_cfg
        input_size = dino_cfg.get("input_size", (3, 224, 224))
        if isinstance(input_size, tuple) and len(input_size) == 3:
            _, height, width = input_size
        else:
            height, width = 224, 224

        self.dino_transform = transforms.Compose([
            transforms.Resize((height, width)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _extract_dino(self, image: Image.Image) -> np.ndarray | None:
        try:
            image_tensor = self.dino_transform(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                feats = self.dino_model.forward_features(image_tensor)
                cls_token = feats[:, 0, :]
            return cls_token.cpu().numpy().flatten()
        except Exception as exc:
            print(f"DINO extraction failed: {exc}")
            return None

    def _extract_clip(self, image: Image.Image) -> np.ndarray | None:
        try:
            image_tensor = self.clip_preprocess(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                feats = self.clip_model.encode_image(image_tensor)
            return feats.cpu().numpy().flatten()
        except Exception as exc:
            print(f"CLIP extraction failed: {exc}")
            return None

    def _extract_features(self, image_path: Path) -> np.ndarray | None:
        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                dino_feat = self._extract_dino(img)
                clip_feat = self._extract_clip(img)
        except Exception as exc:
            print(f"Image load failed {image_path}: {exc}")
            return None

        if dino_feat is None or clip_feat is None:
            return None

        combined = np.concatenate([dino_feat, clip_feat])
        norm = np.linalg.norm(combined)
        if norm > 0:
            combined = combined / norm
        return combined

    def process(self) -> tuple[np.ndarray, list[str], dict[str, Any]]:
        csv_path = self.dataset_dir / "crop_labels.csv"
        crops_dir = self.dataset_dir / "crops"
        labels = _load_labels(csv_path)
        if not labels:
            raise RuntimeError("No labeled data found in crop_labels.csv")

        data_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        for row in tqdm(labels, desc="Extracting features"):
            filename = row.get("filename", "")
            sku_id = row.get("sku_id", "")
            split = row.get("split", "train") or "train"

            image_path = crops_dir / filename
            if not image_path.exists() or image_path.suffix.lower() not in IMAGE_EXTS:
                continue

            features = self._extract_features(image_path)
            if features is None:
                continue

            if split not in data_by_split:
                data_by_split[split] = []

            data_by_split[split].append({
                "features": features,
                "sku_id": sku_id,
                "filename": filename,
            })

        def _stack(split: str):
            items = data_by_split.get(split, [])
            if not items:
                return None, []
            feats = np.array([i["features"] for i in items])
            labels = [i["sku_id"] for i in items]
            return feats, labels

        X_train, y_train = _stack("train")
        X_val, y_val = _stack("val")
        X_test, y_test = _stack("test")

        if X_train is None:
            raise RuntimeError("No training data found in split=train")

        report = {
            "train_samples": int(len(X_train)),
            "val_samples": int(len(X_val) if X_val is not None else 0),
            "test_samples": int(len(X_test) if X_test is not None else 0),
            "feature_dim": int(X_train.shape[1]),
        }

        label_encoder = LabelEncoder()
        y_train_enc = label_encoder.fit_transform(y_train)

        clf = LogisticRegression(max_iter=self.cfg.max_iter, random_state=self.cfg.seed)
        clf.fit(X_train, y_train_enc)

        report["classes"] = label_encoder.classes_.tolist()

        if X_val is not None and len(X_val) > 0:
            y_val_enc = label_encoder.transform(y_val)
            val_pred = clf.predict(X_val)
            report["val_accuracy"] = float(accuracy_score(y_val_enc, val_pred))

        if X_test is not None and len(X_test) > 0:
            y_test_enc = label_encoder.transform(y_test)
            test_pred = clf.predict(X_test)
            report["test_accuracy"] = float(accuracy_score(y_test_enc, test_pred))
            report["classification_report"] = classification_report(
                y_test_enc,
                test_pred,
                target_names=label_encoder.classes_,
                zero_division=0,
                output_dict=True,
            )

        return clf, label_encoder, report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = _parse_config(_load_config(Path(args.config)))
    dataset_dir = _find_dataset_dir(Path(args.dataset_dir))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trainer = SKUClassifierTrainer(dataset_dir, cfg)
    clf, label_encoder, report = trainer.process()

    clf_path = out_dir / "sku_classifier_logreg.pkl"
    encoder_path = out_dir / "label_encoder.pkl"
    report_path = out_dir / "training_report.json"

    joblib.dump(clf, clf_path)
    joblib.dump(label_encoder, encoder_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved classifier: {clf_path}")
    print(f"Saved label encoder: {encoder_path}")
    print(f"Saved report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
