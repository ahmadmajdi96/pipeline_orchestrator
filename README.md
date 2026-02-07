# Pipeline Orchestrator (Dockerized: API + Worker + Redis)

This repo is a production-style **orchestrator skeleton**:
- **API service** submits jobs and tracks status
- **Worker service** pulls jobs from **Redis** and executes pipeline stages
- Stages trigger your AI phases via **subprocess** (no AI code included)

## Pipelines
- **Inference**: `segment -> augment -> classify_fanout`
- **Training**: `prepare -> train -> evaluate -> export` (skeleton stages, invoke your modules)
- **Augmentation**: `extract_zip -> list_images -> augment` (zip of images)
- **Segmentation**: `extract_zip -> segment_zip` (zip of images)

## Run (Docker)
```bash
docker compose up --build
```

API: http://localhost:8000/docs

## Submit an inference job
```bash
curl -X POST http://localhost:8000/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "pipeline_type": "INFERENCE",
    "input_path": "/data/sample.jpg",
    "config": {
      "redis": {},
      "modules": {
        "segment": "my_segmentation_module",
        "augment": "my_augmentation_module",
        "classify": "my_classification_module"
      },
      "classification": {
        "max_concurrency": 6
      },
      "augmentation": {
        "flip": true,
        "rotate_deg": 5
      }
    }
  }'
```

## Submit an augmentation job (zip of images)
```bash
curl -X POST http://localhost:8000/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "pipeline_type": "AUGMENTATION",
    "input_path": "/data/images.zip",
    "config": {
      "modules": {
        "augment": "app.modules.augment_zip"
      },
      "augmentation": {
        "per_image": 5,
        "brightness": [0.7, 1.3],
        "contrast": [0.7, 1.3],
        "color": [0.7, 1.3],
        "hue": [-0.12, 0.12],
        "flips": ["none", "horizontal", "vertical"]
      }
    }
  }'
```

## Submit an augmentation job (upload zip)
```bash
curl -X POST http://localhost:8000/v1/jobs/augmentation \
  -F "file=@/path/to/images.zip" \
  -F 'config_json={"augmentation":{"per_image":5,"brightness":[0.7,1.3],"contrast":[0.7,1.3],"color":[0.7,1.3],"hue":[-0.12,0.12],"flips":["none","horizontal","vertical"]}}'
```

## Submit an augmentation dataset job (upload zip with class folders)
```bash
curl -X POST http://localhost:8000/v1/jobs/augmentation-dataset \
  -F "file=@/path/to/dataset.zip" \
  -F 'config_json={"augmentation":{"per_image":5},"split_seed":42}'
```

## Fetch job status and augmented images
```bash
curl http://localhost:8000/v1/jobs/<job_id>
curl http://localhost:8000/v1/jobs/<job_id>/files/augmented/00001_image_aug01.jpg -o out.jpg
```

## Fetch augmentation manifest with pagination/filtering
```bash
curl "http://localhost:8000/v1/jobs/<job_id>/augmentation/manifest?offset=0&limit=100"
curl "http://localhost:8000/v1/jobs/<job_id>/augmentation/manifest?source_contains=img_0001"
```

## Submit a segmentation job (zip of images)
```bash
curl -X POST http://localhost:8000/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "pipeline_type": "SEGMENTATION",
    "input_path": "/data/images.zip",
    "config": {
      "modules": {
        "segment_zip": "app.modules.segment_yolov8"
      },
      "segmentation": {
        "model": "yolov8n.pt",
        "conf": 0.25,
        "iou": 0.7,
        "device": "cpu",
        "imgsz": 640
      }
    }
  }'
```

## Submit a segmentation job (upload zip)
```bash
curl -X POST http://localhost:8000/v1/jobs/segmentation \
  -F "file=@/path/to/images.zip" \
  -F 'config_json={"segmentation":{"model":"/data/yolo_best.pt","conf":0.25,"iou":0.7,"device":"cpu","imgsz":640}}'
```

## Submit a training job (upload zip)
```bash
curl -X POST http://localhost:8000/v1/jobs/training \
  -F "file=@/path/to/dataset.zip" \
  -F 'config_json={"training":{"dino_model":"vit_small_patch14_dinov2","clip_model":"ViT-L/14","batch_size":16,"max_iter":1000,"device":"cpu"}}'
```

> Note: inside Docker, mount your images directory to `/data` using `docker-compose.yml`.

## Expected module interfaces (examples)
Segmentation (per image):
- `python -m <segment_module> --image <path> --out <segments.json>`
- `segments.json` must include a list of crops or crop file paths (see below)

Augmentation:
- `python -m <augment_module> --segments <segments.json> --config <augment_config.json> --out_dir <dir>`

Classification (per crop image):
- `python -m <classify_module> --image <crop_path> --out <single_pred.json>`

Segmentation (zip of images):
- `python -m <segment_zip_module> --images_dir <dir> --out <detections.json> --crops_dir <dir> --config <segment_config.json>`
- The module should scan all images in `--images_dir`, write a JSON summary, and save cropped object images into `--crops_dir`.

Training (zip of dataset):
- `python -m <train_sku_module> --dataset_dir <dir> --out_dir <dir> --config <train_config.json>`
- The zip should contain a directory with `crop_labels.csv` and a `crops/` folder.

Augmentation dataset (zip with class directories):
- The zip should contain multiple top-level folders, one per class, each with images.
- Outputs: `crops/` and `crop_labels.csv` with train/val/test split (75/15/10).

Download dataset zip:
```bash
curl -o dataset.zip http://localhost:8000/v1/jobs/<job_id>/dataset.zip
```

## Fetch segmentation detections with pagination/filtering
```bash
curl "http://localhost:8000/v1/jobs/<job_id>/segmentation/detections?offset=0&limit=50"
curl "http://localhost:8000/v1/jobs/<job_id>/segmentation/detections?label=person"
```

### `segments.json` shape
Fan-out classification expects:
```json
{
  "crops": [
    {"id": "seg_001", "path": "/abs/or/workspace/seg_001.png"},
    {"id": "seg_002", "path": "/abs/or/workspace/seg_002.png"}
  ]
}
```

## Storage
SQLite DB is stored in `./data/orchestrator.db` (mounted volume in Docker).

## Scaling
Run multiple workers:
```bash
docker compose up --build --scale worker=3
```
