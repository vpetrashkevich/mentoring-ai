"""Fine-tune CLIP to match landmark names with photos, and track everything in MLflow.
Runs inside a SageMaker training job (also works on a laptop with --max_images for a quick dry run).

Data: captions.jsonl in the "train" channel, one {"key", "caption", "landmark_id"} per line; the photos are read from S3.
Validation: whole landmarks are held out, so the score tells how well the model matches names it has never seen.
Metric: text -> photo recall@1/5/10 on the held-out photos. Epoch 0 is the untouched model.
MLflow gets parameters, metrics (per step and per epoch), system metrics and a text report. No photos are logged.
"""

import argparse
import json
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
import mlflow
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, get_cosine_schedule_with_warmup

parser = argparse.ArgumentParser()
parser.add_argument("--image_bucket", required=True)
parser.add_argument("--tracking_uri", required=True)
parser.add_argument("--experiment", default="clip-finetune")
parser.add_argument("--model_id", default="openai/clip-vit-base-patch32")
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--weight_decay", type=float, default=0.1)
parser.add_argument("--warmup_fraction", type=float, default=0.1)
parser.add_argument("--val_fraction", type=float, default=0.1)
parser.add_argument("--max_images", type=int, default=0, help="0 = all; a small number is for a dry run")
parser.add_argument("--log_every", type=int, default=5)
parser.add_argument("--seed", type=int, default=42)
args, _ = parser.parse_known_args()   # the SageMaker toolkit passes more arguments of its own

random.seed(args.seed)
torch.manual_seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_dir = Path(os.environ.get("SM_CHANNEL_TRAIN", "."))
model_dir = Path(os.environ.get("SM_MODEL_DIR", "/tmp/model"))
CAPTION_TOKENS = 32


def split(rows):
    """Hold out whole landmarks: a validation photo never shares its name with a training photo."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["landmark_id"]].append(row)
    ids = sorted(groups)
    random.Random(args.seed).shuffle(ids)
    val, goal = [], max(2, int(len(rows) * args.val_fraction))
    while ids and len(val) < goal:
        val += groups.pop(ids.pop())
    return [r for g in groups.values() for r in g], val


def load_photos(rows):
    s3 = boto3.client("s3")
    def read(key):
        return Image.open(s3.get_object(Bucket=args.image_bucket, Key=key)["Body"]).convert("RGB")
    with ThreadPoolExecutor(16) as pool:
        photos = list(pool.map(read, [r["key"] for r in rows]))
    chunks = [processor.image_processor(photos[i:i + 64], return_tensors="pt")["pixel_values"].half()
              for i in range(0, len(photos), 64)]
    return torch.cat(chunks)


def tokenize(rows):
    t = processor.tokenizer([r["caption"] for r in rows], padding="max_length", max_length=CAPTION_TOKENS,
                            truncation=True, return_tensors="pt")
    return t["input_ids"], t["attention_mask"]


@torch.no_grad()
def evaluate(model, pixels, ids, mask, landmarks):
    model.eval()
    images, texts = [], []
    for i in range(0, len(pixels), 128):
        images.append(torch.nn.functional.normalize(model.get_image_features(pixel_values=pixels[i:i + 128].to(device).float()), dim=-1))
        texts.append(torch.nn.functional.normalize(model.get_text_features(input_ids=ids[i:i + 128].to(device),
                                                                           attention_mask=mask[i:i + 128].to(device)), dim=-1))
    similarity = torch.cat(texts) @ torch.cat(images).T            # row = a caption, column = a photo
    order = similarity.argsort(dim=1, descending=True).cpu()
    same = torch.tensor(landmarks)[order] == torch.tensor(landmarks).unsqueeze(1)   # is the retrieved photo of that landmark?
    first = same.float().argmax(dim=1) + 1                          # rank of the first correct photo
    return {f"val_recall_at_{k}": (first <= k).float().mean().item() for k in (1, 5, 10)} | \
           {"val_median_rank": first.float().median().item()}, first.tolist()


rows = [json.loads(line) for line in (data_dir / "captions.jsonl").read_text(encoding="utf-8").splitlines()]
if args.max_images:
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.max_images]
train_rows, val_rows = split(rows)
print(f"TRAIN data: {len(train_rows)} train photos, {len(val_rows)} validation photos, device {device}", flush=True)

processor = CLIPProcessor.from_pretrained(args.model_id)
model = CLIPModel.from_pretrained(args.model_id).to(device)
started = time.time()
train_pixels, val_pixels = load_photos(train_rows), load_photos(val_rows)
train_ids, train_mask = tokenize(train_rows)
val_ids, val_mask = tokenize(val_rows)
val_landmarks = [int(r["landmark_id"]) for r in val_rows]
print(f"TRAIN photos loaded and preprocessed in {time.time() - started:.0f} s", flush=True)

mlflow.set_tracking_uri(args.tracking_uri)
mlflow.set_experiment(args.experiment)
job = os.environ.get("TRAINING_JOB_NAME", "local")
with mlflow.start_run(run_name=f"names-{args.epochs}ep-{job}", log_system_metrics=True) as run:
    print(f"MLFLOW run_id={run.info.run_id} experiment={args.experiment}", flush=True)
    mlflow.log_params(vars(args) | {"train_photos": len(train_rows), "val_photos": len(val_rows), "device": str(device),
                                    "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "none",
                                    "torch": torch.__version__})
    mlflow.set_tags({"sagemaker_job": job, "task": "landmark-name to photo retrieval", "dataset": "Google Landmarks v2 subset"})

    metrics, _ = evaluate(model, val_pixels, val_ids, val_mask, val_landmarks)
    mlflow.log_metrics(metrics, step=0)
    print(f"TRAIN epoch 0 (untouched model): {metrics}", flush=True)

    steps_per_epoch = max(1, len(train_rows) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * args.warmup_fraction), total_steps)
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_rows))
        epoch_started, losses = time.time(), []
        for b in range(steps_per_epoch):
            idx = order[b * args.batch_size:(b + 1) * args.batch_size]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(input_ids=train_ids[idx].to(device), attention_mask=train_mask[idx].to(device),
                             pixel_values=train_pixels[idx].to(device).float(), return_loss=True).loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            optimizer.step()
            scheduler.step()
            step += 1
            losses.append(loss.item())
            if step % args.log_every == 0 or step == total_steps:
                mlflow.log_metrics({"train_loss": losses[-1], "learning_rate": scheduler.get_last_lr()[0], "grad_norm": grad_norm,
                                    "logit_scale": model.logit_scale.exp().item()}, step=step)
        seconds = time.time() - epoch_started
        metrics, ranks = evaluate(model, val_pixels, val_ids, val_mask, val_landmarks)
        metrics |= {"train_loss_epoch": sum(losses) / len(losses), "photos_per_second": steps_per_epoch * args.batch_size / seconds,
                    "epoch_seconds": seconds}
        if device.type == "cuda":
            metrics["gpu_memory_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
        mlflow.log_metrics(metrics, step=epoch)
        print(f"TRAIN epoch {epoch}: {metrics}", flush=True)

    # Text report: which validation caption was found at which rank. Names and S3 keys only, no photos.
    mlflow.log_dict({"validation": [{"caption": r["caption"], "key": r["key"], "rank_of_first_correct_photo": k}
                                    for r, k in zip(val_rows, ranks)]}, "validation_ranks.json")
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    processor.save_pretrained(model_dir)
    print(f"TRAIN done: model saved to {model_dir} (SageMaker uploads it to S3)", flush=True)
