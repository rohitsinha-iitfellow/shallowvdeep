import json
import os
import re
import pprint
from functools import partial
from itertools import islice
from typing import Dict, Any, Tuple, List

import torch
from PIL import Image
from torchvision import ops
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import threading
import time

from bbox_extractor import *
from dino_results import *
from image_utils import *
from load_data import *
from mllm_verifier import *
from config import DATA_PATH, DATASET_PATH
from rci import *


RECORDS_MAX_WORKERS = int(os.environ.get("RECORDS_MAX_WORKERS", 4))   # parallel records
ITEMS_MAX_WORKERS   = int(os.environ.get("ITEMS_MAX_WORKERS", 8))     # per-record (txt,bbox) tasks
MLLM_MAX_WORKERS    = int(os.environ.get("MLLM_MAX_WORKERS", 8))      # per-item MLLM calls
DINO_MAX_WORKERS    = int(os.environ.get("DINO_MAX_WORKERS", 2))      # per-item DINO calls (set 1 if not thread-safe)


MLLM_CALLS_PER_SEC  = float(os.environ.get("MLLM_CALLS_PER_SEC", "0"))
DINO_CALLS_PER_SEC  = float(os.environ.get("DINO_CALLS_PER_SEC", "0"))

# If you used an early-break during dev, set this >0 to cap processed records; 0 = all
MAX_RECORDS         = int(os.environ.get("MAX_RECORDS", 2))
_dino_lock = threading.Lock()

SAVE_INTERVAL = 1
SAVE_PATH = "iou_partial_results.json"



class RateLimiter:
    def __init__(self, calls_per_sec: float):
        self.calls_per_sec = calls_per_sec
        self.lock = threading.Lock()
        self.allowance = calls_per_sec
        self.last_check = time.perf_counter()

    def acquire(self):
        if self.calls_per_sec <= 0:
            return
        with self.lock:
            current = time.perf_counter()
            elapsed = current - self.last_check
            self.last_check = current
            self.allowance += elapsed * self.calls_per_sec
            if self.allowance > self.calls_per_sec:
                self.allowance = self.calls_per_sec
            if self.allowance < 1.0:
                sleep_time = (1.0 - self.allowance) / self.calls_per_sec
                time.sleep(sleep_time)
                self.allowance = 0.0
            else:
                self.allowance -= 1.0

mllm_rate_limiter = RateLimiter(MLLM_CALLS_PER_SEC)
dino_rate_limiter = RateLimiter(DINO_CALLS_PER_SEC)

def crop_image_from_pil(img_pil, bbox):
    xmin, ymin, xmax, ymax = bbox
    return img_pil.crop((xmin, ymin, xmax, ymax))

def normalize_key(key):
    key = key.lower()
    key = re.sub(r'[\s-]+', '', key)
    return key

def get_bbox_iou(boxA, boxB):
    boxA = torch.tensor(boxA).unsqueeze(0)
    boxB = torch.tensor(boxB).unsqueeze(0)
    iou = ops.box_iou(boxA, boxB)
    return iou.item()

def compute_sdi(bounding_boxes: Dict[str, List[int]]) -> float:
    box_values = list(bounding_boxes.values())
    N = len(box_values)
    if N < 2:
        return 0.0
    total_iou = 0.0
    num_pairs = 0
    for i in range(N):
        for j in range(i + 1, N):
            iou = get_bbox_iou(box_values[i], box_values[j])
            total_iou += iou
            num_pairs += 1
    standard_sdi = total_iou / num_pairs
    literal_sdi = total_iou / N
    return literal_sdi

def compute_mrn(rqs_list: List[float]) -> float:
    return 1 - max(rqs_list) if len(rqs_list) > 0 else 0.0


def safe_json_loads(s: str) -> Any:
    try:
        return json.loads(s)
    except Exception as e:
        json_str  = extract_json(s)
        return json.loads(json_str)

def call_mllm(img_pil, img_crop, txt) -> Dict[str, Any]:
    # Optional throttling
    mllm_rate_limiter.acquire()
    raw = mllm_crop_verify(img_pil, img_crop, txt)  # user-provided function
    return safe_json_loads(raw)

def call_dino(img_crop, txt) -> float:
    # Optional throttling
    dino_rate_limiter.acquire()
    with _dino_lock:  # ensure one DINO call at a time if model isn't thread-safe
        rslt = get_dino_from_img_crop_bbox(img_crop, txt)
        # rslt = get_dino_from_img_crop_bbox(img_crop, txt)  # user-provided function
        # print(rslt)
    if len(list(rslt.keys())) > 0:
        key = list(rslt.keys())[0]
        return float(rslt[key]['score'][0])
    return 0.0

def evaluate_one_item(txt: str,
                      bbox: List[int],
                      img_pil,
                      alpha: float,
                      beta: float,
                      mllm_exec: ThreadPoolExecutor,
                      dino_exec: ThreadPoolExecutor) -> Tuple[str, Dict[str, Any]]:
    """
    Returns (txt, per-item result dict)
    """
    img_crop = crop_image_from_pil(img_pil, bbox)

    mllm_future = mllm_exec.submit(call_mllm, img_pil, img_crop, txt)
    dino_future = dino_exec.submit(call_dino, img_crop, txt)

    mllm_resp = {}
    dino_score = 0.0
    mllm_score = 0.0

    # Wait / collect
    try:
        mllm_resp = mllm_future.result()
        mllm_score = float(mllm_resp.get('score', 0.0))
    except Exception as e:
        mllm_resp = {"error": f"MLLM call failed: {repr(e)}"}
        mllm_score = 0.0

    try:
        dino_score = float(dino_future.result())
    except Exception as e:
        dino_score = 0.0

    rqs = (alpha * dino_score) + (beta * mllm_score)

    per_item = {
        "mllm_resp": mllm_resp,
        "dino_score": dino_score,
        "mllm_score": mllm_score,
        "rqs": rqs,
        "bbox": bbox,
    }
    return txt, per_item

def process_one_record(k: str,
                       rec: Dict[str, Any],
                       params: Dict[str, Any],
                       mllm_exec: ThreadPoolExecutor,
                       dino_exec: ThreadPoolExecutor) -> Tuple[str, Dict[str, Any]]:
    """
    Process a single record: extract bboxes, parallel-verify each item, compute scores.
    Returns (record_key, result_dict).
    """
    alpha = params["alpha"]; beta = params["beta"]
    w1 = params["w1"]; w2 = params["w2"]; w3 = params["w3"]; w4 = params["w4"]
    N_max = params["N_max"]

    if len(rec.get('images', [])) != 1:
        return k, {"skipped": True, "reason": "multi-image record"}

    image = rec['images'][0]
    image_path = os.path.join(DATASET_PATH, "/".join(image.split("/")[-2:]))
    img_pil = Image.open(image_path).convert('RGB')

    think_tags_text = extract_thinks(rec['assistant'])
    # extracted = bbox_and_content_extractor(think_tags_text)
    # val = safe_json_loads(extracted)  # dict: {txt: bbox}
    val = {'some object which is not directly related to either the dog bed or the chair': [434,289,492,341],
            'the box': [233, 212, 256, 234],
            'the brown box': [233, 212, 256, 234],
            'the dog bed': [1, 397, 136, 503],
            'the fabric-upholstered modern high-back chair': [0, 172, 129, 301],
            'the table area': [0, 164, 117, 301]}

    sdi_score = compute_sdi(val)

    per_item_results: Dict[str, Dict[str, Any]] = {}
    rqs_scores: List[float] = []
    dino_score_dict: Dict[str, float] = {}

    with ThreadPoolExecutor(max_workers=ITEMS_MAX_WORKERS) as items_exec:
        futures = []
        for txt, bbox in val.items():
            futures.append(
                items_exec.submit(
                    evaluate_one_item, txt, bbox, img_pil, alpha, beta, mllm_exec, dino_exec
                )
            )

        for fut in as_completed(futures):
            try:
                txt, item = fut.result()
                per_item_results[txt] = {"mllm_resp": item["mllm_resp"]}
                dino_score_dict[txt] = item["dino_score"]
                rqs_scores.append(item["rqs"])
            except Exception as e:
                err_txt = f"__error_item_{len(per_item_results)}__"
                per_item_results[err_txt] = {"mllm_resp": {"error": repr(e)}}

    mrn = compute_mrn(rqs_scores)
    rci = rci_score(rqs_scores)  # provided by user
    dpsi = w1 * (1 - sdi_score) + w2 * rci + w3 * mrn + w4 * (len(rqs_scores) / N_max)

    result = {
        'image_path': rec['images'],
        'system': rec.get('system'),
        'user': rec.get('user'),
        'assistant': rec.get('assistant'),
        'extracted_bbox': val,
        'mllm_resp_and_score': per_item_results,
        'dino_score_dict': dino_score_dict,
        'sdi_score': sdi_score,
        'rqs_scores': rqs_scores,
        'mrn': mrn,
        'rci': rci,
        'dpsi': dpsi
    }
    return k, result

if __name__ == "__main__":
    iterable_dict = build_indexed_dict(
        (split_messages_by_role(rec, join=True) for rec in iter_reasoning_chains(DATA_PATH)),
        key="id"
    )

    alpha = 0.4
    beta = 0.6
    w1 = 0.3
    w2 = 0.4
    w3 = 0.2
    w4 = 0.1
    N_max = 10
    IOU = {}

    params = dict(alpha=alpha, beta=beta, w1=w1, w2=w2, w3=w3, w4=w4, N_max=N_max)

    with ThreadPoolExecutor(max_workers=MLLM_MAX_WORKERS) as mllm_exec, \
         ThreadPoolExecutor(max_workers=DINO_MAX_WORKERS) as dino_exec, \
         ThreadPoolExecutor(max_workers=RECORDS_MAX_WORKERS) as records_exec:

        records = list(iterable_dict.items())
        if MAX_RECORDS > 0:
            records = records[:MAX_RECORDS]

        futures = []
        for k, rec in records:
            futures.append(
                records_exec.submit(process_one_record, k, rec, params, mllm_exec, dino_exec)
            )

        for idx, fut in enumerate(tqdm(as_completed(futures), total=len(futures), desc="Processing records")):
            try:
                k, result = fut.result()
                if result.get("skipped"):
                    continue
                IOU[k] = result
            except Exception as e:
                IOU[f"__error_record_{len(IOU)}__"] = {"error": repr(e)}

            if (idx + 1) % SAVE_INTERVAL == 0:
                with open(SAVE_PATH, "w") as f:
                    json.dump(IOU, f, indent=2)
                print(f"[Checkpoint] Saved {len(IOU)} records to {SAVE_PATH}")
    # Example: print a tiny summary
    print(f"Finished. Collected {len(IOU)} results.")
    # pprint.pp(IOU)  # uncomment if you want verbose output
