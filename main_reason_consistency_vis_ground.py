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

from image_utils import *
from load_data import *
from reason_consistency import *
from vis_ground import *
from config import DATA_PATH, DATASET_PATH


RECORDS_MAX_WORKERS = int(os.environ.get("RECORDS_MAX_WORKERS", 4))   # parallel records
ITEMS_MAX_WORKERS   = int(os.environ.get("ITEMS_MAX_WORKERS", 8))     # per-record (txt,bbox) tasks
LLM_MAX_WORKERS    = int(os.environ.get("LLM_MAX_WORKERS", 8))      # per-item MLLM calls
MLLM_MAX_WORKERS_VG    = int(os.environ.get("MLLM_MAX_WORKERS_VG", 8))      # per-item MLLM calls



MLLM_CALLS_PER_SEC  = float(os.environ.get("MLLM_CALLS_PER_SEC", "0"))
MLLM_VG_CALLS_PER_SEC = float(os.environ.get("MLLM_CALLS_PER_SEC", "0"))
# If you used an early-break during dev, set this >0 to cap processed records; 0 = all
MAX_RECORDS         = int(os.environ.get("MAX_RECORDS", 100))

SAVE_INTERVAL = 1
SAVE_PATH = "reason_cons_vis_ground.json"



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
mllm_rate_limiter_vg = RateLimiter(MLLM_VG_CALLS_PER_SEC)

def safe_json_loads(s: str) -> Any:
    try:
        return json.loads(s)
    except Exception as e:
        json_str  = extract_json(s)
        return json.loads(json_str)

def call_reason_consistency(question_text, trace_text, answer_text) -> Dict[str, Any]:
    # Optional throttling
    mllm_rate_limiter.acquire()
    raw = reason_consistency(question_text, trace_text, answer_text)
    return safe_json_loads(raw)

def call_vis_ground(full_image, question_text, trace_text) -> Dict[str, Any]:
    # Optional throttling
    mllm_rate_limiter_vg.acquire()
    raw = mllm_vis_ground(full_image, question_text, trace_text)
    return safe_json_loads(raw)


def evaluate_one_item(full_image,question_text, trace_text, answer_text,
                      llm_exec: ThreadPoolExecutor,mllm_exec_vg:ThreadPoolExecutor ) -> Tuple[str, Dict[str, Any]]:

    llm_future = llm_exec.submit(call_reason_consistency, question_text, trace_text, answer_text)
    mllm_future = mllm_exec_vg.submit(call_vis_ground, full_image, question_text, trace_text)


    llm_resp = {}
    llm_score = 0.0

    # Wait / collect
    try:
        llm_resp = llm_future.result()
        llm_score = float(llm_resp.get('consistency_score', 0.0))
    except Exception as e:
        llm_resp = {"error": f"MLLM call failed: {repr(e)}"}
        llm_score = 0.0

    try:
        mllm_resp = mllm_future.result()
        mllm_score = float(mllm_resp.get('final_grounding_score', 0.0))
    except Exception as e:
        mllm_resp = {"error": f"MLLM call failed: {repr(e)}"}
        mllm_score = 0.0


    per_item = {
        "llm_resp": llm_resp,
        "llm_score": llm_score,
    }
    vis_ground = {
        "mllm_resp": mllm_resp,
        "mllm_score": mllm_score,
    }


    return per_item, vis_ground

def process_one_record(k: str,
                       rec: Dict[str, Any],
                       params: Dict[str, Any],
                       llm_exec: ThreadPoolExecutor,
                       mllm_exec_vg: ThreadPoolExecutor) -> Tuple[str, Dict[str, Any]]:
    """
    Process a single record: extract bboxes, parallel-verify each item, compute scores.
    Returns (record_key, result_dict).
    """
    if len(rec.get('images', [])) != 1:
        return k, {"skipped": True, "reason": "multi-image record"}

    image = rec['images'][0]
    image_path = os.path.join(DATASET_PATH, "/".join(image.split("/")[-2:]))
    full_image = Image.open(image_path).convert('RGB')

    think_tags_text = extract_thinks(rec['assistant'])
    answer_tag_text = extract_answers(rec['assistant'])
    question = rec['assistant'][7:]

    per_item,vg_item = evaluate_one_item(full_image, question, think_tags_text, answer_tag_text,llm_exec,mllm_exec_vg)
    result = {
        'image_path': rec['images'],
        'system': rec.get('system'),
        'user': rec.get('user'),
        'assistant': rec.get('assistant'),
        'llm_reason_consistency': per_item,
        'vis_ground_score':vg_item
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

    with ThreadPoolExecutor(max_workers=LLM_MAX_WORKERS) as llm_exec, \
        ThreadPoolExecutor(max_workers=MLLM_MAX_WORKERS_VG) as mllm_exec_vg, \
        ThreadPoolExecutor(max_workers=RECORDS_MAX_WORKERS) as records_exec:

        records = list(iterable_dict.items())
        if MAX_RECORDS > 0:
            records = records[:MAX_RECORDS]

        futures = []
        for k, rec in records:
            futures.append(
                records_exec.submit(process_one_record, k, rec, params, llm_exec,mllm_exec_vg)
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
