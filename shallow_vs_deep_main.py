from bbox_extractor import *
from dino_results import *
from image_utils import *
from load_data import *
from mllm_verifier import *
from config import DATA_PATH
import json
import os
import pprint
from config import DATASET_PATH
from rci import *

# Build a small iterable dictionary (limit to avoid loading huge files)
iterable_dict = build_indexed_dict(
    (split_messages_by_role(rec, join=True) for rec in iter_reasoning_chains(DATA_PATH)),
    key="id"
)


def crop_image(image_path,bbox):
    img = Image.open(image_path).convert('RGB')
    xmin,ymin,xmax,ymax = bbox
    img_cropped = img.crop((xmin, ymin, xmax, ymax))
    return img_cropped


# 1. Define a normalization function
def normalize_key(key):
    """Converts key to lowercase and removes all spaces and hyphens."""
    key = key.lower()
    # Remove hyphens and spaces
    key = re.sub(r'[\s-]+', '', key)
    return key

from torchvision import ops
def get_bbox_iou(boxA, boxB):
    """
    Calculate the Intersection over Union (IoU) of two bounding boxes.
    Each box is defined by a list of four numbers: [x_min, y_min, x_max, y_max].
    """
    # Convert to tensors
    boxA = torch.tensor(boxA).unsqueeze(0)  # Shape: [1, 4]
    boxB = torch.tensor(boxB).unsqueeze(0)  # Shape: [1, 4]

    # Calculate IoU
    iou = ops.box_iou(boxA, boxB)  # Shape: [1, 1]
    return iou.item()  # Return as a float


def compute_sdi(bounding_boxes):
    box_values = list(bounding_boxes.values())
    N = len(box_values)
    if N < 2:
        return 0.0

    total_iou = 0.0
    num_pairs = 0

    for i in range(N):
        for j in range(i + 1, N): # j starts from i + 1 to ensure i != j and avoid duplicate pairs
            iou = get_bbox_iou(box_values[i], box_values[j])
            total_iou += iou
            num_pairs += 1
            
    standard_sdi = total_iou / num_pairs 
    literal_sdi = total_iou / N
    return literal_sdi

def compute_mrn(rqs_list):
    mrn = 1 - max(rqs_list)
    return mrn


if __name__ == "__main__":

    alpha = 0.4
    beta = 0.6
    w1 = 0.3
    w2 = 0.4
    w3 = 0.2
    w4 = 0.1
    N_max = 10  # Maximum number of objects considered for normalization
    IOU = {}

    for idx,(k,rec) in enumerate(iterable_dict.items()):
        if len(rec['images']) > 1:
            continue
        image = rec['images'][0]
        image_path = os.path.join(DATASET_PATH,"/".join(image.split("/")[-2:]))
        img_pil = Image.open(image_path).convert('RGB')
        think_tags_text = extract_thinks(rec['assistant'])
        print(think_tags_text)
        # json_text = extract_json(bbox_and_content_extractor(think_tags_text))
        # json_text = bbox_and_content_extractor(think_tags_text)
        # val = json.loads(json_text)
        val = {'some object which is not directly related to either the dog bed or the chair': [434,289,492,341],
            'the box': [233, 212, 256, 234],
            'the brown box': [233, 212, 256, 234],
            'the dog bed': [1, 397, 136, 503],
            'the fabric-upholstered modern high-back chair': [0, 172, 129, 301],
            'the table area': [0, 164, 117, 301]}
        sdi_score = compute_sdi(val)
        rqs_scores = []
        mllm_resp_and_score = {}
        dino_score_dict = {}
        for txt,bbox in val.items():
            img_crop = crop_image(image_path,bbox)
            mllm_resp_raw = mllm_crop_verify(img_pil, img_crop, txt)
            mllm_resp_json = json.loads(mllm_resp_raw)
            mllm_resp = mllm_resp_json
            mllm_score = mllm_resp['score']
            rslt = get_dino_from_img_crop_bbox(img_crop,txt)
            print(rslt)
            if len(list(rslt.keys())) > 0:
                key = list(rslt.keys())[0]
                dino_score = rslt[key]['score'][0]
            else:
                dino_score = 0.0
            dino_score_dict[txt] = dino_score
            rqs = (alpha * dino_score) + (beta * mllm_score)
            rqs_scores.append(rqs)
            mllm_resp_and_score[txt] = {'mllm_resp': mllm_resp}
        mrn = compute_mrn(rqs_scores)
        rci = rci_score(rqs_scores)
        dpsi = w1 * (1 - sdi_score) + w2 * rci + w3 * mrn + w4 * (len(rqs_scores) / N_max) # PRJT Claude Review Inspired
        print(dpsi,rci)
        IOU[k] = {
            'image_path': rec['images'],
            'system': rec['system'],
            'user': rec['user'],
            'assistant': rec['assistant'],
            'extracted_bbox': val,
            'mllm_resp_and_score': mllm_resp_and_score,
            'dino_score_dict': dino_score_dict,
            'sdi_score': sdi_score,
            'rqs_scores': rqs_scores,
            'mrn': mrn,
            'rci': rci,
            'dpsi': dpsi
        }
        print(dino_score_dict)
        if idx >= 1:
            break