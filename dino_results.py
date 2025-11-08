import requests

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

model_id = "openmmlab-community/mm_grounding_dino_large_all"
device = "cuda"

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)

def get_dino_bbox(image_path,val_dict_keys):

    image = Image.open(image_path).convert("RGB")
    text_labels = [val_dict_keys]

    inputs = processor(images=image, text=text_labels, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        threshold=0.4,
        text_threshold=0.3,
        target_sizes=[(image.height, image.width)]
    )
    # Retrieve the first image result
    # result = results[0]
    result_dict = {}
    for result in results:
        for box, score, text_label in zip(result["boxes"], result["scores"], result["text_labels"]):
            box = [round(x, 2) for x in box.tolist()]
            if text_label not in list(result_dict.keys()):
                result_dict[text_label] = {"box": [box], "score": [score.item()]}
            else:
                result_dict[text_label]['box'].append(box)
                result_dict[text_label]['score'].append(score.item())

    return result_dict




def get_dino_from_img_crop_bbox(img,text_label):

    image = img.convert("RGB")
    text_labels = [text_label]

    inputs = processor(images=image, text=text_labels, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        threshold=0.4,
        text_threshold=0.3,
        target_sizes=[(image.height, image.width)]
    )
    # Retrieve the first image result
    # result = results[0]
    result_dict = {}
    for result in results:
        for box, score, text_label in zip(result["boxes"], result["scores"], result["text_labels"]):
            box = [round(x, 2) for x in box.tolist()]
            if text_label not in list(result_dict.keys()):
                result_dict[text_label] = {"box": [box], "score": [score.item()]}
            else:
                result_dict[text_label]['box'].append(box)
                result_dict[text_label]['score'].append(score.item())

    return result_dict