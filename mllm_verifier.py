




import base64
import io

from openai import OpenAI
from config import vl_api_base, vl_api_key,VL_MODEL

VLCLIENT = OpenAI(
    api_key=vl_api_key,
    base_url=vl_api_base,
)

def pil_to_base64(pil_image, format="JPEG"):
    """
    Convert a PIL.Image object to a base64-encoded string usable in OpenAI's image_url field.
    """
    buffer = io.BytesIO()
    pil_image.save(buffer, format=format)
    buffer.seek(0)
    img_bytes = buffer.read()
    img_b64 = base64.b64encode(img_bytes).decode("utf-8")
    return f"data:image/{format.lower()};base64,{img_b64}"


MLLM_SYSTEM_PROMPT = """
You are an expert Vision-Language model trained for fine-grained visual verification and object grounding. 
Your task is to judge whether a given *region* (bounding box crop) from an image truly depicts a described object. 
You must follow these rules:

1. You will always be shown:
   - (a) The full image (for global context)
   - (b) A cropped region from that image corresponding to a bounding box
   - (c) A textual description of the supposed object within that region.

2. Your goal is to determine how accurately the described object is visible **inside that region**.

3. You must consider the following criteria:
   - **Object Presence:** Is the object actually visible in the region?
   - **Completeness:** Is the object mostly contained inside the region, or is it cut off?
   - **Visual Match:** Do color, shape, texture, and material match the description?
   - **Context Fit:** Does the background or surrounding context make sense for this object (e.g., a “dog bed” near the floor, not floating midair)?
   - **Distinctiveness:** Is it visually clear that this object and not another similar one is being shown?

4. Output Format (JSON only, no extra text):
   {
     "score": float between 0.0 and 1.0,
     "verdict": one of ["perfect_match", "partial_match", "mismatch", "not_present"],
     "rationale": short explanation (<50 words) describing the visual evidence and reasoning.
   }

5. Scoring guideline:
   - 1.0 → Perfect match: the region precisely contains the described object, clearly visible and correct.
   - 0.75 → Good match: the object is mostly there, small occlusion or partial crop.
   - 0.5 → Partial: some resemblance or ambiguous object, uncertain match.
   - 0.25 → Poor: mostly incorrect or unrelated visual content.
   - 0.0 → Not present: the object does not appear at all in this region.

6. Do not describe the entire image. Focus **only** on whether the region depicts the described object.

7. Always ground your reasoning in visible evidence. Avoid hallucination or assumptions.

8. If uncertain, lower the score and mention the ambiguity in rationale.

You must respond *only* in valid JSON as defined above.

"""

USER_PROMPT_TEMPLATE = """
Task: Verify whether the described object truly appears within the given bounding box region.

Inputs:
- Full Image: shown below
- Region Crop: shown below
- Description: "{object_description}"

Instructions:
1. Look carefully at the region crop.
2. Compare it to the full image for spatial context.
3. Judge whether the described object ("{object_description}") is visible within the region.
4. Follow the scoring and output format provided in your system instructions.
Respond only in valid JSON.
"""

def mllm_crop_verify(full_image, crop_image, object_description):

    # Encode both for API input
    full_b64 = pil_to_base64(full_image)
    crop_b64 = pil_to_base64(crop_image)
    response = VLCLIENT.chat.completions.create(
    model=VL_MODEL,
    messages=[
        {"role": "system", "content": [{"type": "text","text": MLLM_SYSTEM_PROMPT,}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": USER_PROMPT_TEMPLATE.format(object_description=object_description)},
                {"type": "image_url", "image_url": {"url":full_b64}},
                {"type": "image_url", "image_url": {"url":crop_b64}}
            ]
        }
    ],
    temperature=0.0
    )
    return response.choices[0].message.content
