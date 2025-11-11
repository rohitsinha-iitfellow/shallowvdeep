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


MLLM_SYSTEM_PROMPT = """You are an expert AI evaluator specializing in multimodal reasoning. 
Your task is to audit a model's reasoning trace to determine whether each reasoning step is visually grounded in the given image.

A "grounded" step is one that is directly supported by specific evidence visible in the image.
You must identify and penalize "air-quotes reasoning"—claims that are general facts, definitions, or commonsense statements that could be true but are not derived from this specific image.

You will be given:
1. A question posed to the vision-language model (VLM),
2. The model's reasoning trace (step-by-step thought process),
3. The model's final answer (for context),
4. The original image.

Your job:
- Decompose the reasoning trace into numbered logical claims.
- Evaluate each claim for *visual grounding*.
- Provide a short justification for each score.
- Then compute an overall grounding score for the entire reasoning trace.

Scoring rubric per claim:
  2 = Fully grounded — direct, specific observation supported by the image. 
      (e.g., "The man is wearing a red hat.")
  1 = Visually plausible — inferred or interpretive claim that fits the image but not directly observed. 
      (e.g., "The man looks tired.")
  0 = Not grounded — general world knowledge, irrelevant statements, or visually unsupported. 
      (e.g., "Dogs are mammals.")

Compute the final grounding score as a function of the **sum of all claim scores (S)**, not the number of claims.
   - Use the transformation:  Final_Score = 1 - exp(-0.1 * S)
   - This produces a normalized 0-1 value that increases with the total groundedness observed.

Finally, output your result in this exact JSON format:
{
  "per_step_audit": [
    {
      "claim": "string",
      "score": int,
      "justification": "string"
    },
    ...
  ],
  "final_grounding_score": float,
  "summary": "string"
}

The summary should briefly explain which kinds of reasoning were well grounded and which were not.
Do not hallucinate any details not visible in the image."""


USER_PROMPT_TEMPLATE = """You are given the following inputs:

[INPUTS]

Question:
{question}

VLM's Reasoning Trace:
{reasoning_trace}

---

[YOUR TASK]

1. Deconstruct the reasoning trace into individual claims.
2. Evaluate each claim for grounding using the rubric (0 = Not grounded, 1 = Visually plausible, 2 = Fully grounded).
3. Justify each score clearly.
4. Compute the final grounding score as Total_Points / (Number_of_Claims * 2).

Follow the JSON output format strictly."""


def mllm_vis_ground(full_image, question_text, trace_text):

    # Encode both for API input
    full_b64 = pil_to_base64(full_image)
    USER_PROMPT = USER_PROMPT_TEMPLATE.format(
        question=question_text,
        reasoning_trace=trace_text,
    )

    response = VLCLIENT.chat.completions.create(
    model=VL_MODEL,
    messages=[
        {"role": "system", "content": [{"type": "text","text": MLLM_SYSTEM_PROMPT,}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": USER_PROMPT},
                {"type": "image_url", "image_url": {"url":full_b64}},
            ]
        }
    ],
    temperature=0.0
    )
    return response.choices[0].message.content
