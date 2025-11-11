import itertools
import re
import random
import json
from typing import List, Dict
from openai import OpenAI
from config import l_api_base, l_api_key,LANG_MODEL

LCLIENT = OpenAI(
    api_key=l_api_key,
    base_url=l_api_base,
)

system_prompt = """You are a critical evaluator checking whether a model's reasoning process supports its final answer.
You will be given:
1. A question the model was asked,
2. The model's reasoning trace (its step-by-step thoughts), and
3. The model's final answer.

Your job is to:
- Determine whether the final answer is consistent with the reasoning steps.
- Judge only internal consistency — whether the reasoning logically leads to the answer, not whether the answer is factually correct or the reasoning is accurate to the real world.
- Do not introduce any new facts, assumptions, or world knowledge beyond what appears in the reasoning trace.
- Provide a consistency score between 0 and 1, where:
  - 1.0 = fully consistent (final answer follows directly and coherently from the reasoning),
  - 0.5 = partially consistent (some steps support the answer but there are logical jumps, contradictions, or missing justifications),
  - 0.0 = inconsistent (the final answer contradicts or ignores the reasoning).

Then, briefly explain your reasoning behind the score in 2-3 sentences.

Output your result in this JSON format:
{
  "consistency_score": float,
  "explanation": "string"
}
"""


user_prompt_template = """You are given the following information:

Question:
{question}

Model Reasoning Trace:
{reasoning_trace}

Final Answer:
{final_answer}

Evaluate whether the final answer is logically consistent with the reasoning trace according to the above instructions."""


def reason_consistency(question_text, trace_text, answer_text):
    user_prompt = user_prompt_template.format(
        question=question_text,
        reasoning_trace=trace_text,
        final_answer=answer_text
        )   
    response = LCLIENT.chat.completions.create(
    model=LANG_MODEL,
    messages=[
        {"role": "system", "content": [{"type": "text","text": system_prompt,}]},
        {"role": "user","content": [{"type": "text", "text": user_prompt}]}
    ],temperature=0.0)
    return response.choices[0].message.content
