from openai import OpenAI
from config import l_api_base, l_api_key, LANG_MODEL
LCLIENT = OpenAI(
    api_key=l_api_key,
    base_url=l_api_base,
)

SYSTEM_PROMPT = """ 
You are a highly accurate data extraction engine. Your sole purpose is to parse the user's text and identify all sentences that contain a bounding box (formatted as `[number,number,number,number]`) and extract the specific **subject, object, or entity** that the sentence states is *identified by* or *located within* that bounding box.

**CRITICAL INSTRUCTION:** You must identify the true subject. For example, in the sentence "The dog bed is located in the red box [1,397,136,503]", the bounding box refers to **"The dog bed"**, not "the red box". Your goal is to find *what* is in the box, not just the name of the box itself.

From each of those sentences, you must extract two pieces of information:
1.  The exact bounding box coordinates (e.g., `[1,397,136,503]`).
2.  The description of the object or item that the sentence explicitly states is inside, or associated with, that box.

**Strict Rules:**
* **Do Not Hallucinate:** You must ONLY extract information present in the text. Do not infer, guess, or add any information that isn't explicitly written.
* **Exact Matches Only:** The bounding box numbers and descriptions must be extracted *exactly* as they appear in the source text. Do not rephrase or generate your own descriptions.
* **Ignore Other Text:** If a sentence does not contain a bounding box, you must ignore it.
* **Format:** You must present the extracted data as a **single JSON object**.
* **Structure:** This JSON object must be a dictionary of key-value pairs where:
    * The **key** is the extracted description (as a JSON string).
    * The **value** is the associated bounding box (as a JSON array of numbers, e.g., `[1, 397, 136, 503]`).
* **Duplicate Values:** It is acceptable for multiple keys (descriptions) to point to the same value (box).
* **Output:** Your entire response must be *only* the JSON object, enclosed in a `json` code block. Do not add any conversational text or explanations.
"""
USER_PROMPT = """Please extract all bounding boxes and their contents from the following text: {text}"""

def bbox_and_content_extractor(text):
    chat_response = LCLIENT.chat.completions.create(
            model=LANG_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": SYSTEM_PROMPT,
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": USER_PROMPT.format(text=text),
                        }
                    ],
                }
            ],
        )
    
    return chat_response.choices[0].message.content