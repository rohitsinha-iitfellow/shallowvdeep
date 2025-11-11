# Utilities to iterate over a large JSON/JSONL dataset as Python dicts and
# split `messages` into separate dictionary entries by role.
import json
import itertools
from pathlib import Path
from typing import Dict, Iterable, Iterator, Any, Optional, Union

def _first_non_ws_char(path: Union[str, Path]) -> Optional[str]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        while True:
            ch = f.read(1)
            if not ch:
                return None
            if not ch.isspace():
                return ch


def is_jsonl(path: Union[str, Path]) -> bool:
    # Heuristic: if the first non-whitespace char is not '[' or '{', assume JSONL.
    ch = _first_non_ws_char(path)
    return ch not in ("[", "{")


def split_messages_by_role(
    item: Dict[str, Any],
    roles: Iterable[str] = ("system", "user", "assistant"),
    join: bool = True,
    join_with: str = "\n\n",
) -> Dict[str, Any]:
    """
    Given a dict with a `messages` array of {role, content} items, return a copy
    where `messages` is replaced by separate entries per role (e.g., `system`, `user`, `assistant`).
    - If `join` is True, contents for the same role are concatenated with `join_with`.
    - If `join` is False, values are kept as lists of strings.
    """
    if not isinstance(item, dict):
        return item

    msgs = item.get("messages")
    if not isinstance(msgs, list):
        return item

    grouped: Dict[str, list] = {r: [] for r in roles}
    for m in msgs:
        if isinstance(m, dict):
            role = m.get("role")
            content = m.get("content")
            if role in grouped and content is not None:
                grouped[role].append(str(content))

    # Build output sans `messages`
    out = dict(item)
    out.pop("messages", None)

    if join:
        for r in grouped:
            out[r] = join_with.join(grouped[r]) if grouped[r] else ""
    else:
        for r in grouped:
            out[r] = grouped[r]

    return out


def iter_reasoning_chains(path: Union[str, Path]) -> Iterator[Dict[str, Any]]:
    """
    Returns an iterator of Python dicts from the dataset at `path`.
    - Supports JSONL (newline-delimited JSON objects) without loading entire file.
    - Attempts streaming for JSON arrays using `ijson` if available; falls back to json.load otherwise.
    - Supports single JSON object.
    """
    p = Path(path)
    if is_jsonl(p):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
                else:
                    # If a line isn't a dict, wrap it for consistency
                    yield {"value": obj}
    else:
        # Try streaming arrays with ijson if installed
        try:
            import ijson  # type: ignore
            with p.open("r", encoding="utf-8") as f:
                # If top-level is an array, this yields items lazily; if it's an object, this won't match.
                any_yielded = False
                for obj in ijson.items(f, "item"):
                    any_yielded = True
                    if isinstance(obj, dict):
                        yield obj
                    else:
                        yield {"value": obj}
            if any_yielded:
                return
            # If nothing was yielded, fall back to full load (top-level likely not an array)
        except Exception:
            # ijson not available or failed; fall back
            pass

        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            # Iterate over values while preserving keys via an added field
            for k, v in data.items():
                if isinstance(v, dict):
                    v_with_key = dict(v)
                    v_with_key.setdefault("__key__", k)
                    yield v_with_key
                else:
                    yield {"__key__": k, "value": v}
        elif isinstance(data, list):
            for i, item in enumerate(data):
                if isinstance(item, dict):
                    item_with_idx = dict(item)
                    item_with_idx.setdefault("__index__", i)
                    yield item_with_idx
                else:
                    yield {"__index__": i, "value": item}
        else:
            # Fallback: single primitive value
            yield {"value": data}


def build_indexed_dict(
    items: Iterable[Dict[str, Any]], key: Optional[str] = None, limit: Optional[int] = None
) -> Dict[Union[str, int], Dict[str, Any]]:
    """
    Builds a dictionary you can iterate over easily.
    - If `key` is provided and present in an item, use it; otherwise fall back to enumerate index.
    - If `limit` is set, only the first N items are collected (useful for very large files).
    """
    result: Dict[Union[str, int], Dict[str, Any]] = {}
    iterator = items if limit is None else itertools.islice(items, limit)
    for idx, item in enumerate(iterator):
        if key and isinstance(item, dict) and key in item:
            result[item[key]] = item
        else:
            result[idx] = item
    return result


import re

def extract_json(text):
    m = re.search(r"```json(.*?)```", text, flags=re.S)
    json_content = m.group(1).strip() if m else None
    return json_content

def extract_thinks(text):
    m = re.search(r"<think>(.*?)</think>", text, flags=re.S)
    think_content = m.group(1).strip() if m else None
    return think_content

def extract_answers(text):
    m = re.search(r"<answer>(.*?)</answer>", text, flags=re.S)
    think_content = m.group(1).strip() if m else None
    return think_content

# # Example usage: peek at the first 3 transformed items and build a small dict for iteration
# _transformed_iter = (split_messages_by_role(rec, join=True) for rec in iter_reasoning_chains(DATA_PATH))
# preview = list(itertools.islice(_transformed_iter, 3))
# print(f"Preview count: {len(preview)}")
# for i, rec in enumerate(preview):
#     keys = sorted(rec.keys())
#     print(f"Item {i} keys: {keys}")
#     # If present, show short snippets
#     for role in ("system", "user", "assistant"):
#         if role in rec and isinstance(rec[role], str) and rec[role]:
#             snippet = rec[role][:120].replace("\n", " ") + ("..." if len(rec[role]) > 120 else "")
#             print(f"  {role}: {snippet}")

# # Build a small iterable dictionary (limit to avoid loading huge files)
# iterable_dict = build_indexed_dict(
#     (split_messages_by_role(rec, join=True) for rec in iter_reasoning_chains(DATA_PATH)),
#     key="id"
# )
# print(f"Iterable dict size (limited): {len(iterable_dict)}")
# # Iterate example:
# # for k, rec in iterable_dict.items():
# #     ...
