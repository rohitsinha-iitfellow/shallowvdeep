from openai import OpenAI

vl_api_key = "EMPTY"
vl_api_base = "http://localhost:8000/v1"
VL_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"

l_api_key = "EMPTY"
l_api_base = "http://localhost:8001/v1"
LANG_MODEL = "Qwen/Qwen3-4B-Instruct-2507" # "Qwen/Qwen3-30B-A3B-Instruct-2507"
DATA_PATH = "/data1/rohit_sinha/aditya_datasetsubset/shallow_vs_deep/reasoning_chains_train.json"

DATASET_PATH = "/data1/rohit_sinha/aditya_datasetsubset/shallow_vs_deep/spatial_reasoning"
# vllm serve Qwen/Qwen2.5-VL-7B-Instruct  --host 0.0.0.0 --port 8000 --tensor-parallel-size 2 --dtype float16
# export CUDA_VISIBLE_DEVICES=2,3 
# vllm serve Qwen/Qwen3-4B-Instruct-2507  --host 0.0.0.0 --port 8001 --tensor-parallel-size 2 --dtype float16
