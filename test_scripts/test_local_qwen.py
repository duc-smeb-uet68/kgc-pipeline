import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
model_name = "Qwen/Qwen3-14B"
print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
