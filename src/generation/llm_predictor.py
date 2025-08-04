# src/generation/llm_predictor.py
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY            = os.getenv("TOGETHER_API_KEY")
COMPLETION_MODEL   = os.getenv("TOGETHER_COMPLETION_MODEL", "gemma-002")
BASE_URL           = "https://api.togethercomputer.com"
USE_LOCAL_ONLY     = os.getenv("USE_LOCAL_ONLY", "false").lower() in ("1", "true")

class LLMPredictor:
    def __init__(self):
        # preload local GPT-2
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.local_model = GPT2LMHeadModel.from_pretrained("gpt2").to("cpu")
        self.local_model.eval()

    def predict(self, prompt: str, max_length: int = 256) -> str:
        # If USE_LOCAL_ONLY, skip remote entirely
        if USE_LOCAL_ONLY:
            return self._run_local(prompt, max_length)

        # else try remote
        try:
            url     = f"{BASE_URL}/inference/{COMPLETION_MODEL}"
            headers = {"Authorization": f"Bearer {API_KEY}"}
            payload = {"inputs": prompt, "parameters": {"max_new_tokens": max_length}}
            resp = requests.post(url, json=payload, headers=headers, timeout=10)
            resp.raise_for_status()
            return resp.json().get("output", "").strip()
        except Exception:
            return self._run_local(prompt, max_length)

    def _run_local(self, prompt: str, max_length: int) -> str:
        # Tokenize + truncate
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding="max_length",
        )
        outputs = self.local_model.generate(
            input_ids      = inputs.input_ids,
            attention_mask = inputs.attention_mask,
            max_new_tokens = max_length,
            pad_token_id   = self.tokenizer.pad_token_id,
            do_sample      = False,
        )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def predict_summary(self, text: str, max_length: int = 150) -> str:
        prompt = f"Summarize the following text:\n{text}\n\nSummary:"
        return self.predict(prompt, max_length)
