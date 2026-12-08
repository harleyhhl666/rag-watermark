# simple_kgw.py
"""
Simplified KGW watermark for RAG+LLM pipeline.
Supports:
- Document-bound key (e.g., top-1 doc hash)
- Generation with logits bias (watermark)
- Detection with key input, z-score calculation
- Compatible with transformers generate API
- Configurable via JSON file
"""

import torch
import json
from transformers import LogitsProcessor, LogitsProcessorList

# ===========================
# Config
# ===========================

class SimpleKGWConfig:
    def __init__(self, config_file=None, **kwargs):
        """
        Load configuration from JSON file or kwargs.
        """
        if config_file:
            with open(config_file, "r", encoding="utf-8") as f:
                cfg_dict = json.load(f)
            kwargs.update(cfg_dict)

        # Set attributes
        self.gamma = kwargs.get("gamma", 0.3)
        self.delta = kwargs.get("delta", 2.5)
        self.z_threshold = kwargs.get("z_threshold", 3.0)
        self.prefix_length = kwargs.get("prefix_length", 1)
        self.f_scheme = kwargs.get("f_scheme", "time")
        self.window_scheme = kwargs.get("window_scheme", "left")
        self.vocab_size = kwargs.get("vocab_size", 50257)
        self.gen_kwargs = kwargs.get("gen_kwargs", {
            "max_new_tokens": 256,
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.9
        })

# ===========================
# Utility class
# ===========================

class SimpleKGWUtils:
    """
    Utilities for generating greenlist and scoring z-score.
    """

    def __init__(self, config: SimpleKGWConfig, device="cpu"):
        self.config = config
        self.device = device
        self.rng = torch.Generator(device=self.device)

    def _f(self, input_ids: torch.LongTensor):
        """Compute f(x) depending on f_scheme (simplified: only 'time')."""
        if self.config.f_scheme == "time":
            val = 1
            L = min(self.config.prefix_length, len(input_ids))
            for i in range(L):
                val *= int(input_ids[-1 - i])
            return val
        else:
            raise NotImplementedError(f"f_scheme={self.config.f_scheme} not implemented")

    def get_greenlist_ids(self, input_ids: torch.LongTensor, key: int):
        """Generate greenlist ids for given input_ids and key."""
        self.rng.manual_seed(key)
        greenlist_size = int(self.config.vocab_size * self.config.gamma)
        perm = torch.randperm(self.config.vocab_size, generator=self.rng, device=self.device)
        return perm[:greenlist_size].tolist()

    def score_sequence(self, input_ids: torch.LongTensor, key: int):
        """Compute z-score for text given input_ids and key"""
        num_tokens = len(input_ids) - self.config.prefix_length
        if num_tokens < 1:
            return 0.0, []

        green_token_count = 0
        flags = [-1] * self.config.prefix_length

        for idx in range(self.config.prefix_length, len(input_ids)):
            greenlist_ids = self.get_greenlist_ids(input_ids[:idx], key)
            curr_token = int(input_ids[idx])
            if curr_token in greenlist_ids:
                green_token_count += 1
                flags.append(1)
            else:
                flags.append(0)

        expected_count = num_tokens * self.config.gamma
        denom = (num_tokens * self.config.gamma * (1 - self.config.gamma)) ** 0.5
        z_score = (green_token_count - expected_count) / denom if denom > 0 else 0.0
        return z_score, flags

# ===========================
# Logits Processor
# ===========================

class SimpleKGWLogitsProcessor(LogitsProcessor):
    """Bias logits for greenlist tokens"""

    def __init__(self, config: SimpleKGWConfig, utils: SimpleKGWUtils, key: int):
        self.config = config
        self.utils = utils
        self.key = key

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size = input_ids.shape[0]
        for i in range(batch_size):
            greenlist_ids = self.utils.get_greenlist_ids(input_ids[i], self.key)
            scores[i, greenlist_ids] += self.config.delta
        return scores

# ===========================
# Core KGW Class
# ===========================

class SimpleKGW:
    """
    Top-level class for simplified KGW
    """

    def __init__(self, model, tokenizer, config: SimpleKGWConfig = None, config_file=None):
        """
        model: transformers causal LM
        tokenizer: transformers tokenizer
        config: SimpleKGWConfig instance
        config_file: path to JSON config
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or SimpleKGWConfig(config_file=config_file)
        self.device = model.device
        self.utils = SimpleKGWUtils(self.config, device=self.device)

    # -------------------
    # Generation
    # -------------------

    def generate_with_watermark(self, prompt: str, key: int):
        """Generate text with watermark using key"""
        processor = SimpleKGWLogitsProcessor(self.config, self.utils, key)
        logits_processor = LogitsProcessorList([processor])

        # encode prompt → 使用 model.device
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                logits_processor=logits_processor,
                **self.config.gen_kwargs
            )

        response = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
        return response

    # -------------------
    # Detection
    # -------------------

    def detect(self, text: str, key: int):
        """Detect watermark in text using key"""
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        input_ids = inputs["input_ids"][0]
        z_score, _ = self.utils.score_sequence(input_ids, key)
        return {"is_watermarked": z_score > self.config.z_threshold, "score": z_score}

    # -------------------
    # Key utility
    # -------------------

    def hash_key_from_doc(self, doc: str) -> int:
        """Convert document string to integer key"""
        return abs(hash(doc)) % (2**32)