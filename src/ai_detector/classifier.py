"""Local AI-text classifier (desklib/ai-text-detector-v1.01)."""

from typing import List

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

MODEL_ID = "desklib/ai-text-detector-v1.01"
# Pinned so a changed upstream repository cannot silently change the scores.
MODEL_REVISION = "5fdea97"
MAX_TOKENS = 768


class _DetectorNet(nn.Module):
    """DeBERTa encoder, mean pooling and one logit, as on the model card."""

    def __init__(self, config):
        super().__init__()
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        hidden = self.model(input_ids, attention_mask=attention_mask)[0]
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return self.classifier(pooled)


class AIClassifier:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        config = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        self.net = _DetectorNet(config)
        weights = hf_hub_download(MODEL_ID, "model.safetensors", revision=MODEL_REVISION)
        # strict=True: a silently half-loaded model would give random scores.
        self.net.load_state_dict(load_file(weights), strict=True)
        self.net.float().to(self.device).eval()

    def score(self, texts: List[str], batch_size: int = 8) -> List[float]:
        """Return one score in [0, 1] per text; higher means more AI-like."""
        scores: List[float] = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[i:i + batch_size], padding=True, truncation=True,
                max_length=MAX_TOKENS, return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                logits = self.net(batch["input_ids"], batch["attention_mask"])
            scores.extend(torch.sigmoid(logits).view(-1).tolist())
        return scores
