# Third-party and reused material

- `scanner.py`: unmodified copy of `scan_ai_patterns.py` from the `ai-writing-detector`
  skill (https://github.com/Un-9oon/AI-Skills).
- `antislop_core.json`: from `sam-paech/antislop-sampler` (MIT). Only its multi-word
  phrases are highlighted; its single words include character names and ordinary words.
- Classifier weights (downloaded on first use, not stored here):
  `desklib/ai-text-detector-v1.01` (model card tag: MIT). The model class in
  `classifier.py` follows the usage code on that model card.
