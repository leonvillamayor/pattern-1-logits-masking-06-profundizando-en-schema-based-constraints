from transformers import LogitsProcessor

class SchemaConstrainedLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer, schema_validator, allowed_prefix_fn):
        self.tokenizer = tokenizer
        self.schema = schema_validator       # p.ej. instancia de jsonschema.Draft7Validator
        self.allowed_prefix_fn = allowed_prefix_fn  # callable: str -> bool

    def __call__(self, input_ids, scores):
        # scores: tensor (batch, vocab_size) con logits en cada paso
        for token_id in range(scores.shape[-1]):
            token_str = self.tokenizer.decode([token_id])
            if not self.allowed_prefix_fn(token_str):
                scores[:, token_id] = -float("inf")
        return scores