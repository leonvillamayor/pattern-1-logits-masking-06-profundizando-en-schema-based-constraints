def __call__(self, input_ids, scores):
    decoded = self.tokenizer.decode(input_ids[0, -self.context_window:])
    allowed = self._brand_vocab(decoded)          # dict[str, list[int]]
    mask = self._vocab_to_mask(allowed, scores.shape[-1])
    scores[~mask] = -float("inf")
    return scores