def fast_prefix_check(self, input_ids, candidate_id):
    new_ids = input_ids[0].tolist() + [candidate_id]
    partial = self.tokenizer.decode(new_ids, skip_special_tokens=True)
    return self.allowed_prefix_fn(partial)