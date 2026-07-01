def is_dead_end(self, input_ids: torch.Tensor) -> bool:
    state = self.parser.advance(self.tokenizer.decode(input_ids[0]))
    return not self.parser.can_complete(state, max_lookahead=4)