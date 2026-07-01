"""
Pattern 1 · Logits Masking — Schema-based constraints
----------------------------------------------------
Subclase de `transformers.LogitsProcessor` que, en cada paso de
decodificación, restringe el vocabulario a un conjunto de tokens
permitidos por un schema.

Tres detalles mecánicos que muestra este ejemplo:
  1. Forma de `scores`: tensor (batch_size, vocab_size).
  2. Contrato de `__call__`: firma, in-place vs copia, y retorno.
  3. Momento en que el tokenizer "ve" el token candidato: el processor
     se ejecuta ANTES del sampler, sobre los logits del siguiente
     token; aquí planificamos los ids con el tokenizer y los usamos
     para construir la máscara.
"""

from __future__ import annotations

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
)


class SchemaLogitsProcessor(LogitsProcessor):
    """Masking guiado por un plan precomputado de token ids permitidos.

    Parameters
    ----------
    plan:
        Lista de conjuntos de token ids. El elemento ``plan[step]``
        contiene los ids legales en el paso de decodificación ``step``.
    eos_after_plan:
        Si es ``True``, una vez consumido el plan se enmascara todo
        menos el ``eos_token_id`` para que la generación termine.
    """

    def __init__(
        self,
        plan: list[set[int]],
        eos_token_id: int | None = None,
        eos_after_plan: bool = True,
    ) -> None:
        self.plan = plan
        self.eos_token_id = eos_token_id
        self.eos_after_plan = eos_after_plan
        self.step = 0

    def __call__(
        self,
        input_ids: torch.LongTensor,   # (batch, seq_len) — historial
        scores: torch.FloatTensor,     # (batch, vocab_size) — logits del próximo token
    ) -> torch.FloatTensor:
        # Detalle 2: el contrato es (input_ids, scores) -> scores.
        # Podemos mutar `scores` (es lo que hace HF internamente) o
        # devolver una copia; aquí mutamos y devolvemos el mismo tensor.
        batch_size, vocab_size = scores.shape
        if self.step < len(self.plan):
            allowed = self.plan[self.step]
            mask = torch.full_like(scores, float("-inf"))
            # Detalle 1: los logits son un tensor denso de tamaño vocab.
            # Sólo levantamos la máscara (a 0.0) en los ids permitidos.
            idx = torch.tensor(sorted(allowed), dtype=torch.long, device=scores.device)
            mask[:, idx] = 0.0
            scores = scores + mask
        elif self.eos_after_plan and self.eos_token_id is not None:
            # Después del plan, sólo dejamos emitir EOS para terminar.
            mask = torch.full_like(scores, float("-inf"))
            mask[:, self.eos_token_id] = 0.0
            scores = scores + mask

        self.step += 1
        return scores


# ----------------------------------------------------------------------
# Utilidades para construir un plan a partir de un schema "de juguete"
# ----------------------------------------------------------------------

def _ids(tokenizer, *texts: str) -> set[int]:
    """Convierte cada literal en el id de su primer token BPE.

    Para schemas reales conviene validar que cada literal sea un único
    token o aceptar varios y unionarlos.
    """
    return {tokenizer.encode(t, add_special_tokens=False)[0] for t in texts}


def build_plan(tokenizer, fields: list[tuple[str, str]]) -> list[set[int]]:
    """Plan simple tipo ``{"name": "Ada", "age": "30"}``."""
    plan: list[set[int]] = [_ids(tokenizer, "{")]

    for i, (name, value) in enumerate(fields):
        if i == 0:
            plan.append(_ids(tokenizer, f'"{name}"'))
            plan.append(_ids(tokenizer, ":"))
        else:
            plan.append(_ids(tokenizer, ","))
            plan.append(_ids(tokenizer, f'"{name}"'))
            plan.append(_ids(tokenizer, ":"))
        plan.append(_ids(tokenizer, f'"{value}"'))

    plan.append(_ids(tokenizer, "}"))
    return plan


# ----------------------------------------------------------------------
# Demo
# ----------------------------------------------------------------------

def main() -> None:
    model_id = "distilgpt2"  # pequeño, sin credenciales, descarga pública
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    fields = [("name", "Ada"), ("age", "30")]
    plan = build_plan(tokenizer, fields)

    processor = SchemaLogitsProcessor(
        plan=plan,
        eos_token_id=tokenizer.eos_token_id,
        eos_after_plan=True,
    )

    out = model.generate(
        tokenizer("Persona:", return_tensors="pt").input_ids,
        max_new_tokens=len(plan) + 1,
        do_sample=False,                       # greedy: con -inf sólo hay un candidato
        logits_processor=LogitsProcessorList([processor]),
    )
    print(tokenizer.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()