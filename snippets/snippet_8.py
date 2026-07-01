"""
Episodio 6 — Pattern 1: Logits Masking
Backtracking inteligente y manejo de dead-ends estructurales.

Comparamos dos estrategias de resampleo cuando el muestreo token-a-token
cae en un callejón sin salida (dead-end) bajo un schema:

  A) Backtracking ingenuo (Ep. 5):  re-muestrea SOLO el último token.
  B) Backtracking schema-aware:     mantiene un automaton de estados;
     cuando detecta dead-end, salta al ÚLTIMO PUNTO DE DECISIÓN
     (token más reciente con >1 continuación válida) y solo entonces
     re-muestrea desde la máscara de ese estado.

Ejecutable sin GPU: usamos logits sintéticos + muestreo categorico.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence


# ---------------------------------------------------------------------------
# 1. Vocabulario y schema mínimo
# ---------------------------------------------------------------------------
# Un "JSON-like" tiny grammar:
#   object  := '{' (pair (',' pair)*)? '}'
#   pair    := STRING ':' VALUE
#   VALUE   := STRING | NUMBER
#
# Estados del pushdown-automaton (schema states):
#   S0  -> espera '{'
#   S1  -> espera STRING (key)
#   S2  -> espera ':'
#   S3  -> espera VALUE (STRING o NUMBER)
#   S4  -> espera ',' o '}'
#   S_ACC  -> aceptación

STATES = ("S0", "S1", "S2", "S3", "S4", "S_ACC")

# Transiciones válidas por estado (qué tokens son legales AHORA).
LEGAL: dict[str, frozenset[str]] = {
    "S0":   frozenset({"{", "WS"}),
    "S1":   frozenset({"STR", "WS"}),
    "S2":   frozenset({":", "WS"}),
    "S3":   frozenset({"STR", "NUM", "WS"}),
    "S4":   frozenset({",", "}", "WS"}),
    "S_ACC": frozenset(),
}

# A dónde avanza el estado dado (estado_actual, token) -> estado_siguiente.
STEP: dict[tuple[str, str], str] = {
    ("S0", "{"):  "S1",
    ("S1", "STR"): "S2",
    ("S2", ":"):  "S3",
    ("S3", "STR"): "S4",
    ("S3", "NUM"): "S4",
    ("S4", ","):  "S1",
    ("S4", "}"):  "S_ACC",
}

# ¿Este estado admite múltiples caminos hacia aceptación?
# (usado para identificar "puntos de decisión" en backtrack inteligente).
BRANCHING: frozenset[str] = frozenset({"S4"})  # en S4 hay ',' o '}'


# ---------------------------------------------------------------------------
# 2. Muestreo con logits masking
# ---------------------------------------------------------------------------
def softmax(logits: Sequence[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    z = sum(exps)
    return [e / z for e in exps]


def sample_from_mask(
    logits: Sequence[float],
    mask: Sequence[bool],
    rng: random.Random,
) -> int:
    """Muestreo categórico respetando una máscara (True = permitido)."""
    if not any(mask):
        raise ValueError("Máscara vacía: no hay token válido (dead-end).")
    masked = [l if m else -1e9 for l, m in zip(logits, mask)]
    probs = softmax(masked)
    return rng.choices(range(len(probs)), weights=probs, k=1)[0]


# ---------------------------------------------------------------------------
# 3. Vocabulario y logits sintéticos
# ---------------------------------------------------------------------------
# Vocab fijo: cada id representa un "tipo" de token estructural.
VOCAB: list[str] = ["{", "}", ",", ":", "STR", "NUM", "WS", "X_BAD"]
VOCAB_INDEX = {t: i for i, t in enumerate(VOCAB)}


def make_step_fn(rng: random.Random) -> Callable[[str], int]:
    """Devuelve una función que produce logits para el estado dado.

    Para hacer el ejemplo reproducible, los logits son ruido gaussiano
    con un sesgo leve hacia el token correcto (si lo hay) para que el
    muestreo 'normalmente' avance, pero falle en algunas semillas.
    """
    def step(state: str) -> list[float]:
        legal_ids = {VOCAB_INDEX[t] for t in LEGAL[state]}
        # Sesgo: +1.0 sobre tokens legales, ruido en todos.
        return [
            (rng.gauss(0.0, 1.0) + (1.0 if i in legal_ids else -2.0))
            for i in range(len(VOCAB))
        ]

    return step


# ---------------------------------------------------------------------------
# 4. Backtracking ingenuo vs schema-aware
# ---------------------------------------------------------------------------
@dataclass
class Trace:
    """Historial de muestreo: cada paso guarda estado, token, índice en vocab."""
    states: list[str] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)
    accept_path: list[bool] = field(default_factory=list)

    def decision_points(self) -> list[int]:
        """Índices en el trace que son puntos de decisión (branching > 1)."""
        return [i for i, s in enumerate(self.states) if s in BRANCHING]


def naive_backtrack(
    initial_state: str,
    accept_state: str,
    step_fn: Callable[[str], list[float]],
    rng: random.Random,
    max_resamples: int = 50,
) -> Trace:
    """Estrategia A (Ep. 5): re-muestrea siempre el ÚLTIMO token."""
    trace = Trace(states=[initial_state])
    while trace.states[-1] != accept_state:
        state = trace.states[-1]
        logits = step_fn(state)
        mask = [t in LEGAL[state] for t in VOCAB]

        if not trace.tokens:
            tok_id = sample_from_mask(logits, mask, rng)
            trace.tokens.append(tok_id)
        else:
            # Resamplea el último token repetidamente.
            for _ in range(max_resamples):
                tok_id = sample_from_mask(logits, mask, rng)
                trace.tokens[-1] = tok_id
                nxt = STEP.get((state, VOCAB[tok_id]))
                if nxt is not None:  # avance válido
                    break
            else:
                # True dead-end: el estado actual no tiene salida.
                # Naive: descarta el último token y reintenta desde el anterior.
                if len(trace.tokens) <= 1:
                    raise RuntimeError("No se puede recuperar (Ep.5 naive).")
                trace.tokens.pop()
                continue

        nxt = STEP.get((state, VOCAB[trace.tokens[-1]]))
        if nxt is None:
            # Whitespace se ignora: no avanza estado.
            if VOCAB[trace.tokens[-1]] == "WS":
                trace.accept_path.append(True)
                continue
            # Token legal en estado pero sin transición: dead-end local.
            if len(trace.tokens) <= 1:
                raise RuntimeError("Dead-end sin historia (Ep.5 naive).")
            trace.tokens.pop()
            continue

        trace.accept_path.append(True)
        trace.states.append(nxt)

    return trace


def schema_aware_backtrack(
    initial_state: str,
    accept_state: str,
    step_fn: Callable[[str], list[float]],
    rng: random.Random,
    max_resamples: int = 50,
) -> Trace:
    """Estrategia B (Ep. 6): salta al ÚLTIMO decision point con >1 salida válida."""
    trace = Trace(states=[initial_state])

    def advance_one() -> bool:
        """Muestrea y avanza un paso. False si dead-end irrecuperable."""
        state = trace.states[-1]
        logits = step_fn(state)
        mask = [t in LEGAL[state] for t in VOCAB]

        # Whitespace: consume sin avanzar estado.
        ws_id = VOCAB_INDEX["WS"]
        if mask[ws_id] and rng.random() < 0.2:
            trace.tokens.append(ws_id)
            trace.accept_path.append(True)
            return True

        for _ in range(max_resamples):
            tok_id = sample_from_mask(logits, mask, rng)
            trace.tokens.append(tok_id)
            nxt = STEP.get((state, VOCAB[tok_id]))
            if nxt is not None:
                trace.states.append(nxt)
                trace.accept_path.append(True)
                return True
            # Si WS fue muestreado y no es el transitorio, se ignora silenciosamente.
            if VOCAB[tok_id] == "WS":
                continue
            # Token NO válido estructuralmente: descarta y re-muestrea.
            trace.tokens.pop()
        return False  # dead-end en este estado

    while trace.states[-1] != accept_state:
        ok = advance_one()
        if ok:
            continue
        # Dead-end estructural: salta al ÚLTIMO decision point.
        decisions = trace.decision_points()
        if not decisions:
            raise RuntimeError("Sin decision points: schema insatisfaceble.")
        jump_to = decisions[-1]
        # Trunca tokens/estados hasta ese punto y re-muestrea desde allí.
        trace.tokens = trace.tokens[: jump_to + 1]
        trace.states = trace.states[: jump_to + 1]
        trace.accept_path = trace.accept_path[: jump_to + 1]
        # Avanza un paso (que ahora re-elige desde la máscara de S4).
        if not advance_one():
            raise RuntimeError("Dead-end tras saltar a decision point.")

    return trace


# ---------------------------------------------------------------------------
# 5. Demo comparativa
# ---------------------------------------------------------------------------
def run_demo(seed: int = 7) -> None:
    rng = random.Random(seed)
    print(f"\n=== seed={seed} ===")
    print("Vocab:", VOCAB)

    # --- Estrategia A ---
    rng_a = random.Random(seed)
    try:
        trace_a = naive_backtrack("S0", "S_ACC", make_step_fn(rng_a), rng_a)
        n_resample_a = sum(
            1 for i, t in enumerate(trace_a.tokens)
            if i > 0 and t == trace_a.tokens[i - 1]
        )
        print(f"[NAIVE ]     tokens generados: {len(trace_a.tokens)}")
        print(f"[NAIVE ]     estados visitados: {' -> '.join(trace_a.states)}")
    except RuntimeError as e:
        print(f"[NAIVE ]     FALLÓ: {e}")

    # --- Estrategia B ---
    rng_b = random.Random(seed)
    try:
        trace_b = schema_aware_backtrack(
            "S0", "S_ACC", make_step_fn(rng_b), rng_b
        )
        print(f"[SCHEMA]     tokens generados: {len(trace_b.tokens)}")
        print(f"[SCHEMA]     estados visitados: {' -> '.join(trace_b.states)}")
        dps = trace_b.decision_points()
        print(f"[SCHEMA]     decision points explotados: {len(dps)}")
    except RuntimeError as e:
        print(f"[SCHEMA]     FALLÓ: {e}")


if __name__ == "__main__":
    for s in (1, 7, 42, 123):
        run_demo(s)