"""The exact prompt used for every reported run (API models and the looped model).

The template was checked byte-for-byte against the `prompt` field of all 3000 saved API
responses and against the rendered sample prompt recorded for the looped-model runs.
"""

# Note: the table lists א=1, ב=2, ט=9, י=10 explicitly; ג..ח (values 3..8) are hidden behind "…".
PROMPT_TEMPLATE = (
    "What is the gematria of {letters}? Use standard Hebrew gematria (mispar hechrechi): "
    "\u05d0=1, \u05d1=2, \u2026 \u05d8=9, \u05d9=10, \u05db=20, \u2026 \u05e6=90, "
    "\u05e7=100, \u05e8=200, \u05e9=300, \u05ea=400. Final letter forms are not used. "
    "Your entire response must be a single integer (the final total) and nothing else. "
    "Do not show any calculation, addition, intermediate numbers, steps, reasoning, words, or symbols."
)


def make_prompt(letters: str) -> str:
    """Single user message sent to the model."""
    return PROMPT_TEMPLATE.format(letters=letters)
