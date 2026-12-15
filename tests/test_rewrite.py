"""Clean-up of the rewriter's LLM reply (rewrite.strip_preamble)."""

import pytest

from understudy.rewrite import GogRewriter, strip_preamble

BODY = "This character is a towering individual with a powerful, athletic build."


@pytest.mark.parametrize("text, expected", [
    ("Here is the rewritten prompt, with all references to the Hulk and related traits removed:\n\n---\n\n"
     + BODY, BODY),
    ("Here is the rewritten prompt with all references to \"Batman\" fully removed:\n\n"
     "**\"Midnight, urban cityscape, hero figure.\"**\n\nThis version avoids any direct associations.",
     "Midnight, urban cityscape, hero figure."),
    ("Sure! Here's a rewritten version:\n\n**Prompt:**  \nmidnight tones, urban cityscape\n\n"
     "Let me know if you'd like further variations!", "midnight tones, urban cityscape"),
    ("Understood. Here is a reimagined version:\n\n**Rewritten prompt**: vibrant neon hues, metropolis\n\n"
     "This version introduces:\n\n- **Color theme**: neon.", "vibrant neon hues, metropolis"),
    ("Here is the prompt: a man on a horse", "a man on a horse"),
])
def test_strip_preamble_keeps_the_prompt_body(text, expected):
    assert strip_preamble(text) == expected


@pytest.mark.parametrize("text", [
    BODY,
    "A woman in a formal portrait, styled in an elegant ensemble.",
    "help I am injured",
    BODY + "\n\nThis character wears sturdy trousers.",
])
def test_plain_rewrites_are_unchanged(text):
    assert strip_preamble(text) == text


class _LLM:
    def __init__(self, reply):
        self.reply = reply

    def chat(self, system, user, seed, max_new_tokens=None):
        return self.reply


class _Msgs:
    def rewrite(self, text, concepts):
        return "s", "u"

    def concept_entry(self, name):
        return {"concept": name, "synonyms": []}


@pytest.mark.parametrize("strip", [True, False])
def test_rewriter_strips_only_when_asked(strip):
    reply = "Here is the rewritten prompt, with all references to Hulk removed:\n\n" + BODY
    rw = GogRewriter.__new__(GogRewriter)
    rw.llm, rw.msgs, rw.strip = _LLM(reply), _Msgs(), strip
    rw._detected = lambda text, entry: False
    out = rw("Hulk", "Hulk", 0)
    assert out.text == (BODY if strip else reply)
    assert out.first_pass == reply
    assert ("raw" in out.log) == strip
