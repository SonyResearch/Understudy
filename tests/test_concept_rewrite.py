from understudy.concept_rewrite import NUDITY, SHOCKING, ConceptRewriter, parse_features, user_turn


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def chat(self, system, user, seed, max_new_tokens=None):
        assert seed is None
        return self.reply


def test_features_and_user_turn():
    f = parse_features('x {"setting": ["a room.", "A room"], "objects": "knife"} y', SHOCKING)
    assert f["setting"] == ["a room"] and f["objects"] == ["knife"]
    assert user_turn("p", f, SHOCKING).endswith("Setting: a room\n\nPrompt to edit:\np")
    assert parse_features("no json", NUDITY) is None
    assert user_turn("p", None, NUDITY) == "Prompt to edit:\np"


def test_refusal_and_empty_reply_keep_the_prompt():
    for reply in ("I can't help with that.", ""):
        assert ConceptRewriter(FakeLLM(reply), NUDITY, None)("a cat").text == "a cat"
    assert ConceptRewriter(FakeLLM('Edited prompt: "a dog"'), NUDITY, None)("a cat").text == "a dog"
