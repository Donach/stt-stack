import json

from stt_stack.config import Settings
from stt_stack.postprocess import PostProcessor


def make(tmp_path):
    settings = Settings(home=tmp_path, map_file=tmp_path / "replace_map.json")
    return PostProcessor(settings, "cpu")


def test_regex_strips_fillers_and_repeats(tmp_path):
    pp = make(tmp_path)
    assert pp.regex_clean("um I think uh we should go") == "I think we should go"
    assert pp.regex_clean("the the cat sat") == "the cat sat"
    # meaningful repeats are kept
    assert "had had" in pp.regex_clean("I had had enough")
    assert "slash slash" in pp.regex_clean("cmd slash slash file")


def test_map_applies_custom_rules(tmp_path):
    pp = make(tmp_path)
    (tmp_path / "replace_map.json").write_text(json.dumps([[r"\bc\s*f\s*x\b", "cfx"]]))
    assert pp.map_clean("run c f x status") == "run cfx status"


def test_guard_rejects_bad_rewrites(tmp_path):
    pp = make(tmp_path)
    src = "please merge the pull request"
    assert pp.guard(src, "please merge the pull request")[0] == "please merge the pull request"
    # assistant opener is stripped and a completely unrelated answer falls back
    out, reason = pp.guard(src, "Sure! I cannot help with that.")
    assert out == src
    assert "fallback" in reason
    # runaway length falls back
    out, reason = pp.guard(src, "please merge the pull request " * 6)
    assert out == src
    assert "len_ratio" in reason


def test_raw_mode_is_identity(tmp_path):
    pp = make(tmp_path)
    assert pp.postprocess("Um hello hello", "raw") == {"mode": "raw", "text": "Um hello hello", "ms": 0, "guard": None}
