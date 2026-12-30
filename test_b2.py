"""Offline integration checks. Run with uv run --python 3.13 --with numpy python test_b2.py."""

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

import b2_medical_kg_colab as b


class FakeGenerator:
    calls = 0

    def __init__(self, size):
        assert size in b.MODELS

    def call(self, prompt, limit):
        FakeGenerator.calls += 1
        raw = (
            '{"facts":[]}'
            if limit == 1536
            else '{"answer":"yes","conflict":true,"citations":[]}'
        )
        assert 'support":' not in prompt and "case_id" not in prompt
        return {"raw": raw, "prompt_tokens": 3, "generated_tokens": 2}


class Encoder:
    def half(self):
        return self

    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 2))


def test_pipeline():
    cases = [json.loads(line) for line in b.DATA.read_text().splitlines()]
    b.self_test(cases)
    pilot = b.select(cases, True)
    modules = {
        k: MagicMock(__version__="mock")
        for k in ("torch", "sentence_transformers", "bitsandbytes", "transformers")
    }
    modules["torch"].cuda.get_device_name.return_value = "mock"
    modules["sentence_transformers"].SentenceTransformer.return_value = Encoder()
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.dict(sys.modules, modules),
        patch.object(b, "Generator", FakeGenerator),
        patch("builtins.print"),
    ):
        args = SimpleNamespace(models=["4B", "8B"], pilot=True, out=Path(tmp), k=5)
        FakeGenerator.calls = 0
        b.run(args, pilot)
        assert FakeGenerator.calls == 48
        folder = args.out / "pilot" / "4B"
        summary = json.loads((folder / "summary.json").read_text())["all"]
        assert summary["total_tokens"]["C-A"]["ci95"] == [5, 5]
        assert summary["accuracy"]["B-A"]["ci95"] == [0, 0]
        assert summary["stale_advice"]["n"] == 1
        assert summary["stale_advice"]["A"]["mean"] == 1
        b.run(args, pilot)
        assert FakeGenerator.calls == 48
        (folder / "T000_C.json").unlink()
        b.run(args, pilot)
        assert FakeGenerator.calls == 50
        args.k = 3
        try:
            b.run(args, pilot)
        except SystemExit as e:
            assert "Incompatible" in str(e)
        else:
            raise AssertionError("mixed configurations")
    rows = {
        (c["case_id"], arm): {"metrics": b.evaluate(c, {"answer": "yes"}, [])}
        for c in cases
        for arm in "ABC"
    }
    result = b.summarize(cases, rows)
    assert result["all"]["accuracy"]["clusters"] == 90
    assert result["temporal"]["stale_advice"]["n"] == 24
    assert (
        result["pubmed"]["accuracy"]["A"]["ci95"][0]
        < 1 / 3
        < result["pubmed"]["accuracy"]["A"]["ci95"][1]
    )
    assert result["all"]["accuracy"]["C-A"]["ci95"] == [0, 0]


if __name__ == "__main__":
    test_pipeline()
    print(
        "PASS: simulated two-model pilot, resume, configuration guard and paired bootstrap"
    )
