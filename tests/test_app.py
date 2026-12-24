"""Calculator, generation stats and demo app logic. These run without a GPU."""
import pytest
import torch

from calculator import solve
from gpt2_cuda import GPT2, GPT2Config


@pytest.mark.parametrize("text, answer", [
    ("23 * 47 =", "1081"),
    ("What is 23 x 47?", "1081"),
    ("what is 12 plus 30", "42"),
    ("(2 + 3) * 4 - 1", "19"),
    ("2^10 + 1", "1025"),
    ("0.1 + 0.2", "0.3"),
    ("1 - 1.05", "-0.05"),
    ("1,200 ÷ 5", "240"),
    ("10 / 3", "≈ 3.333333333"),
    ("5 / 0", "undefined (division by zero)"),
])
def test_calculator(text, answer):
    assert solve(text)[1] == answer


@pytest.mark.parametrize("text", [
    "", "The quick brown fox", "GPT-2", "2 + 3y", "sqrt(16) + 2", "5 + x", "20% of 50 + 3",
    "5 + 3 and 2 * 4", "9 ** 9 ** 9", "__import__('os').system('ls')", "(" * 500 + "1 + 1",
])
def test_calculator_declines(text):
    assert solve(text) is None


@pytest.fixture
def tiny_model():
    model = GPT2(GPT2Config(vocab_size=50257, n_positions=1024, n_embd=32, n_layer=2, n_head=2))
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.2)
    return model.eval().requires_grad_(False)


@pytest.mark.parametrize("new_tokens", [1, 8])
def test_generate_with_stats_matches_generate(tiny_model, new_tokens):
    ids = torch.randint(0, 50257, (2, 5))
    out, stats = tiny_model.generate_with_stats(ids, new_tokens)
    assert torch.equal(out, tiny_model.generate(ids, new_tokens))
    assert stats["prefill_ms"] > 0
    assert stats["total_ms"] >= stats["prefill_ms"]
    assert stats["tokens_per_s"] == pytest.approx(2 * new_tokens / stats["total_ms"] * 1e3)
    assert (stats["decode_ms_per_token"] == 0) == (new_tokens == 1)


class FakeTokenizer:
    def __call__(self, text, return_tensors=None):
        return type("Enc", (), {"input_ids": torch.tensor([[ord(c) for c in text]])})

    def decode(self, tokens, skip_special_tokens=False):
        return " ".join(map(str, tokens))


@pytest.fixture
def app(monkeypatch, tiny_model):
    pytest.importorskip("gradio")
    import app
    monkeypatch.setattr(app, "get_tokenizer", FakeTokenizer)
    monkeypatch.setattr(app, "get_model", lambda device: tiny_model)
    return app


def test_app_single_mode(app):
    output, rows, _ = app.run("23 * 47 =", app.CPU, 6)
    assert output == "23 * 47 = 1081"
    assert [r[0] for r in rows] == [app.CPU] and len(rows[0]) == len(app.HEADERS)


def test_app_shows_gpt2_text_without_arithmetic(app):
    output, _, _ = app.run("hello", app.CPU, 6)
    assert len(output.split()) == 6  # FakeTokenizer prints one id per token


def test_app_compare(app, monkeypatch):
    # Stand in for the GPU modes so the comparison logic is covered everywhere.
    monkeypatch.setattr(app, "available_modes", lambda: [app.COMPARE])
    monkeypatch.setattr(app, "RUNS", {app.WITH: ("cpu", "torch"), app.WITHOUT: ("cpu", "torch")})
    _, rows, note = app.run("hello", app.COMPARE, 4)
    assert [r[0] for r in rows] == [app.WITHOUT, app.WITH]
    assert rows[0][-1] == "1.00×"
    assert "identical" in note


def test_app_rejects_bad_input(app):
    import gradio as gr
    for prompt in ["", "   ", "a" * 1020]:
        with pytest.raises(gr.Error):
            app.run(prompt, app.CPU, 8)


def test_app_rejects_unavailable_mode(app, monkeypatch):
    import gradio as gr
    monkeypatch.setattr(app, "available_modes", lambda: [app.CPU])
    with pytest.raises(gr.Error, match="not available"):
        app.run("hello", app.WITH, 4)


def test_saved_benchmarks(app):
    rows = app.saved_benchmarks()
    assert len(rows) == 6
    assert rows[0] == [1, 32, 164.0, 318.0, "1.94×"]  # matches the README


def test_space_files_are_complete(tmp_path):
    pytest.importorskip("huggingface_hub")
    from deploy.deploy_space import stage
    names = {str(p.relative_to(tmp_path)) for p in stage(tmp_path)}
    assert {"README.md", "requirements.txt", "app.py", "calculator.py", "gpt2_cuda/model.py",
            "benchmarks/results/e2e.csv", "benchmarks/results/e2e_tokens_per_s.png"} <= names


def test_app_builds(app):
    assert app.build_app() is not None
