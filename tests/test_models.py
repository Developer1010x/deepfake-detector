"""The shipped models must load and be the thing that actually answers.

Every entry point degrades to a much weaker fixed-weight combiner when a model
cannot be loaded, so a broken artifact looks like a working tool. Skipped where
the heavy dependencies are absent, unless REQUIRE_MODELS=1 (set in CI).
"""

import importlib.util
import os
from pathlib import Path

import pytest

from deepfake_detector import pipeline

ROOT = Path(__file__).resolve().parent.parent
HEAVY = ("sklearn", "joblib", "torch", "torchvision", "cv2", "flask")
MISSING = [m for m in HEAVY if importlib.util.find_spec(m) is None]

if MISSING and os.environ.get("REQUIRE_MODELS") != "1":
    pytest.skip(f"not installed: {MISSING}", allow_module_level=True)


@pytest.mark.parametrize("loader, path", [
    (pipeline.load_model, pipeline.MODEL_PATH),
    (pipeline.load_audio_model, pipeline.AUDIO_MODEL_PATH),
    (pipeline.load_text_model, pipeline.TEXT_MODEL_PATH),
])
def test_shipped_model_loads(loader, path, monkeypatch):
    monkeypatch.delenv("DEEPFAKE_OFFLINE", raising=False)
    loader.cache_clear()
    assert loader() is not None, pipeline.load_error(path)


def test_audio_and_text_answers_come_from_the_learned_model():
    audio = pipeline.analyze_audio_path(ROOT / "samples/demo/pseudo-fake-voice.wav")
    text = pipeline.analyze_text((ROOT / "samples/demo/pseudo-ai.txt").read_text())
    assert audio["decision_source"] == "learned", audio["model_error"]
    assert text["decision_source"] == "learned", text["model_error"]


def test_cli_text_reports_a_broken_model(monkeypatch, capsys):
    from deepfake_detector import cli

    monkeypatch.setattr(pipeline, "load_text_model", lambda: None)
    monkeypatch.setitem(pipeline._LOAD_ERRORS, str(pipeline.TEXT_MODEL_PATH), "boom")
    assert cli.analyze_text(ROOT / "samples/demo/pseudo-ai.txt") == 0
    assert "boom" in capsys.readouterr().err


def test_web_app_defaults_to_loopback(monkeypatch):
    import runpy

    import flask

    seen = {}
    monkeypatch.delenv("HOST", raising=False)
    monkeypatch.delenv("FLASK_DEBUG", raising=False)
    monkeypatch.setattr(flask.Flask, "run", lambda self, **kw: seen.update(kw))
    runpy.run_module("deepfake_detector.web.app", run_name="__main__")
    assert seen["host"] == "127.0.0.1"
    assert seen["debug"] is False


def test_healthz_fails_when_a_model_is_broken(monkeypatch):
    from deepfake_detector.web import app

    client = app.app.test_client()
    assert client.get("/healthz").status_code == 200
    monkeypatch.setattr(pipeline, "load_text_model", lambda: None)
    r = client.get("/healthz")
    assert r.status_code == 503 and r.json["models"]["text"] is False


def test_gpu_requested_but_absent_is_an_error_not_a_silent_cpu_run(monkeypatch):
    import torch

    from deepfake_detector import device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("DEEPFAKE_DEVICE", "cuda")
    device.device.cache_clear()
    with pytest.raises(RuntimeError, match="NVIDIA"):
        device.device()
    device.device.cache_clear()


def test_face_model_matches_the_original_keras_network():
    import torch

    from deepfake_detector.image import face

    # 0.83108 is what the published Keras weights give for a mid-grey image.
    x = torch.full((1, 3, face.SIZE, face.SIZE), 0.5).to(next(face.load().parameters()).device)
    with torch.inference_mode():
        assert face.load()(x).item() == pytest.approx(0.83108, abs=1e-4)


def test_faces_are_found_where_there_are_faces():
    from PIL import Image

    from deepfake_detector.image import face

    found = face.analyze(Image.open(ROOT / "samples/fake/portrait.jpeg"))
    assert len(found) == 1 and 0 <= found[0]["prob_forged"] <= 1
    assert face.analyze(Image.new("RGB", (300, 200))) == []
