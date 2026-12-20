import numpy as np
import pytest

pytest.importorskip("tensorflow")
pytest.importorskip("librosa")
sf = pytest.importorskip("soundfile")

from gurulearn import AudioRecognition  # noqa: E402


@pytest.fixture
def audio_dir(tmp_path):
    rng = np.random.default_rng(0)
    sr = 16000
    for cls, freq in [("low", 300), ("high", 2500)]:
        d = tmp_path / "data" / cls
        d.mkdir(parents=True)
        for i in range(5):
            t = np.arange(int(sr * rng.uniform(0.4, 0.8))) / sr
            sig = 0.5 * np.sin(2 * np.pi * freq * t) + 0.01 * rng.normal(size=t.size)
            sf.write(d / f"{i}.wav", sig.astype(np.float32), sr)
    return tmp_path


def test_train_and_predict(audio_dir):
    a = AudioRecognition()
    hist = a.audiotrain(audio_dir / "data", epochs=2, batch_size=4,
                        model_dir=audio_dir / "m", save_plots=False)
    assert isinstance(hist.test_accuracy, float)
    assert (audio_dir / "m" / "audio_metadata.json").exists()

    # Right after training, predict must not try to reload from another folder
    res = a.predict(audio_dir / "data" / "low" / "0.wav", model_dir=audio_dir / "nowhere")
    assert res.label in {"low", "high"}
    assert np.isclose(res.all_probabilities.sum(), 1.0, atol=1e-4)

    fresh = AudioRecognition()
    res2 = fresh.predict(audio_dir / "data" / "low" / "0.wav", model_dir=audio_dir / "m")
    assert res2.label == res.label


def test_no_leakage_between_train_and_test(audio_dir, monkeypatch):
    a = AudioRecognition()
    seen = {"aug": []}
    original = AudioRecognition._features_for_files

    def spy(self, files, labels, augment):
        if augment:
            seen["aug"].extend(files)
        else:
            seen["test"] = list(files)
        return original(self, files, labels, augment)

    monkeypatch.setattr(AudioRecognition, "_features_for_files", spy)
    a.audiotrain(audio_dir / "data", epochs=1, batch_size=4, model_dir=audio_dir / "m2",
                 save_plots=False)
    assert seen["test"] and not set(seen["test"]) & set(seen["aug"])
