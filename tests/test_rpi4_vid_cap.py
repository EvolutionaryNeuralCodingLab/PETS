"""The Pi 4 recorder's --quality, run against stand-in modules. Nothing here touches real hardware."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

import eye_tracking_system_tools

SCRIPT = (Path(eye_tracking_system_tools.__file__).parent
          / "raspberry_pi" / "RPI4_vid_cap_stable.py")


class H264Encoder:
    """Takes and picks settings as picamera2 0.3.39 does: a bitrate only when no QP is given."""

    def __init__(self, bitrate=None, qp=None):
        self.bitrate, self.qp = bitrate, qp

    def start(self):
        if self.bitrate is None and self.qp is None:
            self.bitrate = 888888


class OldEncoder(H264Encoder):
    """picamera2 up to 0.3.9: no qp."""

    def __init__(self, bitrate=None):
        super().__init__(bitrate)


@pytest.fixture
def load(monkeypatch, tmp_path):
    opened = []

    class Camera:
        post_callback = None

        def __init__(self):
            opened.append(self)

        def create_video_configuration(self, **k):
            return k

        def configure(self, config):
            pass

        def start_recording(self, encoder, path):
            encoder.start()
            open(path, "wb").close()
            for i in range(3):
                self.post_callback(types.SimpleNamespace(
                    get_metadata=lambda i=i: {"SensorTimestamp": i * 16_000_000}))

        def stop_recording(self):
            pass

    def _load(encoder=H264Encoder):
        gpio = types.ModuleType("RPi.GPIO")
        gpio.BOARD, gpio.OUT, gpio.HIGH, gpio.LOW = 10, 0, 1, 0
        for f in ("setwarnings", "setmode", "setup", "output", "cleanup"):
            setattr(gpio, f, lambda *a, **k: None)
        rpi = types.ModuleType("RPi")
        rpi.GPIO = gpio
        cam = types.ModuleType("picamera2")
        cam.Picamera2, cam.Preview = Camera, None
        enc = types.ModuleType("picamera2.encoders")
        enc.H264Encoder = encoder
        for name, mod in {"RPi": rpi, "RPi.GPIO": gpio, "picamera2": cam,
                          "picamera2.encoders": enc}.items():
            monkeypatch.setitem(sys.modules, name, mod)
        monkeypatch.setattr("signal.signal", lambda *a: None)
        spec = importlib.util.spec_from_file_location("rpi4_under_test", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    monkeypatch.chdir(tmp_path)
    _load.opened = opened
    return _load


def record(module, quality):
    module.run_recording(60.0, "s", quality, 0.01, False, False, 8000, 200)
    folder = Path("RPiCameraVideos/s")
    assert {p.name for p in folder.iterdir()} == {"s.h264", "s_info.json", "s_timestamps.csv"}
    assert (folder / "s_timestamps.csv").read_text().split() == ["time_sec", "0.0", "0.016", "0.032"]
    return json.loads((folder / "s_info.json").read_text())


def test_quality_reaches_the_encoder(load):
    info = record(load(), 18)
    assert (info["quality"], info["encoder_qp"], info["encoder_bitrate"]) == (18, 18, None)
    assert info["encoder"] == "H264Encoder" and info["frames_recorded"] == 3


@pytest.mark.parametrize("encoder, quality, message", [
    (OldEncoder, 18, "cannot set --quality"),
    (H264Encoder, 0, "between 1"),
    (H264Encoder, 52, "between 1"),
])
def test_a_quality_it_cannot_set_stops_it(load, encoder, quality, message):
    with pytest.raises(SystemExit, match=message):
        record(load(encoder), quality)
    assert not load.opened and not Path("RPiCameraVideos").exists()
