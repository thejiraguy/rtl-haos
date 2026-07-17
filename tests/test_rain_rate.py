"""Tests for derived rain-rate (precipitation_intensity) support.

Covers:
  - RainRateTracker math, windowing, reset handling (utils.py)
  - Wiring + unit selection through rtl_loop (rtl_manager.py)
  - state_class assignment for precipitation_intensity (mqtt_handler.py)
"""
import pytest

from utils import RainRateTracker


# ---------------------------------------------------------------------------
# RainRateTracker unit tests (deterministic: explicit window + timestamps)
# ---------------------------------------------------------------------------

WINDOW = 600  # 10 minutes, in seconds


def test_cold_start_returns_none():
    """First reading has no history, so no rate can be derived yet."""
    t = RainRateTracker(window_seconds=WINDOW)
    assert t.update("dev", "rain_in", 0.0, now=0) is None


def test_no_rate_until_window_filled():
    """Before the window has elapsed, we withhold a (spiky) partial estimate."""
    t = RainRateTracker(window_seconds=WINDOW)
    assert t.update("dev", "rain_in", 0.0, now=0) is None
    # 5 minutes in with a tip already fallen: still inside the window -> None.
    assert t.update("dev", "rain_in", 0.05, now=300) is None


def test_rate_over_full_window():
    """0.1 in accumulated across a full 10-min window == 0.6 in/h."""
    t = RainRateTracker(window_seconds=WINDOW)
    t.update("dev", "rain_in", 0.0, now=0)
    t.update("dev", "rain_in", 0.05, now=300)
    rate = t.update("dev", "rain_in", 0.1, now=600)
    assert rate == pytest.approx(0.6, abs=1e-6)


def test_flat_total_gives_zero_rate():
    """No new rain across the window -> 0, not None (entity should read 0)."""
    t = RainRateTracker(window_seconds=WINDOW)
    t.update("dev", "rain_in", 5.0, now=0)
    t.update("dev", "rain_in", 5.0, now=300)
    assert t.update("dev", "rain_in", 5.0, now=600) == 0.0


def test_single_tip_is_smoothed_not_spiked():
    """A lone 0.01 in tip reads as a modest rate, not the ~2 in/h a naive
    per-packet delta would produce."""
    t = RainRateTracker(window_seconds=WINDOW)
    t.update("dev", "rain_in", 0.0, now=0)
    # One tip lands right before the window closes.
    rate = t.update("dev", "rain_in", 0.01, now=600)
    # 0.01 in over 600 s -> 0.06 in/h. A naive 18 s delta would give ~2 in/h.
    assert rate == pytest.approx(0.06, abs=1e-6)
    assert rate < 0.1


def test_counter_reset_reseeds_without_spike():
    """A drop in the cumulative total (battery change) must not yield a huge
    negative/garbage rate; history re-seeds instead."""
    t = RainRateTracker(window_seconds=WINDOW)
    t.update("dev", "rain_in", 10.0, now=0)
    t.update("dev", "rain_in", 10.2, now=600)  # normal progress
    # Battery pulled: total resets to a small value.
    assert t.update("dev", "rain_in", 0.0, now=900) is None
    # After reseed, a fresh full window is required before rates resume.
    assert t.update("dev", "rain_in", 0.0, now=1200) is None
    assert t.update("dev", "rain_in", 0.1, now=1500) == pytest.approx(0.6, abs=1e-6)


def test_window_slides_dropping_old_rain():
    """Rain that happened before the trailing window no longer counts."""
    t = RainRateTracker(window_seconds=WINDOW)
    t.update("dev", "rain_in", 0.0, now=0)
    t.update("dev", "rain_in", 1.0, now=300)   # heavy burst early
    # Long after the burst, the total is flat; the burst has aged out.
    t.update("dev", "rain_in", 1.0, now=1200)
    assert t.update("dev", "rain_in", 1.0, now=1800) == 0.0


def test_unit_agnostic_mm():
    """Feeding millimetres yields mm/h with the same math."""
    t = RainRateTracker(window_seconds=WINDOW)
    t.update("dev", "rain_mm", 0.0, now=0)
    rate = t.update("dev", "rain_mm", 2.54, now=600)  # 0.1 in worth, in mm
    assert rate == pytest.approx(15.24, abs=1e-6)  # 2.54 mm / (1/6 h)


def test_devices_tracked_independently():
    """Two devices (or two fields) must not share accumulation state."""
    t = RainRateTracker(window_seconds=WINDOW)
    t.update("A", "rain_in", 0.0, now=0)
    t.update("B", "rain_in", 100.0, now=0)
    t.update("A", "rain_in", 0.1, now=600)
    # B is flat despite its large absolute total.
    assert t.update("B", "rain_in", 100.0, now=600) == 0.0


def test_non_numeric_and_bool_ignored():
    t = RainRateTracker(window_seconds=WINDOW)
    assert t.update("dev", "rain_in", None, now=0) is None
    assert t.update("dev", "rain_in", "0.1", now=0) is None
    assert t.update("dev", "rain_in", True, now=0) is None


def test_window_from_config(monkeypatch):
    """With no explicit override, the window comes from config (minutes)."""
    import config
    monkeypatch.setattr(config, "RAIN_RATE_WINDOW_MIN", 5, raising=False)
    t = RainRateTracker()
    assert t._window_seconds() == 300
    # Guards against nonsense values.
    monkeypatch.setattr(config, "RAIN_RATE_WINDOW_MIN", 0, raising=False)
    assert t._window_seconds() == 60


# ---------------------------------------------------------------------------
# Wiring / unit-selection through rtl_loop
# ---------------------------------------------------------------------------

def _run_one_line(mocker, line):
    """Drive rtl_loop over a single JSON line and return the mock processor."""
    from rtl_manager import rtl_loop

    mock_mqtt = mocker.Mock()
    mock_processor = mocker.Mock()

    mock_proc = mocker.Mock()
    mock_proc.stdout.readline.side_effect = [line, ""]
    mock_proc.poll.side_effect = [None, 1]
    mocker.patch("subprocess.Popen", return_value=mock_proc)
    mocker.patch("rtl_manager.time.sleep", side_effect=InterruptedError)

    try:
        rtl_loop({"name": "Test"}, mock_mqtt, mock_processor, "sys", "mod")
    except InterruptedError:
        pass
    return mock_processor


def _rate_dispatch(mock_processor, field):
    for call in mock_processor.dispatch_reading.call_args_list:
        if len(call.args) >= 3 and call.args[1] == field:
            return call.args[2]
    return None


def test_rtl_loop_emits_in_per_hour_for_rain_in(mocker):
    """rain_in source -> rain_rate_in_h entity (unit follows source)."""
    fake_rate = 0.42
    mocker.patch("rtl_manager._RAIN_TRACKER.update", return_value=fake_rate)

    mp = _run_one_line(
        mocker, '{"model": "Acurite-5n1", "id": "A1", "rain_in": 12.3}\n'
    )

    assert _rate_dispatch(mp, "rain_rate_in_h") == fake_rate
    assert _rate_dispatch(mp, "rain_rate_mm_h") is None


def test_rtl_loop_emits_mm_per_hour_for_rain_mm(mocker):
    """rain_mm source -> rain_rate_mm_h entity."""
    mocker.patch("rtl_manager._RAIN_TRACKER.update", return_value=1.5)

    mp = _run_one_line(
        mocker, '{"model": "Acurite-3n1", "id": "B2", "rain_mm": 100.0}\n'
    )

    assert _rate_dispatch(mp, "rain_rate_mm_h") == 1.5
    assert _rate_dispatch(mp, "rain_rate_in_h") is None


def test_rtl_loop_suppresses_rate_when_tracker_returns_none(mocker):
    """No rate entity is published during the cold-start window."""
    mocker.patch("rtl_manager._RAIN_TRACKER.update", return_value=None)

    mp = _run_one_line(
        mocker, '{"model": "Acurite-5n1", "id": "A1", "rain_in": 12.3}\n'
    )

    assert _rate_dispatch(mp, "rain_rate_in_h") is None
    # The raw cumulative total is still published as usual.
    assert _rate_dispatch(mp, "rain_in") == 12.3


# ---------------------------------------------------------------------------
# MQTT discovery: precipitation_intensity must get state_class measurement
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sensor_name, expected_unit",
    [
        ("rain_rate_in_h", "in/h"),
        ("rain_rate_mm_h", "mm/h"),
    ],
)
def test_precipitation_intensity_gets_measurement_state_class(
    monkeypatch, sensor_name, expected_unit
):
    """The derived rate entity needs state_class=measurement for HA statistics
    (device_class precipitation_intensity was previously missing one)."""
    import json
    import mqtt_handler
    from ._mqtt_test_helpers import DummyClient

    monkeypatch.setattr(mqtt_handler.mqtt, "Client", lambda *a, **k: DummyClient())
    monkeypatch.setattr(mqtt_handler.config, "ID_SUFFIX", "_T", raising=False)
    monkeypatch.setattr(mqtt_handler.config, "BRIDGE_NAME", "rtl-haos-bridge", raising=False)
    monkeypatch.setattr(mqtt_handler.config, "BRIDGE_ID", "42", raising=False)
    monkeypatch.setattr(mqtt_handler.config, "RTL_EXPIRE_AFTER", 60, raising=False)

    h = mqtt_handler.HomeNodeMQTT(version="vtest")

    h._publish_discovery(
        sensor_name=sensor_name,
        state_topic=f"home/rtl_devices/dev/{sensor_name}",
        unique_id=f"dev_{sensor_name}",
        device_name="Acurite-5n1 dev",
        device_model="Acurite-5n1",
    )

    prefix = f"homeassistant/sensor/dev_{sensor_name}_T/config"
    matches = [(t, p) for (t, p, _r) in h.client.published if t.startswith(prefix)]
    assert matches, f"Expected publish to {prefix}, got: {h.client.published}"
    payload = json.loads(matches[-1][1])

    assert payload["device_class"] == "precipitation_intensity"
    assert payload["state_class"] == "measurement"
    assert payload["unit_of_measurement"] == expected_unit
