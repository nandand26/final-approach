"""OpenSky network failures: short connect timeout, clear error note, a log line.

Offline. requests.get / requests.post are replaced, so nothing reaches OpenSky.
"""

from __future__ import annotations

import json
import logging

import pytest
import requests

from src.mcp_servers import opensky_mcp as osky


@pytest.fixture(autouse=True)
def _clean_token_cache(monkeypatch):
    """Each test starts with no cached token and no OpenSky env vars."""
    for name in ("OPENSKY_CLIENT_ID", "OPENSKY_CLIENT_SECRET", "OPENSKY_USERNAME", "OPENSKY_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(osky._oauth_cache, "token", None)
    monkeypatch.setitem(osky._oauth_cache, "expires_at", 0.0)


def _raise(exc):
    def fake(*args, **kwargs):
        raise exc
    return fake


def test_connect_timeout_on_data_call_is_unreachable(monkeypatch, caplog):
    monkeypatch.setattr(osky.requests, "get", _raise(requests.ConnectTimeout("connect timed out")))
    with caplog.at_level(logging.WARNING, logger=osky.__name__):
        out = json.loads(osky.get_live_aircraft_telemetry(icao24="484fdf"))
    assert out["ok"] is False
    assert out["reason"] == "unreachable"
    assert "could not be reached" in out["error"]
    assert "unreachable" in caplog.text


def test_connect_timeout_on_token_call_is_unreachable(monkeypatch):
    monkeypatch.setenv("OPENSKY_CLIENT_ID", "test-client")
    monkeypatch.setenv("OPENSKY_CLIENT_SECRET", "test-secret")
    monkeypatch.setattr(osky.requests, "post", _raise(requests.ConnectTimeout("connect timed out")))
    monkeypatch.setattr(osky.requests, "get", _raise(AssertionError("data call must not run")))
    out = json.loads(osky.get_live_aircraft_telemetry(icao24="484fdf"))
    assert out["reason"] == "unreachable"


def test_connection_error_is_unreachable(monkeypatch):
    monkeypatch.setattr(osky.requests, "get", _raise(requests.ConnectionError("refused")))
    out = json.loads(osky.get_aircraft_trajectory_track(icao24="484fdf"))
    assert out["reason"] == "unreachable"


def test_read_timeout_is_slow_not_unreachable(monkeypatch, caplog):
    monkeypatch.setattr(osky.requests, "get", _raise(requests.ReadTimeout("read timed out")))
    with caplog.at_level(logging.WARNING, logger=osky.__name__):
        out = json.loads(osky.get_airport_arrivals(airport="EGLL"))
    assert out["reason"] == "read_timeout"
    assert "no reply" in out["error"]
    assert "read_timeout" in caplog.text


def test_both_calls_use_short_connect_timeout(monkeypatch):
    seen = {}

    class TokenResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"access_token": "t", "expires_in": 1800}

    class DataResponse:
        status_code = 200
        content = b'{"time": 1, "states": null}'

        def raise_for_status(self):
            pass

        def json(self):
            return {"time": 1, "states": None}

    def fake_post(*args, timeout=None, **kwargs):
        seen["post"] = timeout
        return TokenResponse()

    def fake_get(*args, timeout=None, **kwargs):
        seen["get"] = timeout
        return DataResponse()

    monkeypatch.setenv("OPENSKY_CLIENT_ID", "test-client")
    monkeypatch.setenv("OPENSKY_CLIENT_SECRET", "test-secret")
    monkeypatch.setattr(osky.requests, "post", fake_post)
    monkeypatch.setattr(osky.requests, "get", fake_get)
    out = json.loads(osky.get_live_aircraft_telemetry(icao24="484fdf"))
    assert out["ok"] is True
    assert out["data"]["states"] == []
    assert seen == {"post": (3.0, 10.0), "get": (3.0, 10.0)}
