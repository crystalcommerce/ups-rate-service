"""A FedEx 4xx comes back from /fedex/rates as that same 4xx; 5xx stays a 500."""
import importlib
import logging

import pytest
import requests
from fastapi.testclient import TestClient

import services.fedex_service as fedex_service_mod
from core.exceptions import FedexAPIError
from core.security import require_api_key
from main import app

ADDRESS = "123 Secret Street"
PAYLOAD = {"requestedShipment": {"requestedPackageLineItems": [{"weight": {"value": 2, "units": "LB"}}],
                                 "recipient": {"address": {"streetLines": [ADDRESS]}}}}


class _Resp:
  def __init__(self, status, body=None, text="", bad_json=False):
    self.status_code = status
    self._body = body
    self.text = text
    self._bad = bad_json

  def json(self):
    if self._bad:
      raise requests.exceptions.JSONDecodeError("bad", "", 0)
    return self._body


class _Auth:
  _access_token = "x"

  def get_token(self):
    return "x"


@pytest.fixture
def svc(monkeypatch):
  monkeypatch.setattr(fedex_service_mod.time, "sleep", lambda s: None)
  s = fedex_service_mod.FedexService()
  s.auth = _Auth()
  return s


@pytest.fixture
def post(monkeypatch):
  state = {"calls": 0, "queue": []}

  def fake(*a, **kw):
    state["calls"] += 1
    q = state["queue"]
    return q.pop(0) if len(q) > 1 else q[0]

  monkeypatch.setattr(fedex_service_mod.requests, "post", fake)
  return state


def _err(status):
  return _Resp(status, {"errors": [{"code": "POSTAL.CODE.INVALID", "message": f"bad {ADDRESS}"}]},
               text=f"raw {ADDRESS}")


def test_400_raises_fedex_error_without_retry(svc, post):
  post["queue"] = [_err(400)]
  with pytest.raises(FedexAPIError) as ei:
    svc.get_rates(PAYLOAD)
  assert ei.value.status_code == 400
  assert ei.value.errors[0]["code"] == "POSTAL.CODE.INVALID"
  assert post["calls"] == 1
  assert not isinstance(ei.value, ValueError)


def test_5xx_retries_then_generic_error(svc, post):
  post["queue"] = [_Resp(503, {})]
  with pytest.raises(Exception) as ei:
    svc.get_rates(PAYLOAD)
  assert not isinstance(ei.value, FedexAPIError)
  assert post["calls"] == 3


def test_401_retries_then_generic_error(svc, post):
  post["queue"] = [_Resp(401, {})]
  with pytest.raises(Exception) as ei:
    svc.get_rates(PAYLOAD)
  assert not isinstance(ei.value, FedexAPIError)
  assert post["calls"] == 3
  assert svc.auth._access_token is None


def test_401_then_success(svc, post):
  post["queue"] = [_Resp(401, {}), _Resp(200, {"ok": 1})]
  assert svc.get_rates(PAYLOAD) == {"ok": 1}
  assert post["calls"] == 2


def test_non_json_4xx_body_still_raises_with_status(svc, post):
  post["queue"] = [_Resp(422, bad_json=True, text="<html>")]
  with pytest.raises(FedexAPIError) as ei:
    svc.get_rates(PAYLOAD)
  assert ei.value.status_code == 422 and ei.value.errors == []
  assert post["calls"] == 1


# Route level: how core2-api calls it, through the real app.
@pytest.fixture
def client(monkeypatch, svc):
  r = importlib.import_module("routers.fedex_router")
  monkeypatch.setattr(r, "service", svc)
  app.dependency_overrides[require_api_key] = lambda: True
  yield TestClient(app)
  app.dependency_overrides.clear()


@pytest.mark.parametrize("status", [400, 422])
def test_route_passes_4xx_through(client, post, status):
  post["queue"] = [_err(status)]
  r = client.post("/fedex/rates", json=PAYLOAD)
  assert r.status_code == status
  body = r.json()
  assert body["errors"][0]["code"] == "POSTAL.CODE.INVALID"
  assert "timestamp" in body
  assert body["error"] != "VALIDATION_ERROR"


def test_route_non_json_4xx(client, post):
  post["queue"] = [_Resp(400, bad_json=True, text="nope")]
  assert client.post("/fedex/rates", json=PAYLOAD).status_code == 400


def test_route_5xx_is_500(client, post):
  post["queue"] = [_Resp(500, {})]
  r = client.post("/fedex/rates", json=PAYLOAD)
  assert r.status_code == 500
  assert r.json()["detail"]["error"] == "INTERNAL_ERROR"


def test_4xx_logs_carry_no_response_text_or_payload(client, post, caplog):
  post["queue"] = [_err(400)]
  with caplog.at_level(logging.DEBUG):
    client.post("/fedex/rates", json=PAYLOAD)
  assert any(rec.levelno == logging.WARNING and "FedEx refused" in rec.getMessage() for rec in caplog.records)
  assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
  assert ADDRESS not in caplog.text
