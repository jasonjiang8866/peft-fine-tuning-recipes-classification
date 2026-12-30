"""Bounded RunPod API access. Account credentials never enter the Pod."""
from http.client import IncompleteRead, RemoteDisconnected
import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

if __package__:  # MiniMind imports this provider as a package.
    from .account_budget import amount, comparison, read_account, read_legacy
else:  # Qwen also runs controller.py directly.
    from account_budget import amount, comparison, read_account, read_legacy

API = "https://api.runpod.io/v2"
REPOSITORY = "jasonjiang8866/peft-fine-tuning-recipes-classification"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request(url, *, token, method="GET", body=None, limit=8_000_000):
    req = urllib.request.Request(url, method=method,
        headers={"Authorization": "Bearer " + token, "Content-Type": "application/json",
                 "User-Agent": "muon-bench-actions/0.1"},
        data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.build_opener(NoRedirect).open(req, timeout=30) as response:
            declared_size = response.headers.get("Content-Length")
            data = response.read(limit + 1)
        if len(data) > limit:
            raise RuntimeError("Response exceeds limit")
        if declared_size is not None and len(data) != int(declared_size):
            raise RuntimeError("Incomplete remote response")
        return json.loads(data) if data else None
    except urllib.error.HTTPError as exc:
        # Only fixed diagnostic categories leave this handler, never provider text.
        raw = exc.read(16000).decode(errors="replace").lower()
        categories = [label for word, label in (
            ("capacity", "capacity"), ("stock", "capacity"), ("disk", "disk"),
            ("cpu", "cpu"), ("vcpu", "vcpu"), ("image", "image"),
            ("global", "global-volume"), ("mount", "mount"), ("port", "port"),
            ("entrypoint", "entrypoint"), ("command", "command"), ("argument", "argument"),
            ("not supported", "unsupported"), ("minimum", "minimum"), ("maximum", "maximum"),
            ("unavailable", "unavailable"), ("not found", "not-found")) if word in raw]
        raise RuntimeError(f"Remote HTTP {exc.code}; categories={','.join(sorted(set(categories))) or 'unclassified'}") from None
    except (urllib.error.URLError, TimeoutError, IncompleteRead, RemoteDisconnected,
            ConnectionResetError, json.JSONDecodeError):
        raise RuntimeError("Remote request timeout/unavailable; outcome may be unknown") from None


def finite(value, minimum=0):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value >= minimum


class Runpod:
    def __init__(self):
        self.key = os.environ.get("RUNPOD_API_KEY", "")
        if not self.key:
            raise RuntimeError("RUNPOD_API_KEY secret is missing")

    def call(self, path, method="GET", body=None):
        return request(API + path, token=self.key, method=method, body=body)

    def listing(self, path, key):
        items, seen = [], set()
        base = path
        while True:
            response = self.call(path)
            if not isinstance(response.get(key), list):
                raise RuntimeError("Invalid inventory")
            items.extend(response[key])
            page = response.get("pagination", {})
            if page.get("hasNextPage") is False:
                return items
            cursor = page.get("nextCursor")
            if not isinstance(cursor, str) or not cursor or cursor in seen:
                raise RuntimeError("Incomplete inventory")
            seen.add(cursor)
            path = base + "?" + urllib.parse.urlencode({"cursor": cursor})


def require_unmounted(inventory, pod):
    """Cleanup has only the inventory. A different row for this ID is a conflict."""
    if sum(row.get("id") == pod["id"] for row in inventory) != 1:
        raise RuntimeError("Ambiguous Pod ownership")
    if pod.get("mounts") not in ({}, []):
        raise RuntimeError("Cannot verify absence of persistent mounts")


def identity():
    if os.environ.get("GITHUB_REPOSITORY") != REPOSITORY:
        raise RuntimeError("Unexpected Actions repository")
    run, attempt = os.environ.get("GITHUB_RUN_ID", ""), os.environ.get("GITHUB_RUN_ATTEMPT", "")
    if not run.isdigit() or not attempt.isdigit():
        raise RuntimeError("Invalid Actions identity")
    return run + "-" + attempt


def budget(api, reserve=1, *, horizon_minutes=60):
    """Reject disputed snapshots before any paid request. No fallback or second REST read."""
    if not finite(reserve, .01):
        raise ValueError("Invalid budget reserve")
    if type(horizon_minutes) is not int or not 1 <= horizon_minutes <= 300:
        raise ValueError("Invalid budget horizon")
    minutes = max(60, horizon_minutes)
    now = datetime.now(timezone.utc)
    current = read_account(api.call, now)
    balance, spend, charged = current
    required = amount(reserve)
    # Multiply both sides by 60 to avoid rounding a fractional number of hours.
    if balance < required or (charged + required) * 60 + spend * minutes > 500 * 60:
        raise RuntimeError("Insufficient experiment reserve or $500 monthly budget headroom")
    legacy, _ = read_legacy(request, api.key, now)
    if not all(comparison(current, legacy).values()):
        raise RuntimeError("RunPod account snapshots disagree. Allocation blocked.")
    if datetime.now(timezone.utc).date() != now.date():
        raise RuntimeError("UTC billing date changed during budget check")
    return {"reserve_usd": reserve, "monthly_budget_usd": 500, "balance_sufficient": True,
            "month_headroom_sufficient": True, "month_basis": "UTC", "checked_utc": now.isoformat(),
            "projection_minutes": minutes, "comparison_passed": True,
            "scope": "reported charges; billing may lag; storage/request fees additional"}
