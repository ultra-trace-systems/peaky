"""A dropped connection during one file's assignment: wait for the server, re-run the file once.

A batch assigns its files one after another (or across a process pool), each through its own
`assign.run`, which opens a fresh client (io_mascope.connect). The SDK retries a failed request a
few times over ~15 s and then raises; a network outage longer than that (a wireless link that
drops for a minute, a DHCP renewal) used to end the whole batch at whatever file it had reached.

`run_file_with_one_retry(fn, label, log)` calls `fn()` -- one file's assignment, which builds every
per-file input afresh on each call -- and, when it raises a TRANSIENT NETWORK error
(`is_transient_network_error`), waits until the server answers a TCP connect again
(`wait_for_server`, up to $PEAKY_NET_WAIT_S seconds, default 1800), puts back the per-sample module
state the first attempt may have left (`reset`, io_mascope.sample_state_restorer) and calls `fn()`
exactly once more, as a run without the retry would (the stage guards skip a failed stage again).
A second failure that reaches it propagates; a server that never came back re-raises the original
error. Files are independent, so a file re-run from scratch is the file a run without the outage
would have produced. $PEAKY_NET_WAIT_S=0 turns the retry off (the old behaviour).

The probe is a DNS lookup plus a TCP connect to the server's host and port: no HTTP request is
made and no credential is sent. With no server URL known, or under a replay (which reads no
server), there is nothing to wait for and the wait returns at once.

Nothing here is imported at module level beyond the standard library: the classifier imports the
SDK / requests / urllib3 exception types lazily and tolerates their absence.
"""
from __future__ import annotations

import errno
import os
import socket
import threading
import time

__version__ = "0.2.0"  # 0.2.0: reset hook before the second attempt; the second attempt runs outside the scope
#                         (stage guards as without the retry); the chain walk stops at an API answer and honours
#                         __suppress_context__; the probe goes to the configured proxy

#: the environment switch: the longest wait for the server, in seconds; 0 disables the retry
ENV_WAIT = "PEAKY_NET_WAIT_S"
DEFAULT_WAIT_S = 1800.0
#: the probe's poll interval: starts at the first, grows by the factor, capped at the last
POLL_FIRST_S = 10.0
POLL_FACTOR = 1.5
POLL_MAX_S = 60.0
#: the probe's own connect timeout
PROBE_TIMEOUT_S = 5.0
#: how deep the __cause__ / __context__ chain is walked
CHAIN_DEPTH = 8
#: HTTP statuses a gateway or proxy answers while the server behind it is unreachable
GATEWAY_STATUS = frozenset({502, 503, 504, 521, 522, 523, 524})
#: OSError errnos that mean "the network or the host is not reachable right now"
_NET_ERRNOS = frozenset(e for e in (getattr(errno, n, None) for n in (
    "ECONNREFUSED", "ECONNRESET", "ECONNABORTED", "ENETUNREACH", "ENETDOWN", "ENETRESET",
    "EHOSTUNREACH", "EHOSTDOWN", "ETIMEDOUT", "EPIPE")) if e is not None)


def _types(module: str, names: tuple) -> tuple:
    """The named exception classes of `module` that exist (an absent module or name is skipped)."""
    try:
        import importlib
        mod = importlib.import_module(module)
    except Exception:                            # noqa: BLE001 -- an optional dependency
        return ()
    return tuple(t for t in (getattr(mod, n, None) for n in names) if isinstance(t, type))


def _one_transient(exc: BaseException) -> bool:
    """Whether `exc` itself (not its causes) is a transient network failure."""
    if not isinstance(exc, Exception):
        return False                             # KeyboardInterrupt, SystemExit, a replay miss: never
    if getattr(exc, "replayed", False):
        return False                             # a recorded failure a replay serves: it would come back the same
    sdk_conn = _types("mascope_sdk.exceptions", ("MascopeConnectionError",))
    if sdk_conn and isinstance(exc, sdk_conn):
        return True                              # includes MascopeTimeoutError
    sdk_api = _types("mascope_sdk.exceptions", ("MascopeAPIError",))
    sdk_server = _types("mascope_sdk.exceptions", ("ServerError",))
    if sdk_server and isinstance(exc, sdk_server):
        return getattr(exc, "status_code", None) in GATEWAY_STATUS
    if sdk_api and isinstance(exc, sdk_api):
        return False                             # 401 / 403 / 404 / 422 / other API answers: the server spoke
    req = _types("requests.exceptions", ("ConnectionError", "Timeout"))
    if req and isinstance(exc, req):
        return True
    ul3 = _types("urllib3.exceptions", ("NewConnectionError", "MaxRetryError", "NameResolutionError",
                                         "TimeoutError", "ProtocolError"))
    if ul3 and isinstance(exc, ul3):
        return True
    if isinstance(exc, (socket.gaierror, socket.timeout, ConnectionError)):
        return True                              # socket.timeout is TimeoutError; ConnectionError: refused / reset / ...
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in _NET_ERRNOS:
        return True
    return False


def _definite_answer(exc: BaseException) -> bool:
    """Whether `exc` is an answer the server gave (an SDK API error that is not a gateway status):
    the chain walk stops there, whatever it was raised while handling."""
    sdk_api = _types("mascope_sdk.exceptions", ("MascopeAPIError",))
    if not (sdk_api and isinstance(exc, sdk_api)):
        return False
    sdk_server = _types("mascope_sdk.exceptions", ("ServerError",))
    return not (sdk_server and isinstance(exc, sdk_server)
                and getattr(exc, "status_code", None) in GATEWAY_STATUS)


def is_transient_network_error(exc: BaseException) -> bool:
    """True when `exc`, or an exception it was raised from (__cause__ / __context__, up to
    CHAIN_DEPTH links; a __context__ the raise suppressed (`from None`) is not read, and the walk
    stops at a definite API answer, `_definite_answer`), is a transient network failure: the SDK's connection / timeout error, a
    requests / urllib3 connection or timeout error, a DNS failure, a refused / reset / unreachable
    socket, or an SDK ServerError with a gateway status (GATEWAY_STATUS). Never for an exception
    that is not an `Exception` (KeyboardInterrupt, SystemExit, a replay miss), whatever it wraps."""
    if not isinstance(exc, Exception):
        return False
    seen: set = set()
    cur: BaseException | None = exc
    for _ in range(CHAIN_DEPTH):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        if _one_transient(cur):
            return True
        if _definite_answer(cur):
            return False                         # the server answered: what it was raised while handling is moot
        if cur.__cause__ is not None:
            cur = cur.__cause__
        else:
            cur = None if getattr(cur, "__suppress_context__", False) else cur.__context__
    return False


def max_wait_s(environ=None) -> float:
    """$PEAKY_NET_WAIT_S as seconds (DEFAULT_WAIT_S when unset or unreadable; never negative)."""
    env = os.environ if environ is None else environ
    raw = str(env.get(ENV_WAIT) or "").strip()
    if not raw:
        return DEFAULT_WAIT_S
    try:
        v = float(raw)
    except ValueError:
        return DEFAULT_WAIT_S
    return max(0.0, v) if v == v else DEFAULT_WAIT_S


def retry_enabled(environ=None) -> bool:
    """False when $PEAKY_NET_WAIT_S is 0: a network error ends the run, as before the retry."""
    return max_wait_s(environ) > 0


def _host_port(url: str):
    """(host, port) of a server URL; None when it names no host."""
    from urllib.parse import urlsplit
    s = urlsplit(url if "://" in url else "https://" + url)
    if not s.hostname:
        return None
    try:
        port = s.port
    except ValueError:
        port = None
    return s.hostname, port or (80 if s.scheme == "http" else 443)


def _probe_target(url: str):
    """(host, port) the probe connects to for a server URL: the proxy requests would go through for
    it when one is configured ($HTTPS_PROXY / $HTTP_PROXY / $ALL_PROXY, not bypassed by $NO_PROXY),
    else the server's own; None when the URL names no host."""
    hp = _host_port(url)
    if hp is None:
        return None
    try:
        import urllib.request as _UR
        from urllib.parse import urlsplit
        scheme = urlsplit(url if "://" in url else "https://" + url).scheme or "https"
        proxies = _UR.getproxies()
        proxy = proxies.get(scheme) or proxies.get("all")
        if proxy and not _UR.proxy_bypass(hp[0]):
            php = _host_port(proxy)
            if php is not None:
                return php
    except Exception:                            # noqa: BLE001 -- an unreadable proxy setting: probe the server
        pass
    return hp


def probe(host: str, port: int, timeout: float = PROBE_TIMEOUT_S) -> bool:
    """A DNS lookup and a TCP connect to (host, port), closed at once: True when it connects.
    No byte is sent."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _replaying() -> bool:
    try:
        from peaky.io import replay as _RP
        return _RP.replaying()
    except Exception:                            # noqa: BLE001
        return bool((os.environ.get("PEAKY_REPLAY_DIR") or "").strip())


def wait_for_server(url: str | None = None, max_wait_s: float | None = None, log=print, *,
                    _sleep=time.sleep, _clock=time.monotonic, _probe=None) -> bool:
    """Poll the server (`url`, default $MASCOPE_URL) until a TCP connect succeeds or `max_wait_s`
    (default $PEAKY_NET_WAIT_S) has passed: True when it is reachable, False when it never came
    back. The interval starts at POLL_FIRST_S and grows to POLL_MAX_S. With no URL, or under a
    replay, True at once without probing (nothing to wait for). Through a configured proxy the
    proxy is probed (`_probe_target`). Logs the host only."""
    if url is None:
        url = os.environ.get("MASCOPE_URL")
    if not url or _replaying():
        return True
    hp = _probe_target(str(url))
    if hp is None:
        return True
    host, port = hp
    limit = globals()["max_wait_s"]() if max_wait_s is None else max(0.0, float(max_wait_s))
    check = _probe or probe
    t0 = _clock()
    if check(host, port):
        log(f"[netwait] {host} is reachable")
        return True
    log(f"[netwait] {host} is not reachable; probing every {POLL_FIRST_S:g}-{POLL_MAX_S:g} s "
        f"for up to {limit:g} s")
    step = POLL_FIRST_S
    while True:
        left = limit - (_clock() - t0)
        if left <= 0:
            log(f"[netwait] {host} did not come back within {limit:g} s")
            return False
        _sleep(min(step, left))
        step = min(step * POLL_FACTOR, POLL_MAX_S)
        if check(host, port):
            log(f"[netwait] {host} is reachable again after {_clock() - t0:.0f} s")
            return True


def _short(exc: BaseException, n: int = 160) -> str:
    msg = " ".join(str(exc).split())
    return msg if len(msg) <= n else msg[:n - 3] + "..."


#: per thread: how many run_file_with_one_retry calls are running fn() on this thread
_SCOPE = threading.local()


def in_retry_scope() -> bool:
    """True while `run_file_with_one_retry` runs its `fn` on this thread: the file is re-run on a
    transient network error, so a stage guard inside it lets such an error through
    (`propagates`) instead of carrying on without the stage."""
    return getattr(_SCOPE, "depth", 0) > 0


def propagates(exc: BaseException) -> bool:
    """Whether a stage guard that catches `Exception` (assign._safe, a pass-3 family) must re-raise
    `exc`: a transient network error inside a file the batch will re-run (`in_retry_scope`). Outside
    a retry scope (a single-sample run, retry off) the guard keeps its old behaviour."""
    return in_retry_scope() and is_transient_network_error(exc)


def _scoped(fn):
    _SCOPE.depth = getattr(_SCOPE, "depth", 0) + 1
    try:
        return fn()
    finally:
        _SCOPE.depth -= 1


def run_file_with_one_retry(fn, label: str, log=print, *, environ=None, reset=None, _wait=None):
    """`fn()`; when it raises a transient network error (`is_transient_network_error`) and the
    retry is on ($PEAKY_NET_WAIT_S > 0): wait for the server (`wait_for_server`) and call `fn()`
    exactly once more, returning its result. A second failure of any kind propagates; a server that
    never came back re-raises the ORIGINAL error. Any other exception (and every BaseException that
    is not an Exception) propagates at once. `fn` must build all its per-file inputs afresh;
    `reset()`, when given, is called after the wait and before the second attempt, to put back
    module state the first attempt may have left (io_mascope.sample_state_restorer).
    While the FIRST attempt runs (retry on), `in_retry_scope()` is True on this thread, so the stage
    guards inside assign.run let a transient network error reach this function (`propagates`). The
    second attempt runs outside the scope: it is the file as a run without the retry runs it, so a
    guarded stage that fails on the network again is skipped and logged as before, and an unguarded
    failure ends the run as before."""
    limit = max_wait_s(environ)
    if limit <= 0:
        return fn()                              # retry off: no scope, the stage guards behave as before
    try:
        return _scoped(fn)
    except Exception as exc:                     # noqa: BLE001 -- classified below; others re-raised
        if not is_transient_network_error(exc):
            raise
        log(f"[assign_batch] network error on {label}: {type(exc).__name__}: {_short(exc)}; waiting for "
            f"the server (up to {limit:g} s), then re-running the file once")
        back = (_wait or wait_for_server)(max_wait_s=limit, log=log)
        if not back:
            raise
    if reset is not None:
        reset()
    log(f"[assign_batch] re-running {label} after the network error")
    return fn()
