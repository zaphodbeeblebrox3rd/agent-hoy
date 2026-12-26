# Attach to the Edge or Chrome window the user is sharing.
#
# A browser that is already open cannot be attached. It has to be started
# with a remote debugging port. Rollback: set BROWSER_CONTROL_ENABLED to
# False. The Control browser checkbox disappears and actions are not run.

import base64
import contextlib
import hashlib
import json
import os
import re
import socket
import struct
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from image_payload import MAX_ENCODED_BYTES, PreparedImage, prepare_encoded

BROWSER_CONTROL_ENABLED = True
# Rollback: set False to ignore choose. Other browser actions stay.
CHOOSE_ENABLED = True
DEBUG_PORT = 9222
PAGE_TEXT_CHARS = 20_000
WEBSOCKET_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_MAX_FRAME_BYTES = 96 * 1024 * 1024
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_BROWSER_SUFFIXES = (
    " - google chrome",
    " - microsoft edge",
    " — google chrome",
    " — microsoft edge",
    " – google chrome",
    " – microsoft edge",
)


class CdpError(Exception):
    """The local debugging connection failed."""


@dataclass
class PageView:
    attached: bool
    browser: str
    title: str
    url: str
    text: str
    status: str
    websocket_url: str
    relaunch_command: str
    prepared: PreparedImage | None = None
    image_too_large: bool = False


def browser_actions_allowed(browser_control: bool) -> bool:
    """Actions run only when the feature is on and the checkbox is checked."""
    return BROWSER_CONTROL_ENABLED and bool(browser_control)


def parse_choose(argument: str) -> tuple[str, str] | None:
    """Return the sentence anchor and the answer. None when the text is empty."""
    text = " ".join((argument or "").split()).strip()
    if not text:
        return None
    if "|" in text:
        anchor, answer = text.split("|", 1)
        anchor = " ".join(anchor.split()).strip()
        answer = " ".join(answer.split()).strip()
        if not anchor or not answer:
            return None
        return anchor, answer
    return "", text


def relaunch_command(exe: str, kind: str) -> str:
    """One command that starts this browser with a debugging port."""
    if exe:
        return f'"{exe}" --remote-debugging-port={DEBUG_PORT}'
    binary = "msedge" if kind == "edge" else "chrome"
    return f"{binary} --remote-debugging-port={DEBUG_PORT}"


def debugging_status(kind: str, command: str) -> str:
    name = "Edge" if kind == "edge" else "Chrome"
    return (
        f"{name} is open without a debugging port, so the full page is not available. "
        f"Close it and start it with: {command}"
    )


def strip_window_title(title: str) -> str:
    """Drop the browser and 'more pages' suffix from a window title."""
    import re

    cleaned = (title or "").strip()
    changed = True
    while changed and cleaned:
        changed = False
        folded = cleaned.casefold()
        for suffix in _BROWSER_SUFFIXES:
            if folded.endswith(suffix):
                cleaned = cleaned[: -len(suffix)].strip()
                changed = True
                break
    cleaned = re.sub(r"\s+and\s+\d+\s+more\s+pages?$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def titles_match(window_title: str, tab_title: str) -> bool:
    window = strip_window_title(window_title).casefold()
    tab = " ".join((tab_title or "").split()).casefold()
    if not window or not tab:
        return False
    if window == tab:
        return True
    if len(tab) >= 3 and (window.startswith(tab) or tab.startswith(window)):
        return True
    return False


def page_image_for_prompt(prepared: PreparedImage) -> tuple[PreparedImage | None, bool]:
    """Keep a full-page image only when it did not have to be shrunk."""
    if prepared.resized:
        return None, True
    return prepared, False


def look_at_browser(
    window_id: int | None,
    model: str,
    *,
    include_image: bool = True,
) -> PageView | None:
    """Read the shared Edge or Chrome tab. None when the window is not one of those."""
    if not window_id:
        return None
    title, exe = _window_identity(int(window_id))
    kind = browser_kind(exe, title)
    if not kind:
        return None

    command = relaunch_command(exe, kind)
    port = find_debugging_port(kind)
    if not port:
        return _unattached(kind, title, debugging_status(kind, command), command)

    try:
        targets = list_pages(port)
    except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
        print(f"Browser debugging port {port} did not answer: {exc}")
        return _unattached(kind, title, debugging_status(kind, command), command)

    target = match_tab(title, targets)
    if not target:
        name = "Edge" if kind == "edge" else "Chrome"
        status = f"No open {name} tab title matched this window."
        return _unattached(kind, title, status, command)

    websocket_url = target.get("webSocketDebuggerUrl") or ""
    if not websocket_url:
        return _unattached(kind, title, debugging_status(kind, command), command)

    try:
        text, url, png, shot_too_large = read_page(
            websocket_url,
            include_image=include_image,
        )
    except (CdpError, OSError, TimeoutError, ValueError) as exc:
        print(f"Could not read the browser page: {exc}")
        return _unattached(kind, title, f"Could not read the page ({exc}).", command)

    prepared = None
    too_large = shot_too_large
    if png and not too_large:
        try:
            if len(png) > MAX_ENCODED_BYTES:
                too_large = True
            else:
                prepared, too_large = page_image_for_prompt(prepare_encoded(png, model))
        except Exception as exc:
            print(f"Full-page image was not usable: {exc}")
            too_large = True
            prepared = None

    tab_title = target.get("title") or title
    note = [f"Attached {kind} tab {tab_title}."]
    if url:
        note.append(url)
    if text and len(text) >= PAGE_TEXT_CHARS:
        note.append("Page text was truncated.")
    if too_large:
        note.append("The full-page image was too large, so only the page text is included.")
    elif prepared is not None:
        note.append(f"Full page image {prepared.width}x{prepared.height}.")
    else:
        note.append("Full page text is included. No full-page image.")

    return PageView(
        attached=True,
        browser=kind,
        title=title,
        url=url,
        text=text,
        status=" ".join(note),
        websocket_url=websocket_url,
        relaunch_command=command,
        prepared=prepared,
        image_too_large=too_large,
    )


def run_actions(websocket_url: str, actions: list[tuple[str, str]]) -> str:
    """Run click, type, press, scroll, navigate, and choose on the attached tab."""
    if not BROWSER_CONTROL_ENABLED or not actions or not websocket_url:
        return ""
    notes = []
    entered = False
    skip_entries = False
    entry_verbs = ("choose", "type", "match", "move")
    # Verbs that can submit or confirm an answer. When nothing was entered they
    # must not run - a submit on a blank answer marks the question wrong.
    submit_verbs = ("advance", "click", "press")
    failures = ("not found", "refused", "choose is off", "not placed")
    for verb, argument in actions:
        if skip_entries and verb in entry_verbs + submit_verbs:
            continue
        try:
            session = _pooled_session(websocket_url)
            note = _run_one(session, verb, argument)
        except (CdpError, OSError, TimeoutError, ValueError) as exc:
            _drop_session(websocket_url)
            note = f"{verb} failed: {exc}"
        notes.append(note)
        if verb in entry_verbs:
            if note.casefold() in failures and not entered:
                # Nothing was entered - refuse to run a submit on a blank answer.
                notes.append("skipped remaining selections and submit after a failed one")
                skip_entries = True
            elif note.casefold() not in failures and not note.startswith(
                f"{verb} failed"
            ):
                entered = True
    return "; ".join(note for note in notes if note)


ENTRY_VERBS = ("choose", "type", "match", "move")
# Failed check attempts on one question before giving up and moving on.
ATTEMPT_LIMIT = 3


def entry_arguments(actions: list[tuple[str, str]]) -> list[str]:
    """The answer arguments a turn tried to enter, in order."""
    return [arg for verb, arg in actions if verb in ENTRY_VERBS and arg]


def question_key(page_text: str) -> str:
    """Stable id for the current question so retries are tracked per question."""
    head = " ".join((page_text or "").split())[:2000]
    match = re.search(
        r"item\s+(\d+)|question\s+(\d+)\s+of\s+\d+|(\d+)\s+of\s+\d+\s+total",
        head,
        re.IGNORECASE,
    )
    if match:
        return "q" + next(g for g in match.groups() if g)
    return head[:160]


def adjust_actions_for_feedback(
    feedback: str,
    actions: list[tuple[str, str]],
    last_choices: list[str],
    wrong_choices: list[str],
) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Rewrite the action list for the page's answer-feedback state.

    Returns (actions, last_choices, wrong_choices). wrong_choices holds the
    answers already marked incorrect on the CURRENT question - the caller
    keeps it keyed per question. On correct feedback the entry verbs are
    dropped and advance is ensured. On incorrect feedback the tried answers
    join wrong_choices and only the Return to Question click runs - entry
    verbs on a feedback page would hit the wrong DOM. After ATTEMPT_LIMIT
    failed checks the question is abandoned via the next control.
    """
    actions = list(actions)
    last_choices = list(last_choices)
    wrong_choices = list(wrong_choices)
    if not feedback and len(wrong_choices) >= ATTEMPT_LIMIT:
        return [("advance", "next")], last_choices, wrong_choices
    if feedback == "correct":
        # Honor the model's own forward action - it read the real button
        # labels. Fallback is the next control; a bare advance could re-press
        # "Check my work", which stays enabled on the feedback view. Never keep
        # a backward click - a misread state must not return to the question.
        forward = [
            a
            for a in actions
            if a[0] == "advance"
            or (
                a[0] == "click"
                and re.search(
                    r"next|continue|proceed|done|finish|submit|forward", a[1], re.IGNORECASE
                )
                and not re.search(
                    r"return|back|question|retry|prev", a[1], re.IGNORECASE
                )
            )
        ]
        return (forward or [("advance", "next")]), [], []
    if feedback == "incorrect":
        # Burning is only reliable for a single entry: a wrong verdict on one
        # chosen option spends it. For multi-blank answers the verdict does not
        # say which entry failed, and match/move ("a -> b") or anchored
        # ("sentence | answer") arguments are not spent choices at all.
        if len(last_choices) == 1:
            arg = last_choices[0]
            if arg and "->" not in arg and "|" not in arg and arg not in wrong_choices:
                wrong_choices.append(arg)
        # Prefer the model's own return-to-question click - it named the
        # button it actually saw. Inject the usual label only as a fallback.
        # Never keep forward clicks (Next/Submit): returning must not skip.
        back = [
            a
            for a in actions
            if a[0] == "click" and re.search(r"return|back|question|retry", a[1], re.IGNORECASE)
        ]
        return (back or [("click", "Return to Question")]), [], wrong_choices[-12:]
    return actions, last_choices, wrong_choices


def burned_choices(page_text: str) -> list[str]:
    """Option labels the page itself already marks incorrect."""
    found = []
    for match in re.finditer(
        r"(?:Radio|Checkbox)\s+\[[x ]\]\s+(.+?)\s*\(marked incorrect\)",
        page_text or "",
    ):
        label = " ".join(match.group(1).split())
        label = re.sub(r"\s*(in)?correct$", "", label).strip()
        if label and label not in found:
            found.append(label)
    return found


def wrong_choices_note(wrong_choices: list[str]) -> str:
    """Prompt text telling the model which answers already failed."""
    if not wrong_choices:
        return ""
    tried = "; ".join(wrong_choices[-8:])
    return (
        "These answers were already marked incorrect for this question - "
        f"choose a different one: {tried}."
    )


def feedback_state(page_text: str) -> str:
    """'correct', 'incorrect', or '' from the visible answer-feedback state.

    Connect shows 'Check my work mode' + 'Return to question' for BOTH results
    - the marker word beside the tried option is what differs. Never treat the
    return button alone as incorrect: that misreads a green check as a failure.
    """
    raw = page_text or ""
    # The synthesized "Question type:" header is our own summary, not page
    # content - a header word like "correct" must never read as a verdict.
    if raw.lower().startswith("question type"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else ""
    text = " ".join(raw.split())[:6000]
    if "(marked incorrect)" in text or re.search(
        r"answer (is|was) incorrect|that'?s incorrect|answer is not correct|"
        r"answer\s*[.:]?\s+incorrect|answer incorrect",
        text,
        re.IGNORECASE,
    ):
        return "incorrect"
    if "(marked correct)" in text or re.search(
        r"answer mode|answer (is|was) correct|that'?s correct|you'?re correct|"
        r"well done|great job",
        text,
        re.IGNORECASE,
    ):
        return "correct"
    # Standalone marker lines beside the tried option.
    lines = [line.strip().casefold() for line in raw.splitlines()]
    if "incorrect" in lines:
        return "incorrect"
    if "correct" in lines:
        return "correct"
    # On the review view ("Check my work mode"), the verdict can ride at the
    # end of an answer line - "Fill in the blank Edit Unavailable edema Correct".
    # Only trust a trailing marker when the review view is actually up, and let
    # any incorrect line win over correct ones in a mixed review.
    if "check my work mode" in text.casefold() or "return to question" in text.casefold():
        if any(line.endswith("incorrect") for line in lines) or re.search(
            r"\bincorrect\b[.!]", text, re.IGNORECASE
        ):
            return "incorrect"
        if any(line.endswith("correct") for line in lines) or re.search(
            r"\bcorrect\b[.!]", text, re.IGNORECASE
        ):
            return "correct"
    return ""


def browser_kind(exe: str, title: str) -> str | None:
    name = os.path.basename(exe or "").casefold()
    if name in ("msedge.exe", "msedge", "microsoft-edge"):
        return "edge"
    if name in ("chrome.exe", "chrome", "google-chrome", "google-chrome-stable"):
        return "chrome"
    folded = (title or "").casefold()
    if "microsoft edge" in folded:
        return "edge"
    if "google chrome" in folded:
        return "chrome"
    return None


def debuggable_browser_window_ids() -> list[int]:
    """Visible Edge/Chrome windows on a machine where that browser is debuggable."""
    if sys.platform != "win32":
        return []
    import ctypes
    from ctypes import wintypes

    ports = {kind: find_debugging_port(kind) for kind in ("edge", "chrome")}
    if not any(ports.values()):
        return []
    user32 = ctypes.windll.user32
    found: list[int] = []
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _collect(hwnd, _lparam):
        try:
            if user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
                kind = browser_kind(_windows_exe(hwnd), _windows_title(hwnd))
                if kind and ports.get(kind):
                    found.append(int(hwnd))
        except Exception:
            pass
        return True

    user32.EnumWindows(enum_proc(_collect), 0)
    return found


def find_debugging_port(kind: str) -> int | None:
    """Port from DevToolsActivePort, or 9222 when that browser is already listening."""
    candidates = []
    from_file = _port_from_file(kind)
    if from_file:
        candidates.append(from_file)
    if DEBUG_PORT not in candidates:
        candidates.append(DEBUG_PORT)
    for port in candidates:
        if _port_is_browser(port, kind):
            return port
    return None


def list_pages(port: int) -> list[dict]:
    payload = _json_get(f"http://127.0.0.1:{port}/json/list", timeout=1.5)
    if not isinstance(payload, list):
        return []
    pages = []
    for target in payload:
        if not isinstance(target, dict) or target.get("type") != "page":
            continue
        url = str(target.get("url") or "")
        if url.startswith("devtools://"):
            continue
        pages.append(target)
    return pages


def match_tab(window_title: str, targets: list[dict]) -> dict | None:
    matches = [target for target in targets if titles_match(window_title, str(target.get("title") or ""))]
    if not matches:
        return None
    exact = strip_window_title(window_title).casefold()

    def rank(target: dict) -> tuple[int, int]:
        title = " ".join(str(target.get("title") or "").split()).casefold()
        exact_score = 0 if title == exact else 1
        return exact_score, -len(title)

    matches.sort(key=rank)
    return matches[0]


def read_page(
    websocket_url: str,
    *,
    include_image: bool = True,
) -> tuple[str, str, bytes | None, bool]:
    """Return page text, url, png bytes, and whether the screenshot was too large."""
    expression = (
        "(() => {"
        + _DOC_TREE_JS +
        " const vis = (el) => !!(el.offsetParent || el.getClientRects().length);"
        " const texts = [];"
        " for (const d of docs) {"
        "   const t = d.doc.body ? (d.doc.body.innerText || '') : '';"
        "   if (t.trim()) texts.push(t.trim());"
        " }"
        " const text = texts.join('\\n');"
        " const all = (sel) => docs.flatMap(d => [...d.doc.querySelectorAll(sel)]);"
        " const parts = [];"
        " all('select').forEach(el => {"
        "   if (!vis(el)) return;"
        "   const opts = Array.from(el.options).map(o => (o.selected ? '[x] ' : '[ ] ') + o.text.trim());"
        "   let cls = '';"
        "   for (let n = el, d = 0; n && d < 4; n = n.parentElement, d++) cls += ' ' + (n.className || '');"
        "   const flag = /incorrect/i.test(cls) ? ' (marked incorrect)' : (/correct/i.test(cls) ? ' (marked correct)' : '');"
        "   if (opts.length) parts.push('Select: ' + opts.join(' | ') + flag);"
        " });"
        " all('input, textarea').forEach(el => {"
        "   if (!vis(el)) return;"
        "   const ty = (el.type || 'text').toLowerCase();"
        "   if (ty === 'radio' || ty === 'checkbox') {"
        "     const labEl = (el.labels && el.labels.length ? el.labels[0] : el.closest('label'));"
        "     const label = (labEl ? labEl.innerText : (el.getAttribute('aria-label') || el.value || '')).trim();"
        "     const cls = ((el.className || '') + ' ' + (labEl ? labEl.className || '' : '') + ' ' + (labEl && labEl.parentElement ? labEl.parentElement.className || '' : '')).toString();"
        "     const flag = (/incorrect/i.test(cls) || /[\\n\\r]+\\s*incorrect\\s*$/i.test(label)) ? ' (marked incorrect)' : ((/correct/i.test(cls) || /[\\n\\r]+\\s*correct\\s*$/i.test(label)) ? ' (marked correct)' : '');"
        "     parts.push((ty === 'checkbox' ? 'Checkbox' : 'Radio') + ' ' + (el.checked ? '[x] ' : '[ ] ') + label + flag);"
        "   } else if (ty === 'button' || ty === 'submit') {"
        "     const v = (el.value || '').trim();"
        "     if (v) parts.push('Button: ' + v);"
        "   } else {"
        "     parts.push('Input: ' + ((el.value || el.placeholder || '').trim() || '(empty)'));"
        "   }"
        " });"
        " all('[contenteditable=true]').forEach(el => {"
        "   if (vis(el)) parts.push('Editable: ' + (el.innerText || '').trim().slice(0, 120));"
        " });"
        " const btnNames = [];"
        " all('button, [role=\"button\"], input[type=\"submit\"]').forEach(el => {"
        "   if (!vis(el)) return;"
        "   const n = (el.innerText || el.value || el.getAttribute('aria-label') || '').trim();"
        "   if (n && !btnNames.includes(n)) btnNames.push(n.slice(0, 60) + (el.disabled ? ' [disabled]' : ''));"
        " });"
        " if (btnNames.length) parts.push('Buttons: ' + btnNames.join(' | '));"
        " all('.label-box, [apppickdrop]').forEach(el => {"
        "   if (!vis(el)) return;"
        "   const tx = (el.innerText || el.getAttribute('aria-label') || '').trim().split('\\n')[0];"
        "   if (tx) parts.push('Label tile: ' + tx.slice(0, 80) + (el.closest('.drop-zone') ? ' (in a drop zone)' : ''));"
        " });"
        " all('.drop-zone').forEach(el => {"
        "   if (!vis(el)) return;"
        "   const tx = (el.innerText || el.getAttribute('aria-label') || '').trim();"
        "   if (tx) parts.push('Drop zone: ' + tx.slice(0, 160));"
        " });"
        " const roles = '[role=\"option\"],[role=\"radio\"],[role=\"checkbox\"],[role=\"menuitemradio\"],[role=\"menuitemcheckbox\"]';"
        " all(roles).forEach(el => {"
        "   if (!vis(el)) return;"
        "   const st = el.getAttribute('aria-checked') || el.getAttribute('aria-selected');"
        "   const mark = st === 'true' ? '[x] ' : (st === 'false' ? '[ ] ' : '');"
        "   const tx = (el.innerText || el.getAttribute('aria-label') || '').trim();"
        "   if (tx) parts.push(mark + tx);"
        " });"
        " const countOf = (sel) => all(sel).filter(vis).length;"
        " const cb = countOf('input[type=\"checkbox\"]') + countOf('[role=\"checkbox\"]');"
        " const rb = countOf('input[type=\"radio\"]') + countOf('[role=\"radio\"]');"
        " const sl = countOf('select');"
        " const fi = countOf('input.fitb-input, textarea.fitb-input, input[type=\"text\"], input:not([type])');"
        " const ord = countOf('.choice-item[draggable=\"true\"], [data-drop-target-for-element]');"
        " const mrow = countOf('.match-row');"
        " const mtile = countOf('[draggable=\"true\"]') + countOf('.label-box');"
        " const zones = mrow + countOf('.drop-zone, .droppableContainer');"
        " const kinds = [];"
        " if (mrow && mtile) kinds.push('matching - drag ' + mtile + ' items onto ' + mrow + ' labeled targets, use match: <item> -> <target> per pair');"
        " if (!mrow && mtile && zones) kinds.push('labeling - drag ' + mtile + ' label tiles onto ' + zones + ' drop zones; each zone describes what belongs there - use match: <label> -> <zone description words> per pair');"
        " if (cb > 1) kinds.push('multiple select - ' + cb + ' checkbox options, choose ALL that apply');"
        " if (rb > 1) kinds.push('single choice - ' + rb + ' radio options, choose exactly ONE');"
        " if (fi) kinds.push('fill in the blank - ' + fi + ' text field' + (fi > 1 ? 's' : ''));"
        " if (sl) kinds.push('dropdown - ' + sl + ' select' + (sl > 1 ? 's' : ''));"
        " if (ord && !mrow) kinds.push('ordering - arrange ' + ord + ' items top to bottom, use move: <item> -> <item at its slot> per step');"
        " const qtype = kinds.length ? 'Question type: ' + kinds.join('; ') + '.\\n\\n' : '';"
        f" const limit = {PAGE_TEXT_CHARS};"
        " const main = text.slice(0, limit);"
        " const controls = parts.join('\\n').slice(0, 4000);"
        " return {text: qtype + main + (controls ? '\\n\\nForm controls:\\n' + controls : ''), url: location.href};"
        "})()"
    )
    session = None
    for attempt in range(2):
        try:
            session = _pooled_session(websocket_url)
            evaluated = session.call(
                "Runtime.evaluate",
                {"expression": expression, "returnByValue": True},
            )
            break
        except (OSError, CdpError):
            _drop_session(websocket_url)
            session = None
            if attempt:
                raise
    if session is None:
        raise CdpError("Debugging socket unavailable")
    with contextlib.suppress(OSError):
        value = (evaluated.get("result") or {}).get("value") or {}
        if not isinstance(value, dict):
            value = {}
        text = str(value.get("text") or "")
        url = str(value.get("url") or "")
        png = None
        too_large = False
        if include_image:
            try:
                try:
                    session.call("Page.enable")
                except CdpError:
                    pass
                shot = session.call(
                    "Page.captureScreenshot",
                    {
                        "format": "png",
                        "captureBeyondViewport": True,
                        "fromSurface": True,
                    },
                    timeout=20,
                )
                encoded = shot.get("data") or ""
                if encoded:
                    png = base64.b64decode(encoded)
            except CdpError as exc:
                if "too large" in str(exc).lower():
                    too_large = True
                png = None
        return text, url, png, too_large


class CdpSession:
    """Minimal Chrome DevTools Protocol client for a local page socket."""

    def __init__(self, websocket_url: str, timeout: float = 10.0):
        from urllib.parse import urlparse

        parsed = urlparse(websocket_url)
        host = (parsed.hostname or "").strip("[]")
        if parsed.scheme not in ("ws", "wss") or host not in _LOCAL_HOSTS:
            raise CdpError("Refusing a debugging socket that is not local")
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        self._timeout = timeout
        self._next_id = 1
        self._buffer = b""
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        )
        self._sock.sendall(request.encode("ascii"))
        raw = self._read_until(b"\r\n\r\n")
        head, _, leftover = raw.partition(b"\r\n\r\n")
        self._buffer = leftover
        header = head.decode("iso-8859-1", errors="replace")
        status_line = header.split("\r\n", 1)[0]
        if " 101 " not in status_line:
            self.close()
            raise CdpError("Debugging socket did not accept the connection")
        accept = base64.b64encode(
            hashlib.sha1((key + WEBSOCKET_GUID).encode("ascii")).digest()
        ).decode("ascii")
        if accept.lower() not in header.lower():
            self.close()
            raise CdpError("Debugging socket handshake did not match")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

    def call(self, method: str, params: dict | None = None, timeout: float | None = None) -> dict:
        import time

        message_id = self._next_id
        self._next_id += 1
        payload = {"id": message_id, "method": method}
        if params:
            payload["params"] = params
        self._send_text(json.dumps(payload))
        deadline = time.time() + (timeout or self._timeout)
        while time.time() < deadline:
            message = self._recv_text(deadline)
            if message is None:
                break
            try:
                data = json.loads(message)
            except json.JSONDecodeError:
                continue
            if data.get("id") != message_id:
                continue
            if "error" in data:
                raise CdpError(str(data["error"]))
            result = data.get("result")
            return result if isinstance(result, dict) else {}
        raise CdpError(f"{method} timed out")

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def _send_text(self, text: str) -> None:
        self._sock.sendall(encode_client_frame(text))

    def _read_until(self, marker: bytes) -> bytes:
        raw = self._buffer
        self._buffer = b""
        while marker not in raw:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise CdpError("Debugging socket closed during handshake")
            raw += chunk
            if len(raw) > 65536:
                raise CdpError("Debugging handshake was too large")
        return raw

    def _recv_exact(self, size: int, deadline: float) -> bytes:
        import time

        while len(self._buffer) < size:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise CdpError("Debugging socket timed out")
            self._sock.settimeout(remaining)
            try:
                chunk = self._sock.recv(max(4096, size - len(self._buffer)))
            except socket.timeout as exc:
                raise CdpError("Debugging socket timed out") from exc
            if not chunk:
                raise CdpError("Debugging socket closed")
            self._buffer += chunk
        data = self._buffer[:size]
        self._buffer = self._buffer[size:]
        return data

    def _recv_text(self, deadline: float) -> str | None:
        fragments = []
        while True:
            header = self._recv_exact(2, deadline)
            first, second = header[0], header[1]
            fin = first & 0x80
            opcode = first & 0x0F
            masked = second & 0x80
            length = second & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2, deadline))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8, deadline))[0]
            if length > _MAX_FRAME_BYTES:
                raise CdpError("Debugging frame was too large")
            mask_key = self._recv_exact(4, deadline) if masked else b""
            payload = self._recv_exact(length, deadline) if length else b""
            if masked and mask_key:
                payload = bytes(byte ^ mask_key[index % 4] for index, byte in enumerate(payload))
            if opcode == 0x8:
                return None
            if opcode == 0x9:
                self._sock.sendall(encode_client_frame(payload.decode("utf-8", errors="replace"), opcode=0xA))
                continue
            if opcode == 0xA:
                continue
            if opcode in (0x1, 0x0):
                fragments.append(payload)
                if fin:
                    return b"".join(fragments).decode("utf-8", errors="replace")
                continue
            if fin and not fragments:
                continue


_CDP_POOL: dict[str, "CdpSession"] = {}


def _pooled_session(websocket_url: str) -> "CdpSession":
    """Reuse one debugging socket per page. Fresh sockets per call exhaust them."""
    session = _CDP_POOL.get(websocket_url)
    if session is None:
        session = CdpSession(websocket_url)
        _CDP_POOL[websocket_url] = session
    return session


def _drop_session(websocket_url: str) -> None:
    session = _CDP_POOL.pop(websocket_url, None)
    if session is not None:
        session.close()


def encode_client_frame(text: str, opcode: int = 0x1) -> bytes:
    """Masked client frame. Servers send unmasked frames back."""
    payload = text.encode("utf-8")
    mask = os.urandom(4)
    masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    header = bytearray([0x80 | (opcode & 0x0F)])
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    header.extend(mask)
    header.extend(masked)
    return bytes(header)


def _unattached(kind: str, title: str, status: str, command: str) -> PageView:
    return PageView(
        attached=False,
        browser=kind,
        title=title,
        url="",
        text="",
        status=status,
        websocket_url="",
        relaunch_command=command,
    )


def _window_identity(window_id: int) -> tuple[str, str]:
    if sys.platform != "win32":
        return "", ""
    return _windows_title(window_id), _windows_exe(window_id)


def _windows_title(window_id: int) -> str:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    length = user32.GetWindowTextLengthW(int(window_id))
    if length <= 0:
        return ""
    buffer = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(int(window_id), buffer, length + 1)
    return buffer.value.strip()


def _windows_exe(window_id: int) -> str:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.QueryFullProcessImageNameW.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL

    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(int(window_id), ctypes.byref(pid))
    if not pid.value:
        return ""
    handle = kernel32.OpenProcess(0x1000, False, pid.value)
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(1024)
        buffer = ctypes.create_unicode_buffer(size.value)
        if not kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return ""
        return buffer.value
    finally:
        kernel32.CloseHandle(handle)


def _port_from_file(kind: str) -> int | None:
    for path in _port_file_candidates(kind):
        if not path or not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as handle:
                port = int(handle.readline().strip())
        except (OSError, ValueError):
            continue
        if 1 <= port <= 65535:
            return port
    return None


def _port_file_candidates(kind: str) -> list[str]:
    local = os.environ.get("LOCALAPPDATA", "")
    home = os.path.expanduser("~")
    if kind == "edge":
        names = (
            os.path.join(local, "Microsoft", "Edge", "User Data", "DevToolsActivePort"),
            os.path.join(home, "Library", "Application Support", "Microsoft Edge", "DevToolsActivePort"),
            os.path.join(home, ".config", "microsoft-edge", "DevToolsActivePort"),
        )
    else:
        names = (
            os.path.join(local, "Google", "Chrome", "User Data", "DevToolsActivePort"),
            os.path.join(home, "Library", "Application Support", "Google", "Chrome", "DevToolsActivePort"),
            os.path.join(home, ".config", "google-chrome", "DevToolsActivePort"),
        )
    return [path for path in names if path]


def _port_is_browser(port: int, kind: str) -> bool:
    try:
        payload = _json_get(f"http://127.0.0.1:{port}/json/version", timeout=0.8)
    except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError):
        return False
    browser = str(payload.get("Browser") or "") if isinstance(payload, dict) else ""
    if kind == "edge":
        return "Edg" in browser
    return "Chrome" in browser and "Edg" not in browser


def _json_get(url: str, timeout: float):
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _trusted_click(session: "CdpSession", x: float, y: float) -> None:
    """A real mouse click. Synthetic el.click() is ignored by many frameworks."""
    session.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
    session.call(
        "Input.dispatchMouseEvent",
        {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1},
    )
    session.call(
        "Input.dispatchMouseEvent",
        {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1},
    )
    time.sleep(0.15)


def _drag_press(session: "CdpSession", x: float, y: float) -> None:
    """Press and start a drag - lifting the tile can reflow the zone layout."""
    session.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
    time.sleep(0.1)
    session.call(
        "Input.dispatchMouseEvent",
        {"type": "mousePressed", "x": x, "y": y, "button": "left", "buttons": 1, "clickCount": 1},
    )
    time.sleep(0.15)
    session.call(
        "Input.dispatchMouseEvent",
        {"type": "mouseMoved", "x": x + 8, "y": y + 8, "button": "left", "buttons": 1},
    )
    time.sleep(0.2)


def _drag_finish(session: "CdpSession", x: float, y: float, x2: float, y2: float) -> None:
    """Move a pressed drag to the target and release. HTML5 drag-and-drop needs
    moved steps between press and release."""
    steps = 12
    for i in range(1, steps + 1):
        mx = x + (x2 - x) * i / steps
        my = y + (y2 - y) * i / steps
        session.call(
            "Input.dispatchMouseEvent",
            {"type": "mouseMoved", "x": mx, "y": my, "button": "left", "buttons": 1},
        )
        time.sleep(0.05)
    session.call(
        "Input.dispatchMouseEvent",
        {"type": "mouseMoved", "x": x2, "y": y2, "button": "left", "buttons": 1},
    )
    time.sleep(0.3)
    session.call(
        "Input.dispatchMouseEvent",
        {"type": "mouseReleased", "x": x2, "y": y2, "button": "left", "buttons": 1, "clickCount": 1},
    )
    time.sleep(0.2)


def _trusted_drag(session: "CdpSession", x: float, y: float, x2: float, y2: float) -> None:
    """A real mouse drag in one shot - fine when nothing reflows mid-drag."""
    _drag_press(session, x, y)
    _drag_finish(session, x + 8, y + 8, x2, y2)


def _type_text(session: "CdpSession", text: str) -> None:
    """Type characters through the real key pipeline. insertText sets the DOM
    value without key events - reactive bindings (Ember, Angular) never see it."""
    for ch in text:
        upper = ch.upper()
        if ch.isalpha():
            code, vk = "Key" + upper, ord(upper)
        elif ch.isdigit():
            code, vk = "Digit" + ch, ord(ch)
        elif ch == " ":
            code, vk = "Space", 32
        else:
            code, vk = "", 0
        base = {
            "key": ch,
            "code": code or ch,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
        }
        session.call("Input.dispatchKeyEvent", {"type": "rawKeyDown", **base})
        session.call("Input.dispatchKeyEvent", {"type": "char", "text": ch, **base})
        session.call("Input.dispatchKeyEvent", {"type": "keyUp", **base})
        time.sleep(0.02)


def _run_plan(session: "CdpSession", raw: str) -> tuple[str, bool] | None:
    """Execute a JSON click/type plan the page script returned. None if not a plan."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("plan"), list):
        return None
    for step in data["plan"]:
        if not isinstance(step, dict):
            continue
        x, y = step.get("x"), step.get("y")
        if x is None or y is None:
            continue
        act = step.get("act")
        if act == "click":
            _trusted_click(session, x, y)
        elif act == "drag":
            x2, y2 = step.get("x2"), step.get("y2")
            if x2 is not None and y2 is not None:
                _trusted_drag(session, x, y, x2, y2)
        elif act == "type":
            _trusted_click(session, x, y)
            _type_text(session, str(step.get("text") or ""))
            time.sleep(0.15)
    return str(data.get("result") or "done"), bool(data.get("repick"))


_KEY_EVENTS = {
    "enter": ("Enter", "Enter", 13),
    "return": ("Enter", "Enter", 13),
    "tab": ("Tab", "Tab", 9),
    "escape": ("Escape", "Escape", 27),
    "esc": ("Escape", "Escape", 27),
    "space": (" ", "Space", 32),
    "backspace": ("Backspace", "Backspace", 8),
    "delete": ("Delete", "Delete", 46),
    "arrowup": ("ArrowUp", "ArrowUp", 38),
    "up": ("ArrowUp", "ArrowUp", 38),
    "arrowdown": ("ArrowDown", "ArrowDown", 40),
    "down": ("ArrowDown", "ArrowDown", 40),
    "arrowleft": ("ArrowLeft", "ArrowLeft", 37),
    "left": ("ArrowLeft", "ArrowLeft", 37),
    "arrowright": ("ArrowRight", "ArrowRight", 39),
    "right": ("ArrowRight", "ArrowRight", 39),
    "home": ("Home", "Home", 36),
    "end": ("End", "End", 35),
    "pageup": ("PageUp", "PageUp", 33),
    "pagedown": ("PageDown", "PageDown", 34),
}


def _key_event_params(key: str) -> dict:
    k = (key or "enter").strip()
    entry = _KEY_EVENTS.get(k.casefold())
    if entry:
        name, code, vk = entry
        return {
            "key": name,
            "code": code,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
        }
    if len(k) == 1:
        upper = k.upper()
        code = "Key" + upper if upper.isalpha() else ("Digit" + upper if upper.isdigit() else k)
        return {
            "key": k,
            "code": code,
            "windowsVirtualKeyCode": ord(upper),
            "nativeVirtualKeyCode": ord(upper),
            "text": k,
        }
    return {"key": k, "code": k, "windowsVirtualKeyCode": 0, "nativeVirtualKeyCode": 0}


# Every interactive document on the page: the top document plus every
# reachable same-origin iframe/frame document, each with the pixel offset to
# add to element rects so plan coordinates land in main-frame viewport space.
_DOC_TREE_JS = (
    " const docs = [];"
    " const visit = (doc, ox, oy) => {"
    "   if (!doc) return;"
    "   docs.push({doc, ox, oy});"
    "   doc.querySelectorAll('iframe, frame').forEach((f) => {"
    "     try {"
    "       const cd = f.contentDocument;"
    "       if (!cd || !cd.body) return;"
    "       const r = f.getBoundingClientRect();"
    "       visit(cd, ox + r.left + (f.clientLeft || 0), oy + r.top + (f.clientTop || 0));"
    "     } catch (e) {}"
    "   });"
    " };"
    " try { visit(document, 0, 0); } catch (e) {}"
)


def _choose_expression(anchor: str, answer: str, call_id: str = "") -> str:
    """Script that selects one answer on the page."""
    script = """
(() => {
  let anchor = __ANCHOR__;
  const answer = __ANSWER__;
  const norm = (value) => (value || '').replace(/\\s+/g, ' ').trim().toLowerCase();
  if (!answer) return 'refused';
  // "choose: X | X" anchors to any field whose options list contains X -
  // that scrambles multi-blank answers. A self-anchor is no anchor.
  if (anchor === answer) anchor = '';
""" + _DOC_TREE_JS + """

  const nodes = (root, selector) => {
    const found = [...root.querySelectorAll(selector)];
    root.querySelectorAll('*').forEach((el) => {
      if (el.shadowRoot) found.push(...nodes(el.shadowRoot, selector));
    });
    return found;
  };

  const textOf = (el) => norm(el.innerText || el.textContent || el.getAttribute('aria-label') || '');

  // Text that precedes the field in reading order. On a multi-blank sentence
  // each blank's anchor words sit right before it, so the distance from the
  // anchor to the field is the sharpest scope signal available.
  const precedingText = (el) => {
    let text = '';
    let node = el;
    for (let depth = 0; depth < 6 && node && text.length < 900; depth++) {
      let sib = node.previousSibling;
      while (sib && text.length < 900) {
        text = (sib.textContent || '') + ' ' + text;
        sib = sib.previousSibling;
      }
      node = node.parentElement || node.host || null;
    }
    return norm(text).slice(-900);
  };

  // Text that follows the field in reading order. Sentences shaped
  // "The ___ is made up of ..." put their distinguishing words after the
  // blank, so an anchor can be nearer the correct field from the right side.
  const followingText = (el) => {
    let text = '';
    let node = el;
    for (let depth = 0; depth < 6 && node && text.length < 900; depth++) {
      let sib = node.nextSibling;
      while (sib && text.length < 900) {
        text = text + ' ' + (sib.textContent || '');
        sib = sib.nextSibling;
      }
      node = node.parentElement || node.host || null;
    }
    return norm(text).slice(0, 900);
  };

  const scopeLength = (el) => {
    if (!anchor) return 0;
    let best = 1000000;
    const pre = precedingText(el);
    const at = pre.lastIndexOf(anchor);
    if (at >= 0) best = pre.length - (at + anchor.length);
    const post = followingText(el);
    const atPost = post.indexOf(anchor);
    if (atPost >= 0) best = Math.min(best, atPost);
    let node = el;
    for (let i = 0; i < 8 && node; i++) {
      const text = norm(node.innerText || node.textContent || '');
      if (text.includes(anchor)) best = Math.min(best, text.length);
      node = node.parentElement || node.host || null;
    }
    return best;
  };

  const inScope = (el) => !anchor || scopeLength(el) < anchor.length + 500;

  // A one-letter answer only matches a choice labeled with that letter
  // ("C.", "C)", "(C)"). The substring fallback is unsafe for single letters.
  const letterOnly = /^[a-z]$/.test(answer);
  const letterMatch = (t) => letterOnly && (
    t.startsWith(answer + '.') || t.startsWith(answer + ')') ||
    t.startsWith(answer + ':') || t.startsWith(answer + '-') ||
    t.startsWith('(' + answer + ')')
  );
  // Quiz platforms append "Incorrect"/"Correct" markers to a tried option.
  const clean = (t) => t.replace(/\s+(in)?correct$/i, '').trim();
  // Markup may break symbols onto their own lines (3 Na + and 2 K +), so
  // compare with all whitespace removed as a fallback.
  const squash = (s) => s.replace(/\s+/g, '');
  const textHit = (t) => t === answer || letterMatch(t) || clean(t) === answer
    || squash(t) === squash(answer) || squash(clean(t)) === squash(answer);
  // An option already marked incorrect must not be picked again. Climb a few
  // ancestors - the marker class sits on the option's own wrapper - but not so
  // far that a shared container burns every option.
  const burned = (el) => {
    for (let n = el, depth = 0; n && depth < 4; n = n.parentElement || n.host || null, depth++) {
      if (/incorrect/i.test(n.className || '')) return true;
    }
    return false;
  };
  const vis = (el) => !!(
    (el.offsetParent || el.getClientRects().length) &&
    getComputedStyle(el).visibility !== 'hidden'
  );

  const planClick = (el, d) => {
    const off = d || {ox: 0, oy: 0};
    el.scrollIntoView({block: 'center', inline: 'center'});
    const r = el.getBoundingClientRect();
    return {act: 'click', x: off.ox + r.left + r.width / 2, y: off.oy + r.top + r.height / 2};
  };
  const planType = (el, value, d) => {
    const off = d || {ox: 0, oy: 0};
    el.scrollIntoView({block: 'center', inline: 'center'});
    const r = el.getBoundingClientRect();
    el.value = '';
    return {act: 'type', x: off.ox + r.left + r.width / 2, y: off.oy + r.top + r.height / 2, text: value};
  };
  const pack = (plan, result, repick) => {
    const data = {plan, result};
    if (repick) data.repick = true;
    return JSON.stringify(data);
  };

  const pickSelect = (doc) => {
    const selects = nodes(doc, 'select').filter((select) =>
      [...select.options].some((option) => norm(option.text) === answer)
    );
    // Matching-widget rows (LI.answer--matching-wrap): each row's own label
    // (like an element symbol) names its select exactly - a short anchor like
    // "C" is meaningless in general preceding text but exact here.
    const matchRows = nodes(doc, '.answer--matching-wrap');
    if (anchor && matchRows.length) {
      const rowLabel = (r) => {
        const lab = r.querySelector('.option-container');
        return norm(lab ? lab.innerText : '');
      };
      const row = matchRows.find((r) => rowLabel(r) === anchor)
        || matchRows.find((r) => {
          const t = rowLabel(r);
          return t.length > 0 && (t.startsWith(anchor) || anchor.startsWith(t));
        });
      const sel = row && row.querySelector('select');
      if (sel && selects.includes(sel)) {
        const opt = [...sel.options].find((item) => norm(item.text) === answer);
        if (!opt) return 'refused';
        opt.selected = true;
        sel.value = opt.value;
        sel.dispatchEvent(new Event('input', {bubbles: true}));
        sel.dispatchEvent(new Event('change', {bubbles: true}));
        return 'chose ' + answer;
      }
      return '';
    }
    const pool = anchor ? selects.filter(inScope) : selects;
    if (!anchor && pool.length > 1) return 'need a sentence';
    if (!pool.length) return '';
    pool.sort((a, b) => scopeLength(a) - scopeLength(b));
    const option = [...pool[0].options].find((item) => norm(item.text) === answer);
    if (!option) return 'refused';
    option.selected = true;
    pool[0].value = option.value;
    pool[0].dispatchEvent(new Event('input', {bubbles: true}));
    pool[0].dispatchEvent(new Event('change', {bubbles: true}));
    return 'chose ' + answer;
  };

  const pickRow = (doc, d) => {
    const rows = nodes(doc, '.choice-row, .form-check, .answer-choice, .answer__label--mc, [role="option"], [role="radio"], [role="checkbox"], label');
    let matches = rows.filter((el) => vis(el) && !burned(el) && textHit(textOf(el)) && inScope(el));
    if (!matches.length && !letterOnly) {
      matches = rows.filter((el) => {
        const t = textOf(el);
        return vis(el) && !burned(el) && t.length > answer.length && t.includes(answer) && inScope(el);
      });
      matches.sort((a, b) => textOf(a).length - textOf(b).length);
    }
    if (!matches.length) return '';
    const row = matches[0];
    const input = row.querySelector('input[type="radio"], input[type="checkbox"]');
    if (input && input.checked) return 'chose ' + answer;
    if (row.tagName === 'INPUT' && row.checked) return 'chose ' + answer;
    const clickable = row.querySelector('._clickable, label') || input || row;
    return pack([planClick(clickable, d)], 'chose ' + answer);
  };

  const pickInput = (doc, d) => {
    // Plain radio/checkbox markup: the input's label holds the answer text.
    const inputs = nodes(doc, 'input[type="radio"], input[type="checkbox"]');
    if (!inputs.length) return '';
    const labelOf = (el) => {
      if (el.labels && el.labels.length) return norm(el.labels[0].innerText || '');
      const wrap = el.closest('label');
      if (wrap) return norm(wrap.innerText || '');
      return norm(el.getAttribute('aria-label') || '');
    };
    let matches = inputs.filter((el) => !el.disabled && vis(el) && !burned(el) && textHit(labelOf(el)) && inScope(el));
    if (!matches.length && !letterOnly) {
      matches = inputs.filter((el) => {
        const t = labelOf(el);
        return !el.disabled && vis(el) && !burned(el) && t.length > answer.length && t.includes(answer) && inScope(el);
      });
      matches.sort((a, b) => labelOf(a).length - labelOf(b).length);
    }
    if (!matches.length) return '';
    const input = matches[0];
    if (input.checked) return 'chose ' + answer;
    const label = (input.labels && input.labels[0]) || input.closest('label') || input;
    return pack([planClick(label, d)], 'chose ' + answer);
  };

  const pickButton = (doc, d) => {
    // Toggle-style choices: True/False rendered as buttons carrying a state
    // suffix (", unselected") rather than radio inputs.
    const stateless = (t) => norm(t).replace(/\s*,?\s*(un)?selected$/, '');
    const cands = nodes(doc, 'button, [role="button"]');
    const matches = cands.filter((el) => vis(el) && !burned(el) && inScope(el) && textHit(stateless(textOf(el))));
    if (!matches.length) return '';
    return pack([planClick(matches[0], d)], 'chose ' + answer);
  };

  const pickLeaf = (doc, d) => {
    // Custom quiz markup: click the innermost element whose whole text is the answer.
    const cands = nodes(doc, 'li, div, span, p, td');
    const matches = cands.filter((el) => vis(el) && !burned(el) && textHit(textOf(el)) && inScope(el));
    if (!matches.length) return '';
    const inner = matches.filter((el) => !matches.some((other) => other !== el && el.contains(other)));
    return pack([planClick(inner[0] || matches[0], d)], 'chose ' + answer);
  };

  const pickText = (doc, d) => {
    // Blank fields: Connect's fitb class plus any plain editable text input.
    const inputs = nodes(doc, 'input.fitb-input, textarea.fitb-input, input[type="text"], input[type="search"], input[type="number"], input[type="email"], input[type="url"], input[type="tel"], input:not([type]), textarea')
      .filter((el) => vis(el) && !el.disabled && !el.readOnly);
    if (!inputs.length) return '';
    if (anchor) {
      // Several blanks can share one sentence - the sharpest scope is the
      // text right before each field, which scopeLength already measures.
      const pool = inputs.filter(inScope);
      if (!pool.length) return '';
      pool.sort((a, b) => scopeLength(a) - scopeLength(b));
      return pack([planType(pool[0], answer, d)], 'chose ' + answer);
    }
    const words = answer.split(' ').filter(Boolean);
    if (inputs.length > 1) {
      // Word-per-blank sequential fill ("choose: arrector pili" -> two
      // adjacent blanks), or a single word into the first empty field.
      if (words.length === inputs.length)
        return pack(inputs.map((f, i) => planType(f, words[i], d)), 'chose ' + answer);
      if (words.length === 1) {
        const empty = inputs.find((el) => !norm(el.value));
        if (empty) return pack([planType(empty, answer, d)], 'chose ' + answer);
      }
      return 'need a sentence';
    }
    return pack([planType(inputs[0], answer, d)], 'chose ' + answer);
  };

  const openMenu = (doc, d) => {
    const openers = nodes(doc, 'button, [role="button"], [role="combobox"]').filter((el) => {
      const text = textOf(el);
      return (text === 'click to select' || text === '(click to select)') && inScope(el);
    });
    if (!openers.length) return '';
    if (!anchor && openers.length !== 1) return '';
    openers.sort((a, b) => scopeLength(a) - scopeLength(b));
    const opener = openers[0];
    if (opener.getAttribute('aria-expanded') === 'true') return '';
    if (window.__agentHoyMenuOpened === __CALL__) return '';
    window.__agentHoyMenuOpened = __CALL__;
    return pack([planClick(opener, d)], 'menu open', true);
  };

  for (const d of docs) {
    const doc = d.doc;
    const selected = pickSelect(doc);
    if (selected) return selected;
    const chosen = pickRow(doc, d);
    if (chosen) return chosen;
    const input = pickInput(doc, d);
    if (input) return input;
    const typed = pickText(doc, d);
    if (typed) return typed;
    const toggle = pickButton(doc, d);
    if (toggle) return toggle;
    const leaf = pickLeaf(doc, d);
    if (leaf) return leaf;
  }
  for (const d of docs) {
    const menuPlan = openMenu(d.doc, d);
    if (menuPlan) return menuPlan;
  }
  return 'not found';
})()
"""
    return (
        script.replace("__ANCHOR__", json.dumps(" ".join(anchor.casefold().split())))
        .replace("__ANSWER__", json.dumps(" ".join(answer.casefold().split())))
        .replace("__CALL__", json.dumps(call_id))
    )


def _match_point_expression(kind: str, key: str) -> str:
    """Center coordinates of the tile or drop zone matching key, measured NOW."""
    script = """
(() => {
  const key = __KEY__;
  const wantTile = __KIND__;
  const norm = (value) => (value || '').replace(/\\s+/g, ' ').trim().toLowerCase();
""" + _DOC_TREE_JS + """
  const textOf = (el) => norm(el.innerText || el.textContent || '');
  for (const d of docs) {
    if (wantTile) {
      const usable = (el) => !el.disabled
        && el.getAttribute('aria-disabled') !== 'true'
        && !(el.classList && el.classList.contains('disabled'));
      const strongHits = [...d.doc.querySelectorAll('[draggable=true], .label-box.draggable, .label-box[apppickdrop]')].filter((el) => {
        const t = textOf(el);
        const aria = norm(el.getAttribute('aria-label') || '');
        return t === key || t.includes(key) || aria.startsWith(key);
      });
      const looseHits = [...d.doc.querySelectorAll('[draggable=true], .label-box.draggable, .label-box[apppickdrop]')].filter((el) => {
        const t = textOf(el);
        return t.length > 2 && key.startsWith(t);
      });
      const hits = strongHits.length ? strongHits : looseHits;
      hits.sort((a, b) => textOf(a).length - textOf(b).length);
      const live = hits.filter(usable);
      const tile = (live.length ? live : hits)[0];
      if (tile) {
        tile.scrollIntoView({block: 'nearest', inline: 'nearest'});
        const r = tile.getBoundingClientRect();
        return JSON.stringify({x: d.ox + r.left + r.width / 2, y: d.oy + r.top + r.height / 2});
      }
    } else {
      const rows = [...d.doc.querySelectorAll('.match-row, .drop-zone, .droppableContainer')].filter((el) =>
        textOf(el).includes(key) || norm(el.getAttribute('aria-label') || '').includes(key));
      rows.sort((a, b) => textOf(a).length - textOf(b).length);
      const row = rows[0];
      if (row) {
        const zone = row.querySelector('.droppableContainer') || row;
        zone.scrollIntoView({block: 'nearest', inline: 'nearest'});
        const r = zone.getBoundingClientRect();
        return JSON.stringify({x: d.ox + r.left + r.width / 2, y: d.oy + r.top + r.height / 2});
      }
    }
  }
  return '';
})()
"""
    return script.replace("__KEY__", json.dumps(" ".join(key.casefold().split()))).replace(
        "__KIND__", "true" if kind == "tile" else "false"
    )


def _eval_point(session: "CdpSession", kind: str, key: str) -> tuple[float, float] | None:
    result = session.call(
        "Runtime.evaluate",
        {"expression": _match_point_expression(kind, key), "returnByValue": True},
    )
    raw = (result.get("result") or {}).get("value")
    try:
        point = json.loads(raw) if raw else None
    except (TypeError, ValueError):
        point = None
    if isinstance(point, dict) and point.get("x") is not None:
        return float(point["x"]), float(point["y"])
    return None


def _native_dnd_probe(session: "CdpSession") -> bool:
    """True when the page uses HTML5 drag-and-drop (SmartBook matching):
    native draggable items paired with .match-row targets. Synthetic mouse
    drags cannot trigger these - they need real DragEvents."""
    expr = (
        "(() => {"
        + _DOC_TREE_JS
        + " for (const d of docs) {"
        " if (d.doc.querySelector('.draggableItem[draggable=true], .draggableItem')"
        " && d.doc.querySelector('.match-row')) return 'yes';"
        " } return ''; })()"
    )
    result = session.call("Runtime.evaluate", {"expression": expr, "returnByValue": True})
    return (result.get("result") or {}).get("value") == "yes"


def _dnd_expression(source: str, target: str) -> str:
    """Script that performs an HTML5 drag-and-drop: dragstart on the item,
    dragenter/dragover/drop on the target zone, dragend on the item."""
    script = """
(() => {
  const src = __SRC__;
  const dst = __DST__;
  const norm = (value) => (value || '').replace(/\\s+/g, ' ').trim().toLowerCase();
  if (!src || !dst) return 'refused';
""" + _DOC_TREE_JS + """
  const nodes = (root, selector) => {
    const found = [...root.querySelectorAll(selector)];
    root.querySelectorAll('*').forEach((el) => {
      if (el.shadowRoot) found.push(...nodes(el.shadowRoot, selector));
    });
    return found;
  };

  const textOf = (el) => norm(el.innerText || el.textContent || '');
  const center = (el) => {
    el.scrollIntoView({block: 'nearest', inline: 'nearest'});
    const r = el.getBoundingClientRect();
    return {x: r.left + r.width / 2, y: r.top + r.height / 2};
  };

  for (const d of docs) {
    const doc = d.doc;
    const allTiles = nodes(doc, '[draggable=true], .draggableItem, .label-box.draggable, .label-box[apppickdrop]');
    const allRows = nodes(doc, '.match-row, .drop-zone, .droppableContainer, .dropWrapper, .dropHolder');
    const usable = (el) => !el.disabled
      && el.getAttribute('aria-disabled') !== 'true'
      && !(el.classList && el.classList.contains('disabled'));
    const pickTiles = (key) => {
      const strong = allTiles.filter((el) => {
        const t = textOf(el);
        const aria = norm(el.getAttribute('aria-label') || '');
        return t === key || t.includes(key) || aria.startsWith(key);
      });
      const loose = allTiles.filter((el) => {
        const t = textOf(el);
        return t.length > 2 && key.startsWith(t);
      });
      const hits = strong.length ? strong : loose;
      const live = hits.filter(usable);
      return live.length ? live : hits;
    };
    const pickRows = (key) => allRows.filter((el) =>
      textOf(el).includes(key) || norm(el.getAttribute('aria-label') || '').includes(key));
    let tiles = pickTiles(src);
    let rows = pickRows(dst);
    let swapped = false;
    if (!tiles.length || !rows.length) {
      const swappedTiles = pickTiles(dst);
      const swappedRows = pickRows(src);
      if (swappedTiles.length && swappedRows.length) {
        tiles = swappedTiles;
        rows = swappedRows;
        swapped = true;
      }
    }
    if (!tiles.length || !rows.length) continue;
    tiles.sort((a, b) => textOf(a).length - textOf(b).length);
    rows.sort((a, b) => textOf(a).length - textOf(b).length);
    const tile = tiles[0];
    const zone = rows[0].querySelector('.droppableContainer, .dropWrapper, .dropHolder, .match-single-response-wrapper') || rows[0];
    const p1 = center(tile);
    const p2 = center(zone);
    const dt = new DataTransfer();
    const fire = (el, type, x, y) => {
      el.dispatchEvent(new DragEvent(type, {
        bubbles: true, cancelable: true, dataTransfer: dt,
        clientX: x, clientY: y, screenX: x, screenY: y,
      }));
    };
    fire(tile, 'dragstart', p1.x, p1.y);
    fire(zone, 'dragenter', p2.x, p2.y);
    fire(zone, 'dragover', p2.x, p2.y);
    fire(zone, 'drop', p2.x, p2.y);
    fire(tile, 'dragend', p2.x, p2.y);
    return JSON.stringify({result: 'matched ' + (swapped ? dst + ' -> ' + src : src + ' -> ' + dst)});
  }
  return 'not found: ' + src + ' -> ' + dst;
})()
"""
    return (
        script.replace("__SRC__", json.dumps(" ".join(source.casefold().split())))
        .replace("__DST__", json.dumps(" ".join(target.casefold().split())))
    )


def _eval_dnd(session: "CdpSession", source: str, target: str) -> str:
    result = session.call(
        "Runtime.evaluate",
        {"expression": _dnd_expression(source, target), "returnByValue": True},
    )
    raw = str((result.get("result") or {}).get("value") or "not found")
    try:
        data = json.loads(raw)
        if isinstance(data, dict) and data.get("result"):
            return str(data["result"])
    except (TypeError, ValueError):
        pass
    return raw


def _two_phase_drag(session: "CdpSession", source: str, target: str) -> str:
    """Drag a tile onto a zone in two phases. Lifting the tile reflows the zone
    layout - the origin zone shrinks and zones below shift up - so the target
    is measured only AFTER the lift, never from pre-drag geometry."""
    src_pt = _eval_point(session, "tile", source)
    dst_pt = _eval_point(session, "zone", target)
    swapped = False
    if (not src_pt or not dst_pt) and (src_pt or dst_pt):
        pass  # one side missing - can't swap meaningfully
    if not src_pt or not dst_pt:
        # The model may swap source and target; accept either direction.
        alt_src = _eval_point(session, "tile", target)
        alt_dst = _eval_point(session, "zone", source)
        if alt_src and alt_dst:
            src_pt, dst_pt, swapped = alt_src, alt_dst, True
        else:
            return f"not found: {source} -> {target}"
    sx, sy = src_pt
    _drag_press(session, sx, sy)
    time.sleep(0.5)  # let the reflow settle after the lift
    fresh_dst = _eval_point(session, "zone", source if swapped else target)
    if fresh_dst:
        _drag_finish(session, sx + 8, sy + 8, fresh_dst[0], fresh_dst[1])
    else:
        _drag_finish(session, sx + 8, sy + 8, sx, sy)  # release back at origin
        return f"not found: {source} -> {target}"
    return f"matched {source} -> {target}"


def _match_expression(source: str, target: str, mode: str = "drag") -> str:
    """Script that drags (or click-picks) a tile onto a labeled drop zone."""
    script = """
(() => {
  const src = __SRC__;
  const dst = __DST__;
  const mode = __MODE__;
  const norm = (value) => (value || '').replace(/\\s+/g, ' ').trim().toLowerCase();
  if (!src || !dst) return 'refused';
""" + _DOC_TREE_JS + """
  const nodes = (root, selector) => {
    const found = [...root.querySelectorAll(selector)];
    root.querySelectorAll('*').forEach((el) => {
      if (el.shadowRoot) found.push(...nodes(el.shadowRoot, selector));
    });
    return found;
  };

  const textOf = (el) => norm(el.innerText || el.textContent || '');
  const center = (el, d) => {
    el.scrollIntoView({block: 'nearest', inline: 'nearest'});
    const r = el.getBoundingClientRect();
    return {x: d.ox + r.left + r.width / 2, y: d.oy + r.top + r.height / 2};
  };

  for (const d of docs) {
    const doc = d.doc;
    const allTiles = nodes(doc, '[draggable=true], .label-box.draggable, .label-box[apppickdrop]');
    const allRows = nodes(doc, '.match-row, .drop-zone, .droppableContainer');
    const usable = (el) => !el.disabled
      && el.getAttribute('aria-disabled') !== 'true'
      && !(el.classList && el.classList.contains('disabled'));
    const pickTiles = (key) => {
      // "epidermis" contains "dermis" - loose containment must be a PREFIX of
      // the key (the model may append words after the tile name), and direct
      // hits always win over prefix hits.
      const strong = allTiles.filter((el) => {
        const t = textOf(el);
        const aria = norm(el.getAttribute('aria-label') || '');
        return t === key || t.includes(key) || aria.startsWith(key);
      });
      const loose = allTiles.filter((el) => {
        const t = textOf(el);
        return t.length > 2 && key.startsWith(t);
      });
      const hits = strong.length ? strong : loose;
      // A placed tile leaves a disabled copy in the list - prefer live ones.
      const live = hits.filter(usable);
      return live.length ? live : hits;
    };
    // A filled zone's visible text becomes the tile name - its description
    // stays on the aria-label, so match both.
    const pickRows = (key) => allRows.filter((el) =>
      textOf(el).includes(key) || norm(el.getAttribute('aria-label') || '').includes(key));
    let tiles = pickTiles(src);
    let rows = pickRows(dst);
    if (!tiles.length || !rows.length) {
      // The model may swap source and target; accept either direction.
      const swappedTiles = pickTiles(dst);
      const swappedRows = pickRows(src);
      if (swappedTiles.length && swappedRows.length) {
        tiles = swappedTiles;
        rows = swappedRows;
      }
    }
    if (!tiles.length || !rows.length) continue;
    tiles.sort((a, b) => textOf(a).length - textOf(b).length);
    rows.sort((a, b) => textOf(a).length - textOf(b).length);
    const zone = rows[0].querySelector('.droppableContainer') || rows[0];
    const s = center(tiles[0], d);
    const z = center(zone, d);
    if (mode === 'click') {
      // Pick/drop widgets also take a click to lift, then a click to drop.
      return JSON.stringify({
        plan: [{act: 'click', x: s.x, y: s.y}, {act: 'click', x: z.x, y: z.y}],
        result: 'matched ' + src + ' -> ' + dst,
      });
    }
    return JSON.stringify({
      plan: [{act: 'drag', x: s.x, y: s.y, x2: z.x, y2: z.y}],
      result: 'matched ' + src + ' -> ' + dst,
    });
  }
  return 'not found: ' + src + ' -> ' + dst;
})()
"""
    return (
        script.replace("__SRC__", json.dumps(" ".join(source.casefold().split())))
        .replace("__DST__", json.dumps(" ".join(target.casefold().split())))
        .replace("__MODE__", json.dumps(mode))
    )


def _move_expression(source: str, target: str) -> str:
    """Script that drags an ordering-list item onto the item holding its slot."""
    script = """
(() => {
  const src = __SRC__;
  const dst = __DST__;
  const norm = (value) => (value || '').replace(/\\s+/g, ' ').trim().toLowerCase();
  if (!src || !dst) return 'refused';
""" + _DOC_TREE_JS + """
  const nodes = (root, selector) => {
    const found = [...root.querySelectorAll(selector)];
    root.querySelectorAll('*').forEach((el) => {
      if (el.shadowRoot) found.push(...nodes(el.shadowRoot, selector));
    });
    return found;
  };

  const textOf = (el) => norm(el.innerText || el.textContent || '');
  const pick = (items, key) => {
    let m = items.filter((el) => textOf(el) === key);
    if (!m.length) {
      m = items.filter((el) => {
        const t = textOf(el);
        return t.includes(key) || (t.length > 2 && key.startsWith(t));
      });
      m.sort((a, b) => textOf(a).length - textOf(b).length);
    }
    return m[0] || null;
  };

  for (const d of docs) {
    const doc = d.doc;
    const items = nodes(doc, '.choice-item[draggable=true], .choice-item').filter(
      (el) => el.offsetParent !== null
    );
    if (items.length < 2) continue;
    const tile = pick(items, src);
    const slot = pick(items, dst);
    if (!tile || !slot || tile === slot) continue;
    tile.scrollIntoView({block: 'nearest', inline: 'nearest'});
    slot.scrollIntoView({block: 'nearest', inline: 'nearest'});
    const a = tile.getBoundingClientRect();
    const b = slot.getBoundingClientRect();
    return JSON.stringify({
      plan: [{
        act: 'drag',
        x: d.ox + a.left + a.width / 2, y: d.oy + a.top + a.height / 2,
        x2: d.ox + b.left + b.width / 2, y2: d.oy + b.top + b.height / 2,
      }],
      result: 'moved ' + src + ' -> ' + dst,
    });
  }
  return 'not found';
})()
"""
    return (
        script.replace("__SRC__", json.dumps(" ".join(source.casefold().split())))
        .replace("__DST__", json.dumps(" ".join(target.casefold().split())))
    )


def _match_verify_expression(source: str, target: str) -> str:
    """True when a drop zone holds the dragged item."""
    script = """
(() => {
  const src = __SRC__;
  const dst = __DST__;
  const norm = (value) => (value || '').replace(/\\s+/g, ' ').trim().toLowerCase();
""" + _DOC_TREE_JS + """
  const zones = [];
  for (const d of docs) {
    zones.push(...d.doc.querySelectorAll('.match-row, .drop-zone, .droppableContainer'));
  }
  const placed = (rowKey, tileKey) => zones.some((row) => {
    const text = norm(row.innerText || '');
    if (!text.includes(rowKey)) return false;
    const zone = row.querySelector('.droppableContainer') || row;
    return zone && norm(zone.innerText || '').includes(tileKey);
  });
  if (placed(dst, src) || placed(src, dst)) return true;
  // If a zone still shows the target description, the tile should be inside
  // it - don't accept the tile sitting in some other zone.
  if (zones.some((row) => norm(row.innerText || '').includes(dst))) return false;
  // The zone may drop its description once filled, and may hold a copy of the
  // tile while the original stays disabled in the list - placed when ANY
  // matching tile sits inside a zone.
  for (const d of docs) {
    const tiles = [...d.doc.querySelectorAll('.label-box, [draggable=true], .choice-item')];
    if (tiles.some((el) => {
      const t = norm(el.innerText || el.textContent || '');
      const aria = norm(el.getAttribute('aria-label') || '');
      return (t === src || t.includes(src) || aria.startsWith(src))
        && el.closest('.drop-zone, .match-row, .droppableContainer');
    })) return true;
  }
  return false;
})()
"""
    return (
        script.replace("__SRC__", json.dumps(" ".join(source.casefold().split())))
        .replace("__DST__", json.dumps(" ".join(target.casefold().split())))
    )


def _run_one(session: CdpSession, verb: str, argument: str) -> str:
    verb = verb.strip().lower()
    argument = argument.strip()
    if verb == "navigate":
        if not argument.startswith(("http://", "https://")) or len(argument) > 2000:
            return "navigate skipped"
        try:
            session.call("Page.navigate", {"url": argument})
        except CdpError:
            expression = f"location.assign({json.dumps(argument)})"
            session.call("Runtime.evaluate", {"expression": expression, "returnByValue": True})
        return "navigated"
    if verb == "scroll":
        direction = "up" if argument.lower().startswith("up") else "down"
        delta = -700 if direction == "up" else 700
        session.call(
            "Runtime.evaluate",
            {"expression": f"window.scrollBy(0, {delta})", "returnByValue": True},
        )
        return f"scrolled {direction}"
    if verb == "press":
        key = (argument or "enter").strip()[:40] or "enter"
        session.call(
            "Runtime.evaluate",
            {
                "expression": "(() => { const el = window.__agentHoyField; if (el && el.focus) el.focus(); })()",
                "returnByValue": True,
            },
        )
        params = _key_event_params(key)
        session.call("Input.dispatchKeyEvent", {"type": "keyDown", **params})
        session.call("Input.dispatchKeyEvent", {"type": "keyUp", **params})
        return f"pressed {key}"
    if verb == "type":
        # "type: <sentence words> | <text>" - an anchored blank behaves like
        # choose on a text field; an unanchored type goes to the live field.
        if "|" in argument:
            return _run_one(session, "choose", argument)
        text = argument[:500]
        expression = (
            "(() => {"
            + _DOC_TREE_JS +
            " const editable = (e) => !!(e && e.matches && e.matches('input:not([type=checkbox]):not([type=radio]):not([type=button]):not([type=submit]):not([type=hidden]):not([type=file]), textarea, [contenteditable=true]'));"
            " let el = editable(document.activeElement) ? document.activeElement : null;"
            " if (!el && editable(window.__agentHoyField)) el = window.__agentHoyField;"
            " const textSel = 'input[type=\"text\"], input[type=\"search\"], input[type=\"number\"], input[type=\"email\"], input[type=\"url\"], input[type=\"tel\"], input:not([type]), textarea';"
            " if (!el) {"
            "   for (const d of docs) {"
            "     const f = [...d.doc.querySelectorAll(textSel)].find(e => !e.disabled && !e.readOnly && e.getClientRects().length);"
            "     if (f) { el = f; break; }"
            "   }"
            " }"
            f" const text = {json.dumps(text)};"
            " if (!el) return 'no field';"
            " const d = docs.find(x => x.doc === el.ownerDocument) || {ox: 0, oy: 0};"
            " if ('value' in el) el.value = '';"
            " el.scrollIntoView({block: 'center', inline: 'center'});"
            " const r = el.getBoundingClientRect();"
            " return JSON.stringify({plan: [{act: 'type', x: d.ox + r.left + r.width / 2, y: d.oy + r.top + r.height / 2, text: text}], result: 'typed'});"
            "})()"
        )
        result = session.call("Runtime.evaluate", {"expression": expression, "returnByValue": True})
        raw = str((result.get("result") or {}).get("value") or "typed")
        planned = _run_plan(session, raw)
        return planned[0] if planned else raw
    if verb == "move":
        parts = re.split(r"\s*(?:->|=>|\|)\s*", argument, maxsplit=1)
        if len(parts) != 2 or not all(part.strip() for part in parts):
            return "refused"
        result = session.call(
            "Runtime.evaluate",
            {
                "expression": _move_expression(parts[0].strip(), parts[1].strip()),
                "returnByValue": True,
            },
        )
        raw = str((result.get("result") or {}).get("value") or "not found")
        planned = _run_plan(session, raw)
        return planned[0] if planned else raw
    if verb == "match":
        parts = re.split(r"\s*(?:->|=>|\|)\s*", argument, maxsplit=1)
        if len(parts) != 2 or not all(part.strip() for part in parts):
            return "refused"
        source, target = parts[0].strip(), parts[1].strip()
        native_dnd = _native_dnd_probe(session)
        for attempt in range(3):
            if native_dnd:
                note = _eval_dnd(session, source, target)
            elif attempt != 1:
                note = _two_phase_drag(session, source, target)
            else:
                result = session.call(
                    "Runtime.evaluate",
                    {
                        "expression": _match_expression(source, target, mode="click"),
                        "returnByValue": True,
                    },
                )
                raw = str((result.get("result") or {}).get("value") or "not found")
                planned = _run_plan(session, raw)
                note = planned[0] if planned else raw
            if not note.startswith("matched"):
                return note
            time.sleep(0.4)
            check = session.call(
                "Runtime.evaluate",
                {"expression": _match_verify_expression(source, target), "returnByValue": True},
            )
            if (check.get("result") or {}).get("value"):
                return note
            note = "not placed"
        return note
    if verb == "choose":
        if not CHOOSE_ENABLED:
            return "choose is off"
        parsed = parse_choose(argument)
        if parsed is None:
            return "refused"
        anchor, answer = parsed
        call_id = str(int(time.time() * 1000))
        text_result = "not found"
        for _ in range(2):
            result = session.call(
                "Runtime.evaluate",
                {
                    "expression": _choose_expression(anchor, answer, call_id),
                    "returnByValue": True,
                },
            )
            if result.get("exceptionDetails"):
                detail = result.get("exceptionDetails") or {}
                return str(detail.get("text") or "choose failed")[:160]
            raw = str((result.get("result") or {}).get("value") or "not found")
            planned = _run_plan(session, raw)
            if planned is None:
                return raw
            text_result, repick = planned
            if not repick:
                return text_result
            time.sleep(0.6)
        return text_result
    if verb == "advance":
        time.sleep(0.8)
        expression = (
            "(() => {"
            f" const wanted = {json.dumps(argument.casefold())};"
            + _DOC_TREE_JS +
            " const cands = [];"
            " for (const d of docs) {"
            "   for (const b of d.doc.querySelectorAll('button, [role=\"button\"], input[type=\"submit\"]')) {"
            "     if (!b.disabled && b.getClientRects().length && (b.ownerDocument.defaultView || window).getComputedStyle(b).visibility !== 'hidden') cands.push({el: b, d});"
            "   }"
            " }"
            " const name = (b) => (b.innerText || b.value || b.getAttribute('aria-label') || '').replace(/\\s+/g, ' ').trim();"
            " const hit = (c) => {"
            "   c.el.scrollIntoView({block: 'center', inline: 'center'});"
            "   const r = c.el.getBoundingClientRect();"
            "   return JSON.stringify({plan: [{act: 'click', x: c.d.ox + r.left + r.width / 2, y: c.d.oy + r.top + r.height / 2}], result: 'advanced: ' + name(c.el)});"
            " };"
            " if (wanted) {"
            "   const c = cands.find(x => name(x.el).toLowerCase().includes(wanted));"
            "   if (c) return hit(c);"
            " }"
            # Check/verify the current answer before moving on. A bare advance
            # must never fire a whole-assignment submit - the model can still
            # name one explicitly (advance: submit) if it truly means it.
            " const pats = [/^high$/i, /^medium$/i, /^low$/i, /confidence/i, /check|verify|confirm/i, /next|continue|proceed/i];"
            " for (const p of pats) {"
            "   const c = cands.find(x => p.test(name(x.el)) && !/time\\s*check/i.test(name(x.el)));"
            "   if (c) return hit(c);"
            " }"
            " return 'nothing to advance';"
            "})()"
        )
        result = session.call("Runtime.evaluate", {"expression": expression, "returnByValue": True})
        raw = str((result.get("result") or {}).get("value") or "nothing to advance")
        planned = _run_plan(session, raw)
        return planned[0] if planned else raw
    if verb == "click":
        label = argument[:200]
        expression = (
            "(() => {"
            f" const needle = {json.dumps(label.casefold())};"
            " if (!needle) return 'missing label';"
            + _DOC_TREE_JS +
            " for (const d of docs) {"
            "   const nodes = d.doc.querySelectorAll('a,button,input,textarea,select,label,[role=\"button\"],[role=\"link\"]');"
            "   for (const node of nodes) {"
            "     if (!node.getClientRects().length || (node.ownerDocument.defaultView || window).getComputedStyle(node).visibility === 'hidden') continue;"
            "     const name = (node.innerText || node.value || node.getAttribute('aria-label') || node.getAttribute('placeholder') || '').replace(/\\s+/g, ' ').trim().toLowerCase();"
            "     if (name.includes(needle)) {"
            "       window.__agentHoyField = node;"
            "       node.scrollIntoView({block: 'center', inline: 'center'});"
            "       const r = node.getBoundingClientRect();"
            "       return JSON.stringify({plan: [{act: 'click', x: d.ox + r.left + r.width / 2, y: d.oy + r.top + r.height / 2}], result: 'clicked'});"
            "     }"
            "   }"
            " }"
            " return 'not found';"
            "})()"
        )
        result = session.call("Runtime.evaluate", {"expression": expression, "returnByValue": True})
        raw = str((result.get("result") or {}).get("value") or "clicked")
        planned = _run_plan(session, raw)
        return planned[0] if planned else raw
    return ""
