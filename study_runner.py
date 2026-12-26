# Drive the attached Connect tab through the study guide without the GUI.
#
# Replicates the rapid-fire guide turn from main.py: attach to the debug tab,
# read the page, ask the model for the answer, run the actions, repeat.
# When the model is unsure or a question is beaten, the run halts and waits
# for a reply written into study_hint.txt - replies are kept as context for
# the rest of the run.
# Usage: .venv/Scripts/python.exe study_runner.py [max_turns]

import os
import re
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass

from metrics import TurnTimer

PAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runner_pages")

from assist_mode import RAPID_FIRE_MAX_OUTPUT_TOKENS, guide_instructions
from browser_bridge import (
    adjust_actions_for_feedback,
    burned_choices,
    entry_arguments,
    feedback_state,
    list_pages,
    question_key,
    read_page,
    run_actions,
    wrong_choices_note,
)
from image_payload import prepare_encoded
from memory_store import split_guide_reply
from openai_config import openai_config
from openai_integration import openai_analyzer
from screen_ocr import ocr_png

UTTERANCE = (
    "Answer the question on the page, then press the page's check control "
    "(such as 'Check my work'). On a correct-answer feedback page, press the "
    "next control to move on. On an incorrect-answer feedback page, click "
    "Return to Question and pick a different answer. Do not submit the "
    "whole assignment."
)

MAX_TURNS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
STALL_MAX = 4
HINT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "study_hint.txt")
# Day-scoped notes file: loaded into context every turn, archived on disk.
# A new date means a fresh file, so old notes never bloat the prompt.
NOTES_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    f"study_notes_{time.strftime('%Y%m%d')}.txt",
)


def load_notes() -> list[str]:
    try:
        with open(NOTES_FILE, "r", encoding="utf-8") as handle:
            return [line.strip() for line in handle if line.strip()]
    except OSError:
        return []


def save_note(note: str) -> None:
    try:
        with open(NOTES_FILE, "a", encoding="utf-8") as handle:
            handle.write(note.strip() + "\n")
    except OSError:
        pass
HINT_WAIT_S = 300


def poll_hint(timeout: float = HINT_WAIT_S) -> str:
    """Wait for the user's reply dropped into study_hint.txt. '' on timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with open(HINT_FILE, "r", encoding="utf-8") as handle:
                content = handle.read().strip()
        except OSError:
            content = ""
        if content:
            try:
                os.remove(HINT_FILE)
            except OSError:
                pass
            return content
        time.sleep(2)
    return ""


def drain_hint() -> str:
    return poll_hint(timeout=0.1)


def connect_websocket() -> str:
    # Prefer the assignment player itself (a "Question N - ..." tab on ezto)
    # over other McGraw-Hill pages like the to-do list or a landing page.
    best = ("", "")
    for target in list_pages(9222):
        url = str(target.get("url") or "")
        title = str(target.get("title") or "")
        if not target.get("webSocketDebuggerUrl"):
            continue
        if "ezto.mheducation.com" in url and title.lower().startswith("question"):
            return target["webSocketDebuggerUrl"], title
        if ("mheducation.com" in url or "connect" in title.lower()) and not best[0]:
            best = (target["webSocketDebuggerUrl"], title)
    return best


def question_total(text: str) -> int:
    match = re.search(r"of\s+(\d+)\s+Total", text)
    if match:
        return int(match.group(1))
    match = re.search(r"Question\s+\d+\s+of\s+(\d+)", text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return 0


def question_number(text: str) -> int:
    match = re.search(r"(\d+)\s+of\s+\d+\s+Total", text)
    if match:
        return int(match.group(1))
    match = re.search(r"Question\s+(\d+)\s+of\s+\d+", text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    match = re.search(r"Item\s+(\d+)\b", text)
    if match:
        return int(match.group(1))
    return 0


def main() -> int:
    if not openai_analyzer.is_available():
        print("Model client is not available - check ai_provider_keys.txt")
        return 1
    print(f"model: {openai_config.model}")

    pending: list[str] = []
    wrong_map: dict[str, list[str]] = {}
    user_notes: list[str] = []
    last_notes = ""
    last_key = ""
    stall = 0
    answered = set()
    retry_pending = 0

    for turn in range(1, MAX_TURNS + 1):
        ws, title = connect_websocket()
        if not ws:
            print("No Connect tab found on the debug port")
            return 1
        try:
            text, url, png, too_large = read_page(ws, include_image=True)
        except Exception as exc:
            print(f"[{turn}] could not read page: {exc}")
            time.sleep(2)
            continue

        key = " ".join(text.split())
        # Volatile fragments (a live countdown changes every read and would
        # keep the stall detector from ever firing).
        key = re.sub(r"(?i)time remaining[^.]*", "", key)
        key = re.sub(r"\b\d{2}:\d{2}:\d{2}\b", "", key)
        stall = stall + 1 if key == last_key else 0
        last_key = key

        # Keep the page text of every turn so a stuck spot can be reviewed
        # without the live tab.
        try:
            os.makedirs(PAGES_DIR, exist_ok=True)
            with open(
                os.path.join(PAGES_DIR, f"turn_{turn:03d}.txt"), "w", encoding="utf-8"
            ) as handle:
                handle.write(f"turn={turn} url={url}\n{text}")
        except OSError:
            pass

        qnum = question_number(text)
        total = question_total(text)
        feedback = feedback_state(text)
        if feedback == "incorrect":
            retry_pending = qnum
        elif feedback == "correct":
            retry_pending = 0
        tag = f"Q{qnum}" if qnum else "?"
        print(f"[{turn}] {tag} feedback={feedback or '-'} stall={stall} title={title[:50]!r}")

        if stall >= STALL_MAX:
            print(f"STALL: page unchanged {stall} turns in a row, stopping")
            return 2
        if qnum and feedback == "correct":
            answered.add(qnum)
        if total and qnum > total:
            print("Past the last question")
            return 0
        if feedback == "correct" and total and qnum == total:
            print(f"Question {total} answered correctly - all {total} done")
            return 0
        # Everything is already entered - zones filled, an option selected, or
        # a field typed. Verify directly instead of asking the model to redo it.
        # Exception: after an incorrect verdict + Return to question, the
        # fields still hold the WRONG answers - the model must re-plan.
        work_done = (
            retry_pending != qnum
        ) and (
            ("Drop zone:" in text and "Empty drop zone" not in text)
            or re.search(r"(?im)^Radio \[x\]", text) is not None
            or (
                re.search(r"(?im)^Input: [^(]", text) is not None
                and "Input: (empty)" not in text
            )
            or (
                "Select:" in text
                and "[x] (Click to select)" not in text
                and "[x] No answer" not in text
            )
            # Toggle-button choices (True/False) show their state as a
            # ", selected" / ", unselected" line in the Buttons list.
            or re.search(r"(?im)^, selected\s*$", text) is not None
        )
        if total and qnum == total and work_done:
            # On the last item a bare advance can only mean verify - there is
            # no Next and Submit is off-limits. If nothing verifies, stop and
            # leave the final Submit decision to the user.
            print("  last item, work entered -> verify or stop")
            note = run_actions(ws, [("advance", "")])
            print(f"  -> {note}")
            if "nothing to advance" in note or not re.search(
                r"check|verify|confirm", note, re.IGNORECASE
            ):
                print(f"Reached last question ({qnum}/{total}) - Submit is yours")
                return 0
            time.sleep(1.5)
            continue
        if feedback == "correct":
            # Already verified - just move forward. No model call, no re-answer.
            print("  already correct -> advance")
            print(run_actions(ws, [("advance", "next")]))
            time.sleep(1.5)
            continue
        if work_done:
            print("  work already entered -> check")
            print(run_actions(ws, [("advance", "")]))
            time.sleep(1.5)
            continue

        image = None
        if png and not too_large:
            try:
                prepared = prepare_encoded(png, openai_config.model)
                if not prepared.resized:
                    image = (prepared.data, prepared.mime, prepared.detail)
            except Exception as exc:
                print(f"  image prep failed: {exc}")

        qkey = question_key(text)
        wrong_known = list(wrong_map.get(qkey, []))
        for burned in burned_choices(text):
            if burned not in wrong_known:
                wrong_known.append(burned)
        utterance = drain_hint() or UTTERANCE
        if utterance != UTTERANCE:
            save_note(utterance)
            print(f"  user note: {utterance}")
        user_notes = load_notes()
        capture_note = "Attached Edge tab (headless driver)."
        note = wrong_choices_note(wrong_known)
        if note:
            capture_note = f"{capture_note} {note}"
        if user_notes:
            capture_note += " Things the user told you: " + " | ".join(user_notes)
        if last_notes:
            capture_note += " Results of your last actions: " + last_notes
        screen_text = ocr_png(image[0]) if image else ""

        timer = TurnTimer("runner")
        timer.start("model")
        started = time.time()
        ai_content, cost = openai_analyzer.generate_screen_guide(
            utterance,
            capture_note,
            image=image,
            page_text=text,
            screen_text=screen_text,
            instructions=guide_instructions(True, False, False, False, True),
            max_output_tokens=RAPID_FIRE_MAX_OUTPUT_TOKENS,
        )
        timer.stop(f"${cost:.4f}")
        print(f"  model ({time.time()-started:.1f}s, ${cost:.4f}): {ai_content!r}")
        if not ai_content or ai_content.startswith("OpenAI API error"):
            time.sleep(2)
            continue

        spoken, _mem, actions, _files = split_guide_reply(ai_content)
        if not actions and spoken and "not sure" not in spoken.casefold():
            actions = [
                ("choose", line.strip())
                for line in spoken.splitlines()
                if line.strip()
            ]
        actions, pending, wrong = adjust_actions_for_feedback(
            feedback, actions, pending, wrong_known
        )
        if wrong:
            wrong_map[qkey] = wrong
        else:
            wrong_map.pop(qkey, None)
        if (
            actions
            and feedback != "incorrect"
            and not any(verb in ("advance", "click") for verb, _ in actions)
        ):
            # The model entered an answer but named no button - press the
            # page's verify control. Never append when it named a button:
            # a bare advance on a feedback view would hit Next blindly.
            actions.append(("advance", ""))
        entries = entry_arguments(actions)
        if entries and feedback != "incorrect":
            pending = entries

        unsure = "not sure" in " ".join(spoken.casefold().split())
        gave_up = not feedback and len(wrong) >= 3 and actions == [("advance", "next")]
        if unsure or gave_up:
            question = (
                "I'm not sure about this one"
                if unsure
                else f"This question beat me - {', '.join(wrong[:6]) or 'several answers'} were marked incorrect"
            )
            print(f"  NEED INPUT: {question}. What should I answer? ('skip' to move on)")
            print(f"  -> write your reply into {os.path.basename(HINT_FILE)}")
            print(f"  -> (lasting hints go in {os.path.basename(NOTES_FILE)})")
            if png:
                try:
                    shot = os.path.join(PAGES_DIR, f"turn_{turn:03d}.png")
                    with open(shot, "wb") as handle:
                        handle.write(png)
                    print(f"  -> screenshot: {shot}")
                except OSError:
                    pass
            hint = poll_hint()
            if hint:
                save_note(hint)
                user_notes.append(hint)
                if re.search(r"^\s*(skip|move on|next)\b", hint, re.IGNORECASE):
                    actions = [("advance", "next")]
                else:
                    # Next turn the model maps their words to the exact option.
                    actions = []
            elif gave_up:
                actions = [("advance", "next")]

        if not actions:
            last_notes = ""
            print("  no actions this turn")
            timer.finish(f"Q{qnum or '?'} feedback={feedback or '-'} idle")
            time.sleep(2)
            continue
        print(f"  actions: {actions}")
        timer.start("actions")
        note = run_actions(ws, actions)
        timer.stop()
        last_notes = note
        print(f"  -> {note}")
        timer.finish(f"Q{qnum or '?'} feedback={feedback or '-'} {note[:80]}")
        if png and re.search(
            r"not found|not placed|failed|refused|need a sentence", note, re.IGNORECASE
        ):
            try:
                with open(
                    os.path.join(PAGES_DIR, f"turn_{turn:03d}.png"), "wb"
                ) as handle:
                    handle.write(png)
            except OSError:
                pass
        time.sleep(2.0)

    print(f"Reached turn limit; answered {len(answered)} questions")
    return 2


if __name__ == "__main__":
    sys.exit(main())
