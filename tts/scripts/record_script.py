#!/usr/bin/env python3
"""Sentence-by-sentence recording prompter for the corpus scripts.

Shows one sentence at a time and captures each take straight to a correctly
named 48 kHz / 24-bit / mono WAV, so a script ID and its audio can never drift
apart — the filename is derived from the script, not typed. Resumes where the
previous session stopped, so the corpus can be recorded across many sittings.

Captures through PortAudio (sounddevice) rather than ffmpeg: ffmpeg's
avfoundation audio input dropped samples at ~15 broadband clicks per second on
this machine, on both the USB and the built-in mic. PortAudio talks to
CoreAudio directly and reports overflows explicitly, so a glitched take is
caught at record time instead of being discovered later in the training data.

Requires: pip3 install --user sounddevice soundfile

Format is fixed in code rather than set in a GUI, so every take in every
session is byte-format identical — cross-session drift in sample rate or bit
depth would otherwise become a confound the model learns.

Usage:
    python3 scripts/record_script.py --list-devices
    python3 scripts/record_script.py base --device 2 --level-test
    python3 scripts/record_script.py base --device 2
    python3 scripts/record_script.py domain --device 2
    python3 scripts/record_script.py base --device 2 --missing-only

Keys during a session:
    space  start / stop the take      p  play back the last take
    r      re-record this sentence    n  add a deviation note
    s      skip this sentence         b  back one sentence
    q      quit (resume here later)
"""
import argparse
import contextlib
import datetime
import re
import select
import shutil
import subprocess
import sys
import termios
import textwrap
import threading
import time
import tty
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 48000
SUBTYPE = "PCM_24"
BLOCKSIZE = 1024

# Peak thresholds for the post-take warning. Aim between them; the plan applies
# one global gain pass later (KTD16), not per-clip normalization, so a
# consistent level across the corpus matters more than a hot one.
PEAK_CLIP_DB = -1.0
PEAK_QUIET_DB = -30.0

SETS = {
    "base": ("data/recording_script_base.txt", "data/recordings/base", "base"),
    "domain": ("data/recording_script_domain.txt", "data/recordings/domain", "dom"),
    "targeted": ("data/recording_script_targeted.txt", "data/recordings/targeted", "tgt"),
}

LINE_RE = re.compile(r"^(\d{4})\|([^|]*)\|(.*)$")

CLEAR = "\033[2J\033[H"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RESET = "\033[0m"


def parse_script(path):
    """Parse `NNNN|category|sentence` lines, ignoring comments and blanks."""
    items = []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = LINE_RE.match(line)
        if not m:
            raise SystemExit(f"{path}:{lineno}: cannot parse: {line!r}")
        items.append({"id": m.group(1), "category": m.group(2), "text": m.group(3).strip()})
    ids = [i["id"] for i in items]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: duplicate ids in script")
    return items


def list_devices():
    """Print PortAudio input device indices.

    These are NOT the numbers ffmpeg's avfoundation reports — take the index
    from here, not from `ffmpeg -list_devices`.
    """
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            api = sd.query_hostapis(d["hostapi"])["name"]
            print(f"  [{i}] {d['name']}  channels={d['max_input_channels']}"
                  f"  default_sr={int(d['default_samplerate'])}  ({api})")


def device_info(index):
    try:
        return sd.query_devices(index)
    except Exception as exc:
        raise SystemExit(f"device {index} unavailable: {exc}")


def device_name(index):
    return device_info(index)["name"]


_COOKED_TERM = None


@contextlib.contextmanager
def raw_terminal():
    """Single-keypress mode. cbreak rather than raw, so Ctrl-C still works."""
    global _COOKED_TERM
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    _COOKED_TERM = old
    try:
        tty.setcbreak(fd)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        _COOKED_TERM = None


@contextlib.contextmanager
def raw_restored():
    """Temporarily return to line mode so input() can read a typed note."""
    fd = sys.stdin.fileno()
    cbreak = termios.tcgetattr(fd)
    try:
        if _COOKED_TERM is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, _COOKED_TERM)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, cbreak)


def flush_input():
    """Drop keystrokes buffered while a take was finishing or a clip played.

    Without this, the space that stops a take can be read a second time by the
    next wait_key(), starting an unintended take. That records the wrong
    sentence under the next ID and silently shifts every sentence after it —
    the misalignment this tool exists to prevent.
    """
    try:
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    except (termios.error, ValueError):
        pass


def wait_key(timeout=None):
    """Return one keypress, or None if `timeout` elapsed first."""
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    if ready:
        return sys.stdin.read(1)
    return None


def capture(device, channel, stop_when):
    """Record until stop_when() returns. Returns (audio, stop_value, statuses)."""
    info = device_info(device)
    nch = int(info["max_input_channels"])
    if nch < 1:
        raise SystemExit(f"device {device} ({info['name']}) has no input channels")
    if channel >= nch:
        raise SystemExit(f"device {device} has {nch} channel(s); --channel {channel} is out of range")

    blocks = []
    statuses = []
    first = threading.Event()

    def callback(indata, frames, time_info, status):
        if status:
            statuses.append(str(status))
        # One channel, not a downmix: this mic presents a partly out-of-phase
        # stereo pair, and averaging it cancelled ~18 dB of signal away.
        blocks.append(indata[:, channel].copy())
        first.set()

    stream = sd.InputStream(
        device=device, channels=nch, samplerate=SAMPLE_RATE,
        dtype="float32", blocksize=BLOCKSIZE, callback=callback,
    )
    with stream:
        if not first.wait(timeout=5.0):
            raise SystemExit("no audio arrived from the device within 5s")
        stop_value = stop_when()

    audio = np.concatenate(blocks) if blocks else np.zeros(0, dtype="float32")
    return audio, stop_value, statuses


def analyse(audio):
    """Return (duration_s, peak_dbfs, rms_dbfs) for a float32 mono array."""
    if audio.size == 0:
        return 0.0, float("-inf"), float("-inf")
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
    to_db = lambda v: 20.0 * float(np.log10(v)) if v > 0 else float("-inf")
    return audio.size / SAMPLE_RATE, to_db(peak), to_db(rms)


_PROBE_CACHE = {}


def probe(path):
    """Return (duration_s, peak_dbfs) for a recorded take, cached on mtime."""
    try:
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        return 0.0, None
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    try:
        audio, _ = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        return 0.0, None
    if audio.ndim > 1:
        audio = audio[:, 0]
    duration, peak, _ = analyse(audio)
    _PROBE_CACHE[key] = (duration, peak)
    return duration, peak


def level_advice(peak):
    if peak == float("-inf") or peak < -60:
        return RED, ("Effectively silent — check the mic's mute switch and gain knob, "
                     "and that --device names the right input.")
    if peak > PEAK_CLIP_DB:
        return RED, "Too hot. Lower the gain until peaks land near -9 dBFS."
    if peak < PEAK_QUIET_DB:
        return YELLOW, "Too quiet. Raise the gain until peaks land near -9 dBFS."
    return GREEN, "Good level. Leave the gain untouched for the whole corpus."


def record_take(device, out_path, channel=0):
    """Record until a key is pressed. Returns (stop_key, dropout_count)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def stop_when():
        started = time.time()
        flush_input()
        key = None
        print(f"  {RED}● REC{RESET}  ", end="", flush=True)
        while key is None:
            key = wait_key(0.2)
            print(f"\r  {RED}● REC{RESET}  {time.time() - started:5.1f}s   ", end="", flush=True)
        return key

    audio, stop_key, statuses = capture(device, channel, stop_when)
    print()
    sf.write(str(out_path), audio, SAMPLE_RATE, subtype=SUBTYPE)
    flush_input()
    return stop_key, len(statuses)


def level_test(device, seconds, channel=0):
    """Record a fixed-length take so gain can be set before the session."""
    info = device_info(device)
    print(f"Recording {seconds}s from [{device}] {info['name']} — speak at your reading volume.\n")

    def stop_when():
        for remaining in range(seconds, 0, -1):
            print(f"\r  {RED}● REC{RESET}  {remaining}s left ", end="", flush=True)
            time.sleep(1)
        return None

    audio, _, statuses = capture(device, channel, stop_when)
    print("\r" + " " * 40)

    duration, peak, rms = analyse(audio)
    peak_s = "-inf" if peak == float("-inf") else f"{peak:+.1f}"
    rms_s = "-inf" if rms == float("-inf") else f"{rms:+.1f}"
    print(f"  captured {duration:.2f}s, peak {peak_s} dBFS, RMS {rms_s} dBFS")
    colour, message = level_advice(peak)
    print(f"  {colour}{message}{RESET}")

    if statuses:
        print(f"  {RED}{len(statuses)} dropout(s) reported by PortAudio:{RESET} {statuses[0]}")
        print("    Close other audio apps, or raise BLOCKSIZE in this script.")
    else:
        print(f"  {GREEN}No dropouts reported — capture stream is clean.{RESET}")

    tmp = Path(".level_test.wav")
    sf.write(str(tmp), audio, SAMPLE_RATE, subtype=SUBTYPE)
    print(f"\n  Listen back: afplay {tmp}")


def log_session(out_dir, prefix, device, recorded, started_at):
    """Append the session's setup so it can be reproduced at the next sitting."""
    path = out_dir / "session_log.txt"
    with path.open("a") as f:
        f.write(
            "{}\t{}\tdevice={} ({})\t{} Hz / 24-bit / mono\trecorded={}\tduration={}\n".format(
                started_at.strftime("%Y-%m-%d %H:%M"), prefix, device, device_name(device),
                SAMPLE_RATE, recorded, str(datetime.datetime.now() - started_at).split(".")[0],
            )
        )


def log_note(out_dir, item, note):
    path = out_dir / "deviations.tsv"
    new = not path.exists()
    with path.open("a") as f:
        if new:
            f.write("id\tcategory\tscript_text\tnote\n")
        f.write("{}\t{}\t{}\t{}\n".format(item["id"], item["category"], item["text"], note))


def draw(item, idx, items, done, out_path, status, next_item):
    cols = shutil.get_terminal_size((80, 24)).columns
    width = min(78, max(40, cols - 4))
    print(CLEAR, end="")
    print(f"{DIM}{'-' * width}{RESET}")
    # Show the script id and the exact output filename, not just a position
    # counter: position and id diverge as soon as --category filters or the
    # script is edited, and the id is what cross-references the script file.
    print("  {}{}{}  {}script id {}{}   {}[{}/{}] · recorded {} · {} left{}".format(
        BOLD, out_path.name, RESET, DIM, item["id"], RESET,
        DIM, idx + 1, len(items), done, len(items) - done, RESET))
    print(f"  {DIM}{item['category']}{RESET}")
    print(f"{DIM}{'-' * width}{RESET}\n")
    for line in textwrap.wrap(item["text"], width=width - 4) or [""]:
        print(f"  {BOLD}{line}{RESET}")
    print()
    if next_item is not None:
        nxt = textwrap.shorten(next_item["text"], width=width - 10, placeholder=" …")
        print(f"  {DIM}next: {nxt}{RESET}")
    print()
    if out_path.exists():
        duration, peak = probe(out_path)
        flag = ""
        if peak is not None and peak > PEAK_CLIP_DB:
            flag = f"  {RED}CLIPPING{RESET}"
        elif peak is not None and peak < PEAK_QUIET_DB:
            flag = f"  {YELLOW}very quiet{RESET}"
        peak_s = "-inf" if peak in (None, float("-inf")) else f"{peak:+.1f}"
        print(f"  {GREEN}✓{RESET} {out_path.name}  {duration:.2f}s  peak {peak_s} dBFS{flag}")
    else:
        print(f"  {DIM}not recorded{RESET}")
    if status:
        print(f"\n  {status}")
    print(f"\n{DIM}  space rec/stop · r retake · p play · n note · s skip · b back · q quit{RESET}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", nargs="?", choices=sorted(SETS), help="which recording script to run")
    ap.add_argument("--script", type=Path, help="override the script path")
    ap.add_argument("--out-dir", type=Path, help="override the output directory")
    ap.add_argument("--prefix", help="override the filename prefix")
    ap.add_argument("--device", type=int, default=None, help="PortAudio input device index")
    ap.add_argument("--channel", type=int, default=0,
                    help="which input channel to keep; averaging a partly out-of-phase "
                         "stereo pair cancels signal, so one channel is taken, not mixed")
    ap.add_argument("--list-devices", action="store_true", help="list input devices and exit")
    ap.add_argument("--level-test", action="store_true", help="record a short take to set gain, then exit")
    ap.add_argument("--level-test-seconds", type=int, default=6)
    ap.add_argument("--start", metavar="ID",
                    help="begin at this script id (e.g. --start 0001), overwriting as you go")
    ap.add_argument("--redo", action="store_true", help="start at the first sentence, not the first unrecorded one")
    ap.add_argument("--category", help="only run sentences in this category")
    ap.add_argument("--missing-only", action="store_true",
                    help="only visit sentences with no recording yet, skipping recorded ones")
    args = ap.parse_args()

    if args.list_devices:
        print("PortAudio input devices:")
        list_devices()
        return

    if args.device is None:
        raise SystemExit("--device is required (see --list-devices)")

    if args.level_test:
        level_test(args.device, args.level_test_seconds, args.channel)
        return

    if args.set:
        script_s, out_s, prefix_s = SETS[args.set]
        script = args.script or Path(script_s)
        out_dir = args.out_dir or Path(out_s)
        prefix = args.prefix or prefix_s
    else:
        if not (args.script and args.out_dir and args.prefix):
            raise SystemExit("give a set (base/domain), or all of --script --out-dir --prefix")
        script, out_dir, prefix = args.script, args.out_dir, args.prefix

    items = parse_script(script)
    if args.category:
        items = [i for i in items if i["category"] == args.category]
        if not items:
            raise SystemExit(f"no sentences in category {args.category!r}")
    out_dir.mkdir(parents=True, exist_ok=True)

    def path_for(item):
        return out_dir / f"{prefix}_{item['id']}.wav"

    # Filling gaps (e.g. after deleting clipped takes) must not walk through and
    # offer to overwrite the takes in between, so drop recorded sentences up front.
    if args.missing_only:
        items = [i for i in items if not path_for(i).exists()]
        if not items:
            print(f"No missing sentences in {out_dir}.")
            return

    already = sum(1 for i in items if path_for(i).exists())

    idx = 0
    if args.start:
        matches = [n for n, i in enumerate(items) if i["id"] == args.start.zfill(4)]
        if not matches:
            raise SystemExit(f"script id {args.start!r} is not in {script}")
        idx = matches[0]
    elif not args.redo:
        while idx < len(items) and path_for(items[idx]).exists():
            idx += 1
        if idx >= len(items):
            print(f"All {len(items)} sentences already recorded in {out_dir}.")
            print("Use --redo to start over, or --start ID to jump to one sentence.")
            return

    # Say out loud where this session begins. Silently skipping recorded
    # sentences is right for resuming, and wrong (and easy to miss) when the
    # intent was to re-record them.
    if already:
        print(f"{already} of {len(items)} already recorded in {out_dir}.")
        print(f"Starting at {path_for(items[idx]).name} (script id {items[idx]['id']}).")
        if not (args.redo or args.start) and already:
            print("To re-record earlier sentences instead: --redo, or --start <id>.")
        print("\nPress any key to begin, or Ctrl-C to abort.")
        with raw_terminal():
            wait_key()

    started_at = datetime.datetime.now()
    recorded_this_session = 0
    status = ""

    with raw_terminal():
        while True:
            if idx >= len(items):
                status = f"{GREEN}End of script.{RESET}"
                idx = len(items) - 1
            item = items[idx]
            out_path = path_for(item)
            done = sum(1 for i in items if path_for(i).exists())
            nxt = items[idx + 1] if idx + 1 < len(items) else None
            draw(item, idx, items, done, out_path, status, nxt)
            status = ""

            key = wait_key()
            if key is None:
                continue

            if key == " ":
                stop_key, dropouts = record_take(args.device, out_path, args.channel)
                recorded_this_session += 1
                duration, _ = probe(out_path)
                if stop_key == "r":
                    out_path.unlink(missing_ok=True)
                    status = "Discarded — press space to record it again."
                elif duration < 0.3:
                    status = f"{RED}Take was {duration:.2f}s — too short to be real. Press r to redo.{RESET}"
                elif dropouts:
                    status = f"{RED}{dropouts} dropout(s) in this take — press r and record it again.{RESET}"
                else:
                    idx += 1
            elif key == "r":
                if out_path.exists():
                    out_path.unlink()
                    status = "Deleted — press space to re-record."
                else:
                    status = "Nothing recorded for this sentence yet."
            elif key == "p":
                if out_path.exists():
                    subprocess.run(["afplay", str(out_path)], check=False)
                    flush_input()
                else:
                    status = "Nothing to play yet."
            elif key == "n":
                with raw_restored():
                    note = input("\n  deviation note: ").strip()
                if note:
                    log_note(out_dir, item, note)
                    status = f"Noted in {out_dir / 'deviations.tsv'}"
            elif key == "s":
                log_note(out_dir, item, "SKIPPED")
                status = "Skipped."
                idx += 1
            elif key == "b":
                idx = max(0, idx - 1)
            elif key == "q":
                break

    print(CLEAR, end="")
    done = sum(1 for i in items if path_for(i).exists())
    log_session(out_dir, prefix, args.device, recorded_this_session, started_at)
    print(f"Recorded {recorded_this_session} takes this session.")
    print(f"{done}/{len(items)} sentences complete in {out_dir}.")
    if done < len(items):
        remaining = [i for i in items if not path_for(i).exists()]
        if remaining:
            print(f"Resume at {prefix}_{remaining[0]['id']} — just run the same command again.")


if __name__ == "__main__":
    main()
