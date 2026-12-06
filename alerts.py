"""
alerts.py - Voice alerts: WHAT to say (sentence), WHEN to say it (throttling), HOW (text-to-speech).

Sentence:   "Warning! person on your left, facing you, and chair ahead, are very close!"

Throttling (the team's "Smart Audio Manager"):
    * the same hazard is spoken at most 4 times, 5 s apart
    * after 4 repeats: 30 s of silence (cooldown), then it may repeat again
    * hazard gone for 2 s -> counter resets; a NEW object/direction is spoken after only 2 s
    * an object counts as NEW only if it was not seen at all in the last 10 s, so a flickering
      detection (seen every few frames) cannot reset the repeat limit
    * debounce: a hazard must appear in 2 of the last 3 frames before it counts at all

Text-to-speech engines:
    * gTTS + pygame -> natural Google voice. NEEDS INTERNET the first time a sentence is spoken;
                       each sentence's mp3 is cached, so repeats work offline.
    * pyttsx3       -> fully OFFLINE (Windows SAPI5 / Linux espeak). Used automatically if gTTS fails.

Network safety: if the server connection drops, it says once "Connection lost. Guidance paused."
"""
import hashlib
import os
import tempfile
import threading
import time

MAX_REPEATS = 4
GAP_SECONDS = 5.0
COOLDOWN_SECONDS = 30.0
NEW_HAZARD_GAP = 2.0   # minimum gap before announcing a newly appeared hazard
CLEAR_SECONDS = 2.0    # no hazard at all for this long -> repeat counter resets
HAZARD_MEMORY = 10.0   # an object is "new" only if it was not seen at all in the last 10 s
CONFIRM_FRAMES = (2, 3)  # debounce: a hazard must appear in 2 of the last 3 frames to count
MAX_OBJECTS_IN_SENTENCE = 3

FACING_WORDS = {"FRONT": "facing you", "BACK": "facing away"}


# ------------------------------------------------------------------ sentence
def hazards(detections):
    """VERY CLOSE objects, closest first."""
    close = [d for d in detections if d["status"] == "VERY CLOSE"]
    return sorted(close, key=lambda d: -d["depth_val"])[:MAX_OBJECTS_IN_SENTENCE]


PLURAL = {"person": "people", "bus": "buses", "couch": "couches", "bench": "benches"}


def build_alert(detections):
    """Detections -> sentence to speak, or None if nothing is very close.

    Same object type in the same direction is grouped ("2 people on your left") so the
    sentence stays short. Facing is mentioned only for a single person.
    """
    groups = {}  # (label, direction) -> detections, closest first (dict keeps insertion order)
    for d in hazards(detections):
        groups.setdefault((d["label"], d["direction"]), []).append(d)
    if not groups:
        return None
    parts = []
    for (label, direction), ds in groups.items():
        if len(ds) == 1:
            p = f"{label} {direction}"
            if ds[0].get("facing") in FACING_WORDS:
                p += f", {FACING_WORDS[ds[0]['facing']]}"
        else:
            p = f"{len(ds)} {PLURAL.get(label, label + 's')} {direction}"
        parts.append(p)
    single = len(parts) == 1 and len(next(iter(groups.values()))) == 1
    if "meters" in hazards(detections)[0]:   # metric mode: say the distance and where to go
        parts = []
        for (label, direction), ds in groups.items():
            m = min(d["meters"] for d in ds)
            name = label if len(ds) == 1 else f"{len(ds)} {PLURAL.get(label, label + 's')}"
            parts.append(f"{name} {direction}, {say_distance(m)}")
        return f"Warning! {', and '.join(parts)}.{side_hint(detections)}"
    return f"Warning! {', and '.join(parts)}, {'is' if single else 'are'} very close!"


def say_distance(m):
    """0.83 -> '80 centimeters', 1.46 -> '1.5 meters'"""
    return f"{int(round(m * 10)) * 10} centimeters" if m < 1 else f"{m:.1f} meters"


def side_hint(detections):
    """Something very close AHEAD -> which way is freer? (uses the distances of everything seen)"""
    if not any(d["sector"] == "AHEAD" for d in hazards(detections)):
        return ""
    ahead = min(d["meters"] for d in hazards(detections) if d["sector"] == "AHEAD")
    def nearest(sector):
        ms = [d["meters"] for d in detections if d["sector"] == sector and "meters" in d]
        return min(ms) if ms else 99.0
    left, right = nearest("LEFT"), nearest("RIGHT")
    if left < ahead + 0.3 and right < ahead + 0.3:
        return " Stop."
    return " Move left." if left >= right else " Move right."


def hazard_key(detections):
    """Identity of the current hazard (label + direction). A change = a new hazard."""
    return tuple(sorted(f"{d['label']}:{d['sector']}" for d in hazards(detections)))


# ------------------------------------------------------------------ speaking
class Speaker:
    """Non-blocking TTS: speech runs in a background thread so the video loop never freezes."""

    def __init__(self, engine="auto"):
        self.engine = engine  # auto | gtts | offline | none
        self.busy = False
        self.cache = os.path.join(tempfile.gettempdir(), "spatial_ai_tts")
        os.makedirs(self.cache, exist_ok=True)
        self.pygame_ok = False
        if engine in ("auto", "gtts"):
            try:
                os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
                import pygame
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=4096)
                self.pygame_ok = True
            except Exception as e:
                print(f"[audio] pygame mixer unavailable ({e}); using offline voice")

    def say(self, text):
        """Start speaking in the background. Returns False if already speaking."""
        if self.busy or self.engine == "none":
            return False
        self.busy = True
        threading.Thread(target=self._run, args=(text,), daemon=True).start()
        return True

    def _run(self, text):
        try:
            if self.engine in ("auto", "gtts") and self.pygame_ok and self._gtts(text):
                return
            if self.engine != "gtts":
                self._offline(text)
        finally:
            self.busy = False

    def _gtts(self, text):
        import pygame
        path = os.path.join(self.cache, hashlib.md5(text.encode()).hexdigest() + ".mp3")
        try:
            if not os.path.exists(path):  # first time: synthesize via Google, then cache
                from gtts import gTTS
                gTTS(text=text, lang="en", timeout=4).save(path)
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():  # throttling relies on this busy state
                time.sleep(0.05)
            pygame.mixer.music.unload()
            return True
        except Exception as e:
            print(f"[audio] gTTS failed ({e.__class__.__name__}) -> offline voice")
            if os.path.exists(path) and os.path.getsize(path) == 0:
                os.remove(path)
            return False

    @staticmethod
    def _offline(text):
        try:
            try:  # Windows: COM must be initialised in every background thread
                import comtypes
                comtypes.CoInitialize()
            except Exception:
                pass
            import pyttsx3
            eng = pyttsx3.init()
            eng.setProperty("rate", 165)
            eng.say(text)
            eng.runAndWait()
        except Exception as e:
            print(f"[audio] offline voice failed too: {e}")


class AlertManager:
    """Decides WHEN to speak: repeat limit, gap, cooldown, new hazards, connection status."""

    def __init__(self, speaker, max_repeats=MAX_REPEATS, gap=GAP_SECONDS, cooldown=COOLDOWN_SECONDS):
        self.sp, self.max_repeats, self.gap, self.cooldown = speaker, max_repeats, gap, cooldown
        self.count, self.last = 0, float("-inf")
        self.clear_since = None
        self.seen = {}  # hazard ("person:LEFT") -> last time it was seen
        self.recent = []  # hazard keys of the last few frames (for the debounce)
        self.connection_ok = True
        self.pending = None
        self.log = []  # (time, text) of everything spoken - for testing / demo

    def _speak(self, text, now):
        if self.sp.say(text):
            self.log.append((round(now, 2), text))
            print(f"[ALERT] {text}", flush=True)
            return True
        return False

    def update(self, detections, alert_text, now=None):
        """Call once per processed frame."""
        now = time.time() if now is None else now
        # debounce: keep only hazards present in at least 2 of the last 3 frames, so a one-frame
        # false detection never triggers (or resets) an alert
        need, window = CONFIRM_FRAMES
        self.recent = (self.recent + [set(hazard_key(detections))])[-window:]
        key = tuple(sorted(k for k in self.recent[-1] if sum(k in r for r in self.recent) >= need))
        if not key:
            # only treat the hazard as gone after CLEAR_SECONDS without it (ignore flicker)
            if self.clear_since is None:
                self.clear_since = now
            if now - self.clear_since >= CLEAR_SECONDS:
                self.count = 0
            return
        self.clear_since = None
        gap = self.gap
        # NEW = not seen in the last HAZARD_MEMORY seconds. A detection that flickers (seen every few
        # frames) is NOT new; otherwise it would reset the repeat limit again and again.
        if any(now - self.seen.get(k, float("-inf")) > HAZARD_MEMORY for k in key):
            self.count, gap = 0, NEW_HAZARD_GAP
        for k in key:
            self.seen[k] = now
        if self.count >= self.max_repeats:
            if now - self.last >= self.cooldown:
                self.count = 0
            else:
                return
        if now - self.last >= gap and self._speak(alert_text, now):
            self.count += 1
            self.last = now

    def connection(self, ok, now=None):
        """Call every frame. Speaks once when the server connection is lost or restored."""
        now = time.time() if now is None else now
        if ok != self.connection_ok:
            self.connection_ok = ok
            self.pending = "Connection restored." if ok else "Connection lost. Guidance paused."
        if self.pending and self._speak(self.pending, now):
            self.pending = None
