import sys
import os
import re
import json
import time
import threading
import difflib
import subprocess
import urllib.request
import urllib.error
import winsound
from pathlib import Path

import numpy as np
import sounddevice as sd
from vosk import Model, KaldiRecognizer
from PyQt6.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QLabel
from PyQt6.QtCore import Qt, QObject, pyqtSignal

# ---------------- CONFIG ----------------
BASE_DIR = Path(__file__).resolve().parent
VOSK_MODEL_PATH = r"C:\models\vosk-model-en-us-0.22"
COMMANDS_FILE = BASE_DIR / "commands.json"
DIRECTORIES_FILE = BASE_DIR / "directory.json"
SAMPLE_RATE = 16000
BLOCKSIZE = 4000
WAKEWORD = "computer"
COMMAND_SECONDS = 5
TALK_SECONDS = 4
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:7b"
#OLLAMA_MODEL = "llama3"
OLLAMA_TIMEOUT = 25
MIN_FILE_SCORE = 0.62

FILE_TYPES = {
    "excel": {".xls", ".xlsx", ".xlsm", ".xlsb", ".xltx", ".xltm"},
    "word": {".doc", ".docx", ".docm", ".rtf"},
    "powerpoint": {".ppt", ".pptx", ".pptm", ".pps", ".ppsx"},
    "pdf": {".pdf"},
    "image": {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"},
    "video": {".mp4", ".avi", ".mov", ".mkv", ".wmv"},
    "audio": {".mp3", ".wav", ".flac", ".m4a", ".wma"},
    "text": {".txt", ".csv", ".json", ".xml"},
    "shortcut": {".lnk", ".url"},
}
ALIASES = {
    "excel": "excel", "spreadsheet": "excel", "spreadsheets": "excel",
    "workbook": "excel", "workbooks": "excel", "word": "word",
    "document": "word", "documents": "word", "powerpoint": "powerpoint",
    "presentation": "powerpoint", "pdf": "pdf", "pdfs": "pdf",
    "photo": "image", "photos": "image", "picture": "image",
    "pictures": "image", "image": "image", "images": "image",
    "video": "video", "videos": "video", "movie": "video",
    "music": "audio", "song": "audio", "audio": "audio", "text": "text",
    "shortcut": "shortcut","shortcuts": "shortcut","link": "shortcut","links": "shortcut",
}
STOPWORDS = {
    "open", "find", "search", "locate", "show", "get", "launch", "start",
    "the", "a", "an", "my", "me", "file", "files", "folder", "called",
    "named", "containing", "about", "for", "of", "that", "this", "please",
    "computer", "could", "you", "would", "like", "to", "look", "up",
    "in", "with", "from", "latest", "newest", "recent", "last",
    "oldest", "earliest"
}

def load_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as exc:
        print(f"Could not read {path}: {exc}")
        return default

commands = load_json(COMMANDS_FILE, {})
if not isinstance(commands, dict):
    commands = {}
raw_dirs = load_json(DIRECTORIES_FILE, {"directories": []})
if not isinstance(raw_dirs, dict):
    raw_dirs = {"directories": []}
SEARCH_DIRS = []
for directory in raw_dirs.get("directories", []):
    if not isinstance(directory, str):
        continue
    directory = os.path.normpath(os.path.expandvars(os.path.expanduser(directory)))
    if os.path.isdir(directory) and directory not in SEARCH_DIRS:
        SEARCH_DIRS.append(directory)
    elif not os.path.isdir(directory):
        print("Directory unavailable:", directory)

print("Loading Vosk model...")
vosk_model = Model(VOSK_MODEL_PATH)
print("Ready. Searching these directories:", SEARCH_DIRS)

# ---------------- AUDIO ----------------
def process_audio(audio_bytes):
    samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
    if not len(samples):
        return audio_bytes
    samples[np.abs(samples) < 200] = 0
    peak = float(np.max(np.abs(samples)))
    if peak > 0:
        samples *= min(1.5, 20000.0 / peak)
    return np.clip(samples, -32767, 32767).astype(np.int16).tobytes()

def recognize_audio(audio_bytes):
    recognizer = KaldiRecognizer(vosk_model, SAMPLE_RATE)
    recognizer.AcceptWaveform(process_audio(audio_bytes))
    return json.loads(recognizer.FinalResult()).get("text", "").strip().lower()

# ---------------- OFFLINE SPOKEN-YEAR FALLBACK ----------------
ONES = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
        "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
        "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
        "fourteen": 14, "fifteen": 15, "sixteen": 16,
        "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
        "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}

def small_number(words):
    if not words:
        return None
    if len(words) == 1:
        return ONES.get(words[0], TENS.get(words[0]))
    if len(words) == 2 and words[0] in TENS and words[1] in ONES:
        return TENS[words[0]] + ONES[words[1]]
    return None

def normalize_spoken_years(text):
    # Handle "two thousand [and] twenty six" and "twenty twenty six".
    tokens = text.lower().replace("-", " ").split()
    output = []
    i = 0
    while i < len(tokens):
        if tokens[i:i+2] == ["two", "thousand"]:
            j = i + 2
            if j < len(tokens) and tokens[j] == "and":
                j += 1
            best = None
            for n in (2, 1):
                val = small_number(tokens[j:j+n])
                if val is not None and 0 <= val <= 99:
                    best = (2000 + val, j+n)
                    break
            if best:
                output.append(str(best[0]))
                i = best[1]
                continue
        if tokens[i] == "twenty":
            best = None
            for n in (2, 1):
                val = small_number(tokens[i+1:i+1+n])
                if val is not None and 0 <= val <= 99:
                    best = (2000 + val, i+1+n)
                    break
            if best:
                output.append(str(best[0]))
                i = best[1]
                continue
        output.append(tokens[i])
        i += 1
    return " ".join(output)

# ---------------- OLLAMA INTERPRETER ----------------
SYSTEM_PROMPT = """You interpret speech-recognition text for a Windows voice assistant.
Return ONLY one JSON object with these keys:
intent: one of open_file, open_application, unknown
keywords: string (filename search terms or application name)
file_type: null or one of excel, word, powerpoint, pdf, image, video, audio, text
sort: one of best_match, newest, oldest
Rules:
- Convert spoken years and numbers to digits: two thousand twenty six -> 2026;
  twenty twenty six -> 2026; twenty twenty five -> 2025.
- Preserve meaningful filename words. Do not invent filenames or paths.
- "open excel" means open_application; "equinox in excel" means open_file.
- "open the file two thousand twenty six" means open_file with keywords "2026".
- "latest" or "newest" means sort newest.
- Do not execute anything. Never output code or commentary.
- Convert spoken "plus" into "+" when it is part of a filename.
- Convert spoken "minus" into "-" when it is part of a filename.
- Convert "C plus plus" into "C++".
- Preserve mathematical symbols in filenames.
- Recognize Windows shortcuts (.lnk and .url).
- When the user says "shortcut", set file_type to "shortcut".
- Do not invent filenames or executable paths.
Examples:
"open the file two thousand twenty six" -> {"intent":"open_file","keywords":"2026","file_type":null,"sort":"best_match"}
"open equinox electricity twenty twenty six in excel" -> {"intent":"open_file","keywords":"equinox electricity 2026","file_type":"excel","sort":"best_match"}
"open excel" -> {"intent":"open_application","keywords":"excel","file_type":null,"sort":"best_match"}
"find the newest tax return pdf" -> {"intent":"open_file","keywords":"tax return","file_type":"pdf","sort":"newest"}
"what time is it" -> {"intent":"unknown","keywords":"","file_type":null,"sort":"best_match"}
"""

def interpret_with_ollama(text):
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text}
        ]
    }
    request = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT) as response:
            result = json.load(response)
        obj = json.loads(result["message"]["content"])
        if not isinstance(obj, dict):
            raise ValueError("AI response was not an object")
        intent = obj.get("intent")
        keywords = obj.get("keywords")
        file_type = obj.get("file_type")
        sort = obj.get("sort")
        if intent not in {"open_file", "open_application", "unknown"}:
            raise ValueError("Invalid AI intent")
        if not isinstance(keywords, str) or len(keywords) > 250:
            raise ValueError("Invalid AI keywords")
        if file_type not in FILE_TYPES and file_type is not None:
            raise ValueError("Invalid AI file type")
        if sort not in {"best_match", "newest", "oldest"}:
            raise ValueError("Invalid AI sort")
        obj = {"intent": intent, "keywords": keywords.strip(),
               "file_type": file_type, "sort": sort}
        print("Ollama interpretation:", obj)
        return obj
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print("Ollama unavailable/invalid response; using fallback:", exc)
        return None

def interpret_fallback(text):
    text = normalize_spoken_years(text)
    words = re.findall(r"[a-z0-9]+", text)
    file_type = next((ALIASES[w] for w in words if w in ALIASES), None)
    sort = ("newest" if any(w in words for w in ("latest", "newest", "recent", "last"))
            else "oldest" if any(w in words for w in ("oldest", "earliest"))
            else "best_match")
    keywords = " ".join(w for w in words if w not in STOPWORDS and w not in ALIASES)
    if text in commands:
        return {"intent": "open_application", "keywords": text.removeprefix("open "),
                "file_type": None, "sort": "best_match"}
    return {"intent": "open_file" if keywords else "unknown",
            "keywords": keywords, "file_type": file_type, "sort": sort}

def normalize_symbols(text):
    """
    Convert spoken mathematical symbols into characters.
    """

    text = text.lower()

    replacements = {
        "plus": "+",
        "minus": "-",
        "positive": "+",
        "negative": "-"
    }

    for word, symbol in replacements.items():
        text = re.sub(
            rf"\b{word}\b",
            symbol,
            text,
            flags=re.IGNORECASE
        )

    return text

# ---------------- FILE SEARCH ----------------
def normalize_name(text):

    text = normalize_symbols(text)

    text = text.lower().strip()

    # Preserve + and - instead of removing them
    text = re.sub(r"[_\.]+", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text

def file_score(query, stem):
    query, stem = normalize_name(query), normalize_name(stem)
    if not query:
        return 0.0
    if query == stem:
        return 1.0
    if query in stem:
        return 0.95
    qwords = query.split()
    fwords = stem.split()
    matched = sum(1 if w in fwords else 0.8 if any(w in f for f in fwords) else 0
                  for w in qwords)
    return min(1.0, 0.7 * matched / len(qwords) +
               0.3 * difflib.SequenceMatcher(None, query, stem).ratio())

def find_files(keywords, file_type=None, sort="best_match"):

    # Convert search keywords to lowercase
    keywords = keywords.strip().lower()

    if not keywords:
        return []

    extensions = (
    FILE_TYPES.get(file_type.lower())
    if file_type
    else None
)
    matches = []
    seen = set()

    for base in SEARCH_DIRS:

        if not os.path.isdir(base):
            continue

        for root, dirs, files in os.walk(
            base,
            onerror=lambda e: print("Search warning:", e)
        ):

            dirs[:] = [
                d for d in dirs
                if not os.path.islink(os.path.join(root, d))
            ]

            for filename in files:

                # Convert filename to lowercase for comparison
                filename_lower = filename.lower()

                stem, ext = os.path.splitext(filename_lower)

                if extensions is not None and ext not in extensions:
                    continue

                path = os.path.join(root, filename)

                key = os.path.normcase(os.path.abspath(path))

                if key in seen:
                    continue

                seen.add(key)

                # Compare lowercase keywords against lowercase filename
                score = file_score(keywords, stem)

                if score < MIN_FILE_SCORE:
                    continue

                try:
                    modified = os.path.getmtime(path)
                except OSError:
                    modified = 0

                matches.append({
                    "path": path,
                    "name": filename,
                    "score": score,
                    "modified": modified
                })

    if sort == "newest":
        matches.sort(
            key=lambda m: (m["modified"], m["score"]),
            reverse=True
        )

    elif sort == "oldest":
        matches.sort(
            key=lambda m: (m["modified"], -m["score"])
        )

    else:
        matches.sort(
            key=lambda m: (m["score"], m["modified"]),
            reverse=True
        )

    return matches[:5]

def open_matching_file(instruction):
    keywords = instruction["keywords"]
    if not keywords:
        return "Please say a filename to search for."
    results = find_files(keywords, instruction["file_type"], instruction["sort"])
    if not results:
        return f"No matching {instruction['file_type'] or 'file'} found for '{keywords}'."
    print("File matches:")
    for item in results:
        print(f"  {item['score']:.2f} {item['path']}")
    if (instruction["sort"] == "best_match" and len(results) > 1 and
            results[0]["score"] - results[1]["score"] < 0.03):
        return ("Several files match: " + ", ".join(m["name"] for m in results[:3]) +
                ". Please say a more specific filename.")
    path = results[0]["path"]
    try:
        os.startfile(path)
        return f"Opening {os.path.basename(path)}"
    except OSError as exc:
        return f"Found the file, but could not open it: {exc}"

# ---------------- JSON APPLICATION COMMANDS ----------------
def execute_json_command(key):
    entry = commands.get(key)
    if not isinstance(entry, dict) or entry.get("action") != "run":
        return "Command found but no supported action."
    target = entry.get("target")
    if not isinstance(target, str) or not target.strip():
        return "Command has no valid target."
    target = os.path.expandvars(target.strip())
    try:
        if target.lower().startswith("ms-settings:"):
            os.startfile(target)
        elif target.strip('"').lower().endswith(".lnk"):
            os.startfile(target.strip('"'))
        else:
            subprocess.Popen(target, shell=True)
        return f"Running {key}"
    except OSError as exc:
        return f"Could not run {key}: {exc}"

def resolve_app_command(keywords):
    candidate = keywords.lower().strip()
    if candidate in commands:
        return candidate
    key = "open " + candidate.removeprefix("open ")
    if key in commands:
        return key
    # No arbitrary shell commands from AI. Only exact JSON keys are allowed.
    return None

def handle_command(text):
    cmd = re.sub(r"^computer[\s,]*", "", text.lower().strip()).strip()
    if not cmd:
        return "No command detected."
    print("Recognized speech:", cmd)
    # Preserve exact existing application commands, without waiting for Ollama.
    if cmd in commands:
        return execute_json_command(cmd)
    instruction = interpret_with_ollama(cmd)
    if instruction is None:
        instruction = interpret_fallback(cmd)
    # Even if AI mistakes an application launch as a file request, do not
    # execute arbitrary targets; only allow configured commands.
    if instruction["intent"] == "open_application":
        key = resolve_app_command(instruction["keywords"])
        if key:
            return execute_json_command(key)
        return f"Application '{instruction['keywords']}' is not in commands.json."
    if instruction["intent"] == "open_file":
        return open_matching_file(instruction)
    # Fuzzy application matching only for obvious application launch phrases.
    if cmd.startswith(("open ", "launch ", "start ")):
        match = difflib.get_close_matches(cmd, list(commands), n=1, cutoff=0.85)
        if match:
            return execute_json_command(match[0])
    return f"I heard '{cmd}', but could not interpret it."

# ---------------- UI ----------------
class UiSignals(QObject):
    status = pyqtSignal(str)

class KWSStream(threading.Thread):
    def __init__(self, signals):
        super().__init__(daemon=True)
        self.signals = signals
        self.running = threading.Event()
        self.running.set()
        self.talk_requested = threading.Event()

    def request_talk(self):
        self.talk_requested.set()

    def stop(self):
        self.running.clear()

    def capture(self, stream, seconds):
        chunks = []
        count = int(seconds * SAMPLE_RATE / BLOCKSIZE)
        for _ in range(count):
            if not self.running.is_set():
                break
            raw, _overflow = stream.read(BLOCKSIZE)
            chunks.append(bytes(raw))
        return b"".join(chunks)

    def run(self):
        try:
            recognizer = KaldiRecognizer(vosk_model, SAMPLE_RATE)
            recognizer.SetWords(True)
            with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=BLOCKSIZE,
                                   dtype="int16", channels=1) as stream:
                self.signals.status.emit("Sleeping... Say 'computer', or press Talk.")
                while self.running.is_set():
                    if self.talk_requested.is_set():
                        self.talk_requested.clear()
                        self.signals.status.emit("Listening...")
                        audio = self.capture(stream, TALK_SECONDS)
                        self.process_command_audio(audio)
                        recognizer = KaldiRecognizer(vosk_model, SAMPLE_RATE)
                        self.signals.status.emit("Sleeping... Say 'computer', or press Talk.")
                        continue
                    raw, _overflow = stream.read(BLOCKSIZE)
                    if not recognizer.AcceptWaveform(process_audio(bytes(raw))):
                        continue
                    text = json.loads(recognizer.Result()).get("text", "").strip().lower()
                    if not text:
                        continue
                    # Wake word must be present as a word, not a substring.
                    if re.search(r"\bcomputer\b", text) or text in ("compter", "commuter"):
                        winsound.Beep(1200, 120)
                        # Handle speech in the same utterance when Vosk captures it.
                        remainder = re.sub(r"^.*?\bcomputer\b", "", text).strip()
                        if remainder:
                            self.process_text(remainder)
                        else:
                            self.signals.status.emit("Computer detected. Listening...")
                            audio = self.capture(stream, COMMAND_SECONDS)
                            self.process_command_audio(audio)
                        recognizer = KaldiRecognizer(vosk_model, SAMPLE_RATE)
                        self.signals.status.emit("Sleeping... Say 'computer', or press Talk.")
        except Exception as exc:
            self.signals.status.emit(f"Microphone/listener error: {exc}")
            print("Listener error:", exc)

    def process_command_audio(self, audio):
        if not audio:
            return
        text = recognize_audio(audio)
        if not text:
            self.signals.status.emit("I didn't catch that.")
            return
        self.process_text(text)

    def process_text(self, text):
        self.signals.status.emit(f"Processing: {text}")
        try:
            response = handle_command(text)
        except Exception as exc:
            response = f"Command error: {exc}"
            print(response)
        self.signals.status.emit(response)
        print(response)
        # Give the user a moment to read the result before idle status.
        time.sleep(2)

class VoiceWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("COMPUTER AI Voice Assistant")
        self.setFixedSize(460, 240)
        layout = QVBoxLayout()
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label = QLabel("Say 'computer' then your command.\nExample: Equinox in Excel")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setWordWrap(True)
        self.button = QPushButton("Talk")
        layout.addWidget(self.label)
        layout.addWidget(self.button)
        self.setLayout(layout)
        self.signals = UiSignals()
        self.signals.status.connect(self.label.setText)
        self.kws = KWSStream(self.signals)
        self.button.clicked.connect(self.kws.request_talk)
        self.kws.start()

    def closeEvent(self, event):
        self.kws.stop()
        event.accept()

def main():
    app = QApplication(sys.argv)
    window = VoiceWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
