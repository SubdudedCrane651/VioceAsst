import sys
import json
import os
import threading
import subprocess
import difflib
import winsound
import re
import time
import queue
from pathlib import Path

import numpy as np
import sounddevice as sd
from vosk import Model, KaldiRecognizer

from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QPushButton,
    QLabel
)
from PyQt6.QtCore import Qt, pyqtSignal, QObject


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

VOSK_MODEL_PATH = r"C:\models\vosk-model-en-us-0.22"

SAMPLE_RATE = 16000
BLOCKSIZE = 4000

COMMANDS_FILE = BASE_DIR / "commands.json"
DIRECTORIES_FILE = BASE_DIR / "directory.json"

WAKEWORD = "computer"

COMMAND_DURATION = 5.0
TALK_DURATION = 4.0

# Minimum confidence for opening a file automatically
MIN_FILE_SCORE = 0.62

# Maximum results to display when a search is ambiguous
MAX_RESULTS = 5


# ============================================================
# FILE TYPE DEFINITIONS
# ============================================================

FILE_TYPES = {
    "excel": {
        ".xls", ".xlsx", ".xlsm", ".xlsb", ".xltx", ".xltm"
    },
    "word": {
        ".doc", ".docx", ".docm", ".rtf"
    },
    "powerpoint": {
        ".ppt", ".pptx", ".pptm", ".pps", ".ppsx"
    },
    "pdf": {
        ".pdf"
    },
    "image": {
        ".jpg", ".jpeg", ".png", ".gif",
        ".bmp", ".webp", ".tiff"
    },
    "video": {
        ".mp4", ".avi", ".mov", ".mkv", ".wmv"
    },
    "audio": {
        ".mp3", ".wav", ".flac", ".m4a", ".wma"
    },
    "text": {
        ".txt", ".csv", ".json", ".xml"
    },
    "program": {
            ".ink", ".bat", ".ps1",".exe"
        }
}


# ============================================================
# LOAD CONFIGURATION
# ============================================================

def load_directories():
    try:
        with open(DIRECTORIES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        directories = []

        for directory in data.get("directories", []):
            directory = os.path.expandvars(
                os.path.expanduser(directory)
            )

            directory = os.path.normpath(directory)

            if os.path.isdir(directory):
                directories.append(directory)
            else:
                print(f"Directory unavailable: {directory}")

        return list(dict.fromkeys(directories))

    except Exception as e:
        print(f"Directory configuration error: {e}")
        return []


def load_commands():
    try:
        with open(COMMANDS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    except Exception as e:
        print(f"Commands configuration error: {e}")
        return {}


SEARCH_DIRS = load_directories()
commands = load_commands()

print("Loading Vosk model...")
vosk_model = Model(VOSK_MODEL_PATH)
print("Voice model ready.")


# ============================================================
# AUDIO PROCESSING
# ============================================================

def noise_suppress(audio_bytes, threshold=200):
    data = np.frombuffer(audio_bytes, dtype=np.int16).copy()

    data[np.abs(data.astype(np.int32)) < threshold] = 0

    return data.tobytes()


def apply_agc(audio_bytes):
    data = np.frombuffer(audio_bytes, dtype=np.int16)

    if data.size == 0:
        return audio_bytes

    samples = data.astype(np.float32)

    peak = np.max(np.abs(samples))

    if peak < 1:
        return audio_bytes

    gain = min(1.5, 20000.0 / peak)

    samples = np.clip(
        samples * gain,
        -32767,
        32767
    )

    return samples.astype(np.int16).tobytes()


def process_audio(audio_bytes):
    return apply_agc(noise_suppress(audio_bytes))


# ============================================================
# NATURAL LANGUAGE INTERPRETER
# ============================================================

class NaturalLanguageAI:

    def __init__(self):
        self.file_type_aliases = {
            "excel": "excel",
            "spreadsheet": "excel",
            "spreadsheets": "excel",
            "workbook": "excel",
            "workbooks": "excel",

            "word": "word",
            "document": "word",
            "documents": "word",
            "doc": "word",

            "powerpoint": "powerpoint",
            "presentation": "powerpoint",
            "presentations": "powerpoint",

            "pdf": "pdf",
            "pdfs": "pdf",

            "picture": "image",
            "pictures": "image",
            "photo": "image",
            "photos": "image",
            "image": "image",
            "images": "image",

            "video": "video",
            "videos": "video",
            "movie": "video",
            "movies": "video",

            "music": "audio",
            "song": "audio",
            "songs": "audio",
            "audio": "audio",

            "text": "text"
        }

        self.stopwords = {
            "open", "find", "search", "locate", "show",
            "get", "launch", "start",
            "the", "a", "an", "my", "me",
            "file", "files", "folder",
            "called", "named", "containing",
            "about", "for", "of", "that", "this",
            "please", "computer", "could", "you",
            "would", "like", "to", "look", "up",
            "in", "with", "from"
        }

    def interpret(self, text):
        """
        Converts natural speech into structured instructions.

        Example:
        'open my latest Equinox spreadsheet'

        Result:
        {
            'intent': 'open_file',
            'keywords': 'equinox',
            'file_type': 'excel',
            'sort': 'newest'
        }
        """

        text = text.lower().strip()

        words = re.findall(r"[a-z0-9]+", text)

        file_type = None

        for word in words:
            if word in self.file_type_aliases:
                file_type = self.file_type_aliases[word]
                break

        newest_words = {
            "latest", "newest", "recent", "last"
        }

        oldest_words = {
            "oldest", "earliest"
        }

        sort = "best_match"

        if any(word in newest_words for word in words):
            sort = "newest"

        elif any(word in oldest_words for word in words):
            sort = "oldest"

        excluded = (
            self.stopwords
            | set(self.file_type_aliases.keys())
            | newest_words
            | oldest_words
        )

        keywords = [
            word for word in words
            if word not in excluded
        ]

        return {
            "intent": "open_file",
            "keywords": " ".join(keywords),
            "file_type": file_type,
            "sort": sort
        }


ai = NaturalLanguageAI()


# ============================================================
# INTELLIGENT FILE SEARCH
# ============================================================

class IntelligentFileSearch:

    def __init__(self, directories):
        self.directories = directories

    @staticmethod
    def normalize(text):
        text = text.lower()

        text = re.sub(r"[_\-.]+", " ", text)

        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def calculate_score(self, keywords, filename):
        """
        Combines exact substring matching, token matching,
        and fuzzy similarity.
        """

        keywords = self.normalize(keywords)
        filename = self.normalize(filename)

        if not keywords:
            return 0.0

        if keywords == filename:
            return 1.0

        if keywords in filename:
            return 0.95

        query_words = keywords.split()
        filename_words = filename.split()

        matched = 0

        for word in query_words:
            if word in filename_words:
                matched += 1

            elif any(word in name for name in filename_words):
                matched += 0.8

        token_score = matched / len(query_words)

        fuzzy_score = difflib.SequenceMatcher(
            None,
            keywords,
            filename
        ).ratio()

        score = (
            token_score * 0.7
            + fuzzy_score * 0.3
        )

        return min(score, 1.0)

    def search(self, keywords, file_type=None, sort="best_match"):

        if not keywords:
            return []

        extensions = None

        if file_type:
            extensions = FILE_TYPES.get(file_type)

        results = []

        seen_paths = set()

        for base in self.directories:

            if not os.path.isdir(base):
                continue

            for root, dirs, files in os.walk(
                base,
                onerror=lambda e: print(f"Search warning: {e}")
            ):

                # Avoid inaccessible Windows junctions
                dirs[:] = [
                    d for d in dirs
                    if not os.path.islink(os.path.join(root, d))
                ]

                for filename in files:

                    path = os.path.join(root, filename)

                    normalized_path = os.path.normcase(
                        os.path.abspath(path)
                    )

                    if normalized_path in seen_paths:
                        continue

                    seen_paths.add(normalized_path)

                    name, ext = os.path.splitext(filename)

                    if extensions and ext.lower() not in extensions:
                        continue

                    score = self.calculate_score(
                        keywords,
                        name
                    )

                    if score < MIN_FILE_SCORE:
                        continue

                    try:
                        modified = os.path.getmtime(path)
                    except OSError:
                        modified = 0

                    results.append({
                        "path": path,
                        "filename": filename,
                        "score": score,
                        "modified": modified
                    })

        if sort == "newest":
            results.sort(
                key=lambda x: (
                    x["modified"],
                    x["score"]
                ),
                reverse=True
            )

        elif sort == "oldest":
            results.sort(
                key=lambda x: (
                    x["modified"],
                    -x["score"]
                )
            )

        else:
            results.sort(
                key=lambda x: (
                    x["score"],
                    x["modified"]
                ),
                reverse=True
            )

        return results[:MAX_RESULTS]


file_search = IntelligentFileSearch(SEARCH_DIRS)


# ============================================================
# OPEN FILES
# ============================================================

def open_file(path):

    try:
        if not os.path.isfile(path):
            return "The selected file no longer exists."

        os.startfile(path)

        return f"Opening {os.path.basename(path)}"

    except Exception as e:
        return f"Could not open file: {e}"


def handle_natural_file_open(text):

    instruction = ai.interpret(text)

    keywords = instruction["keywords"]
    file_type = instruction["file_type"]
    sort = instruction["sort"]

    if not keywords:
        return None

    results = file_search.search(
        keywords,
        file_type,
        sort
    )

    if not results:
        return (
            f"No matching {file_type or 'file'} "
            f"found for '{keywords}'."
        )

    best = results[0]

    print("\nSearch results:")

    for index, result in enumerate(results, 1):
        print(
            f"{index}. {result['filename']} "
            f"({result['score']:.2f})"
        )

    # If the top results have similar scores,
    # avoid opening an arbitrary file.
    if sort == "best_match" and len(results) > 1:

        first = results[0]["score"]
        second = results[1]["score"]

        if abs(first - second) < 0.03:
            names = ", ".join(
                item["filename"]
                for item in results[:3]
            )

            return (
                "Multiple similar files found: "
                + names
                + ". Please use a more specific filename."
            )

    return open_file(best["path"])


# ============================================================
# EXISTING JSON COMMANDS
# ============================================================

def execute_json_command(command_name):

    entry = commands.get(command_name)

    if not isinstance(entry, dict):
        return "Invalid command configuration."

    action = entry.get("action")
    target = entry.get("target")

    if action != "run":
        return "Command found but no action implemented."

    if not target:
        return "Command has no target."

    try:
        target = os.path.expandvars(target)

        if target.lower().startswith("ms-settings:"):
            os.startfile(target)

        elif target.lower().endswith(".lnk"):
            os.startfile(target.strip('"'))

        else:
            subprocess.Popen(target, shell=True)

        return f"Running {command_name}"

    except Exception as e:
        return f"Could not run {command_name}: {e}"


# ============================================================
# COMMAND ROUTER
# ============================================================

def handle_command(text):

    cmd = text.lower().strip()

    if not cmd:
        return "No command detected."

    # Remove wake word if it appears in command
    cmd = re.sub(
        r"^computer[\s,]*",
        "",
        cmd
    ).strip()

    # 1. Exact JSON commands always have priority
    if cmd in commands:
        return execute_json_command(cmd)

    # 2. File requests with a type or subject
    # must be handled before fuzzy application commands.
    instruction = ai.interpret(cmd)

    if instruction["keywords"]:
        return handle_natural_file_open(cmd)

    # 3. Fuzzy matching for existing commands
    keys = list(commands.keys())

    matches = difflib.get_close_matches(
        cmd,
        keys,
        n=1,
        cutoff=0.75
    )

    if matches:
        return execute_json_command(matches[0])

    return (
        f"I heard '{cmd}', "
        "but I don't know that command."
    )


# ============================================================
# WAKE WORD DETECTION
# ============================================================

def is_wakeword(text):

    text = text.lower().strip()

    if re.search(r"\bcomputer\b", text):
        return True

    candidates = [
        "hey computer",
        "hay compter",
        "hey commuter",
        "hey comp you ter"
    ]

    return bool(
        difflib.get_close_matches(
            text,
            candidates,
            cutoff=0.70
        )
    )


# ============================================================
# UI SIGNALS
# ============================================================

class UiSignals(QObject):
    status = pyqtSignal(str)


# ============================================================
# SPEECH RECOGNITION
# ============================================================

def recognize_audio(audio_bytes):

    audio_bytes = process_audio(audio_bytes)

    recognizer = KaldiRecognizer(
        vosk_model,
        SAMPLE_RATE
    )

    recognizer.AcceptWaveform(audio_bytes)

    result = json.loads(
        recognizer.FinalResult()
    )

    return result.get("text", "").strip().lower()


# ============================================================
# MAIN WAKE-WORD LISTENER
# ============================================================

class KWSStream(threading.Thread):

    def __init__(self, signals):
        super().__init__(daemon=True)

        self.signals = signals
        self.running = True

    def run(self):

        try:
            recognizer = KaldiRecognizer(
                vosk_model,
                SAMPLE_RATE
            )

            with sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                blocksize=BLOCKSIZE,
                dtype="int16",
                channels=1
            ) as stream:

                while self.running:

                    raw = stream.read(BLOCKSIZE)[0]

                    data = process_audio(bytes(raw))

                    if not recognizer.AcceptWaveform(data):
                        continue

                    result = json.loads(
                        recognizer.Result()
                    )

                    text = result.get(
                        "text", ""
                    ).strip().lower()

                    if not text:
                        continue

                    if is_wakeword(text):

                        winsound.Beep(1200, 120)

                        self.signals.status.emit(
                            "Computer detected. Listening..."
                        )

                        self.listen_for_command(stream)

                        self.signals.status.emit(
                            "Sleeping... Say 'hey computer'."
                        )

                        recognizer = KaldiRecognizer(
                            vosk_model,
                            SAMPLE_RATE
                        )

        except Exception as e:
            self.signals.status.emit(
                f"Microphone error: {e}"
            )

    def listen_for_command(self, stream):

        total_samples = int(
            COMMAND_DURATION * SAMPLE_RATE
        )

        samples = 0
        chunks = []

        while samples < total_samples and self.running:

            raw = stream.read(BLOCKSIZE)[0]

            chunks.append(bytes(raw))

            samples += BLOCKSIZE

        if not chunks:
            return

        text = recognize_audio(
            b"".join(chunks)
        )

        print(f"Recognized: {text}")

        if not text:
            self.signals.status.emit(
                "I didn't catch that."
            )
            return

        response = handle_command(text)

        self.signals.status.emit(response)

    def stop(self):
        self.running = False


# ============================================================
# TALK BUTTON LISTENER
# ============================================================

class OneShotListener(threading.Thread):

    def __init__(self, signals):
        super().__init__(daemon=True)
        self.signals = signals

    def run(self):

        try:
            self.signals.status.emit(
                "Listening..."
            )

            audio = sd.rec(
                int(TALK_DURATION * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32"
            )

            sd.wait()

            data = audio.flatten()

            data = np.nan_to_num(data)

            data = np.clip(
                data,
                -1.0,
                1.0
            )

            audio_bytes = (
                data * 32767
            ).astype(np.int16).tobytes()

            text = recognize_audio(audio_bytes)

            print(f"Recognized: {text}")

            if not text:
                self.signals.status.emit(
                    "I didn't catch that."
                )
                return

            response = handle_command(text)

            self.signals.status.emit(response)

        except Exception as e:
            self.signals.status.emit(
                f"Talk error: {e}"
            )


# ============================================================
# MAIN WINDOW
# ============================================================

class VoiceWindow(QWidget):

    def __init__(self):
        super().__init__()

        self.setWindowTitle(
            "COMPUTER AI Voice Assistant"
        )

        self.setFixedSize(460, 240)

        layout = QVBoxLayout()

        layout.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.label = QLabel(
            "Say 'hey computer' then your command.\n"
            "Example: Equinox in Excel"
        )

        self.label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.label.setWordWrap(True)

        self.button = QPushButton("Talk")

        layout.addWidget(self.label)
        layout.addWidget(self.button)

        self.setLayout(layout)

        self.signals = UiSignals()

        self.signals.status.connect(
            self.update_status
        )

        self.kws = KWSStream(
            self.signals
        )

        self.kws.start()

        self.listeners = []

        self.button.clicked.connect(
            self.on_button_clicked
        )

    def update_status(self, msg):
        self.label.setText(msg)

    def on_button_clicked(self):

        self.listeners = [
            listener
            for listener in self.listeners
            if listener.is_alive()
        ]

        listener = OneShotListener(
            self.signals
        )

        self.listeners.append(listener)

        listener.start()

    def closeEvent(self, event):

        self.kws.stop()

        event.accept()


# ============================================================
# MAIN
# ============================================================

def main():

    app = QApplication(sys.argv)

    win = VoiceWindow()

    win.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()