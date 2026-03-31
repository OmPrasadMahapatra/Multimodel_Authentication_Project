import os
import pickle

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

FACE_DIR = os.path.join(PROJECT_ROOT, "face")
VOICE_DIR = os.path.join(PROJECT_ROOT, "voice")
UTILS_DIR = os.path.join(PROJECT_ROOT, "utils")
RECORDINGS_DIR = os.path.join(PROJECT_ROOT, "recordings")
PRETRAINED_MODELS_DIR = os.path.join(PROJECT_ROOT, "pretrained_models")

FACE_DB_PATH = os.path.join(FACE_DIR, "face_database.pkl")
VOICE_DB_PATH = os.path.join(VOICE_DIR, "voice_database.pkl")

# Face settings
CAMERA_INDEX = 0
FACE_REGISTER_SAMPLES = 20
FACE_REGISTER_TIMEOUT_SECONDS = 90
FACE_AUTH_TIMEOUT_SECONDS = 15
FACE_MATCH_THRESHOLD = 0.50
FACE_DETECTION_MODEL = "hog"  # CPU-friendly

# Voice settings
VOICE_SAMPLE_RATE = 16000
VOICE_CHANNELS = 1
VOICE_DURATION_SECONDS = 3
VOICE_REGISTER_SAMPLES = 8
VOICE_RECORD_RETRIES = 3
VOICE_MATCH_THRESHOLD = 0.56
VOICE_LEGACY_THRESHOLD = 0.56
VOICE_LOGIN_MAX_ATTEMPTS = 3
VOICE_SPEAKER_TOPK = 5
VOICE_SPEAKER_CENTROID_WEIGHT = 0.55
VOICE_SPEAKER_TOPK_WEIGHT = 0.45
VOICE_USER_THRESHOLD_MARGIN = 0.10
VOICE_USER_THRESHOLD_STD_FACTOR = 0.50
VOICE_USER_THRESHOLD_MIN = 0.52
VOICE_USER_THRESHOLD_MAX = 0.85
VOICE_MIN_SECONDS_AFTER_VAD = 0.45

# Speaker scoring backend
VOICE_USE_SNORM = True
VOICE_SNORM_COHORT_MAX = 40
VOICE_SNORM_SCALE = 0.12

# Optional robust frontend (noise handling)
VOICE_USE_WEBRTC_VAD = True
VOICE_VAD_MODE = 1  # 0..3, higher is stricter speech detection
VOICE_VAD_FRAME_MS = 30
VOICE_VAD_PADDING_MS = 220

# Text-dependent phrase matching (secondary voice signal)
VOICE_PHRASE_MATCH_THRESHOLD = 0.30
VOICE_PHRASE_BOOST = 0.10
VOICE_PHRASE_PENALTY = 0.01
VOICE_PHRASE_USER_MARGIN = 0.07
VOICE_PHRASE_THRESHOLD_MIN = 0.20
VOICE_PHRASE_THRESHOLD_MAX = 0.80
VOICE_PHRASE_AUDIO_MARGIN = 0.08
VOICE_PHRASE_AUDIO_THRESHOLD_MIN = 0.45
VOICE_PHRASE_AUDIO_THRESHOLD_MAX = 0.92
VOICE_PHRASE_TEXT_WEIGHT = 0.55
VOICE_PHRASE_AUDIO_WEIGHT = 0.45

# SpeechBrain model
VOICE_MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
VOICE_MODEL_DIR = os.path.join(PRETRAINED_MODELS_DIR, "spkrec-ecapa-voxceleb")

# Optional stronger offline speech-to-text model (faster-whisper)
VOICE_USE_FASTER_WHISPER = True
VOICE_WHISPER_MODEL_SIZE = "small.en"
VOICE_WHISPER_DEVICE = "cpu"
VOICE_WHISPER_COMPUTE_TYPE = "int8"
VOICE_WHISPER_MODEL_DIR = os.path.join(PRETRAINED_MODELS_DIR, "faster_whisper")

# Optional anti-spoof/liveness model (ASVspoof-trained wav2vec2)
VOICE_USE_ANTISPOOF = True
VOICE_ANTISPOOF_MODEL_ID = "DavidCombei/wav2vec2-base-ASVSpoof5_TUC-N"
VOICE_ANTISPOOF_MIN_SCORE = 0.40
VOICE_ANTISPOOF_MARGIN = 0.08
VOICE_ANTISPOOF_THRESHOLD_MIN = 0.30
VOICE_ANTISPOOF_THRESHOLD_MAX = 0.85

# Offline fallback speech-to-text model (Vosk)
VOICE_ASR_MODEL_NAME = "vosk-model-small-en-us-0.15"
VOICE_ASR_MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
VOICE_ASR_MODEL_DIR = os.path.join(PRETRAINED_MODELS_DIR, VOICE_ASR_MODEL_NAME)

# Multimodal score fusion
MULTIMODAL_FACE_WEIGHT = 0.90
MULTIMODAL_PHRASE_WEIGHT = 0.08
MULTIMODAL_VOICE_WEIGHT = 0.02
MULTIMODAL_ACCESS_THRESHOLD = 0.72


def _init_pickle_if_missing(path: str) -> None:
    if not os.path.exists(path):
        with open(path, "wb") as f:
            pickle.dump({}, f)


def ensure_project_structure() -> None:
    """Create folders and empty pickle databases if missing."""
    os.makedirs(FACE_DIR, exist_ok=True)
    os.makedirs(VOICE_DIR, exist_ok=True)
    os.makedirs(UTILS_DIR, exist_ok=True)
    os.makedirs(RECORDINGS_DIR, exist_ok=True)
    os.makedirs(PRETRAINED_MODELS_DIR, exist_ok=True)
    os.makedirs(VOICE_MODEL_DIR, exist_ok=True)

    _init_pickle_if_missing(FACE_DB_PATH)
    _init_pickle_if_missing(VOICE_DB_PATH)
