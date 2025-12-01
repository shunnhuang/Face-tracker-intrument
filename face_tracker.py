# ============================================================
# face_tracker.py  ★ WITH FACE-HUD + REAL AUDIO-CHUNK UI ★
# ============================================================

from pythonosc.udp_client import SimpleUDPClient
from music_recorder import record_music
from hand_controller import HandController

import mediapipe as mp
import cv2
import numpy as np
import math
import sounddevice as sd
from scipy.io.wavfile import read as wavread

import os
import importlib
import threading


# 1. Load DSP modules dynamically


dsp_modules = {}
DSP_NAMES = []

dsp_folder = "dsp"

if os.path.isdir(dsp_folder):
    for filename in os.listdir(dsp_folder):
        if filename.endswith(".py") and not filename.startswith("_"):
            module_name = filename[:-3]
            try:
                module = importlib.import_module(f"dsp.{module_name}")
                dsp_modules[module_name] = module
            except Exception as e:
                print(f"[WARNING] Cannot import dsp.{module_name}: {e}")

if dsp_modules:
    DSP_NAMES = sorted(dsp_modules.keys())
else:
    DSP_NAMES = ["Bypass"]
    dsp_modules["Bypass"] = None

print("[DSP] Loaded modules:", DSP_NAMES)


# 2. OSC client for face data


client = SimpleUDPClient("127.0.0.1", 9000)


# 3. Record audio


audio_file = record_music()
if audio_file is None:
    print("No audio recorded.")
    exit()

sr, audio = wavread(audio_file)
audio = audio.astype(np.float32) / 32767.0
wave = audio[:, 0] if audio.ndim > 1 else audio
wave_len = len(wave)


# 4. Face feature normalization → 5 params


def dist(a, b):
    return np.linalg.norm(np.array([a.x, a.y]) - np.array([b.x, b.y]))

def angle(a, b):
    return math.degrees(math.atan2(b.y - a.y, b.x - a.x))

# 5 Parameters + Text labels
FACE_KEYS = ["mouthOpen", "mouthWide", "browRaise", "headYaw", "headPitch"]

def extract_face_params(lm):
    mouthOpen = dist(lm[13], lm[14])
    mouthWide = dist(lm[61], lm[291])
    browRaise = dist(lm[105], lm[107])
    headYaw   = angle(lm[234], lm[454]) / 90
    headPitch = angle(lm[152], lm[10]) / 90

    def norm(v): 
        return float(max(0, min(1, v)))

    params = [
        norm(mouthOpen * 5),
        norm(mouthWide * 3),
        norm(browRaise * 8),
        norm((headYaw   + 1) / 2),
        norm((headPitch + 1) / 2)
    ]

    return params

HUD_COLOR = (100,255,120)

def draw_face_HUD(frame, params):
    x, y = 40, 320
    for name, v in zip(FACE_KEYS, params):
        txt = f"{name}: {v:.4f}"
        cv2.putText(frame, txt, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, HUD_COLOR, 2)
        y += 30


# Shared state


current_params = [0, 0, 0, 0, 0]
current_dsp_index = 0

CHUNK = 1024
play_pos = 0

audio_lock = threading.Lock()
last_chunk = np.zeros(CHUNK, dtype=np.float32)


# 5. Audio callback → produces real audio chunk


def audio_callback(outdata, frames, time, status):
    global play_pos, last_chunk

    with audio_lock:
       
        end = play_pos + CHUNK
        if end < wave_len:
            chunk = wave[play_pos:end].copy()
        else:
            p1 = wave[play_pos:]
            p2 = wave[:(end % wave_len)]
            chunk = np.concatenate((p1, p2)).copy()

        play_pos = (play_pos + CHUNK) % wave_len

        dsp_name = DSP_NAMES[current_dsp_index]
        module = dsp_modules.get(dsp_name)

        if module and hasattr(module, "process"):
            processed = module.process(chunk, current_params)
        else:
            processed = chunk

        last_chunk = processed.copy()
        outdata[:] = processed.reshape(-1, 1)

stream = sd.OutputStream(
    samplerate=sr,
    channels=1,
    callback=audio_callback,
    blocksize=CHUNK
)
stream.start()


# 6. Face tracking + UI


mp_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
cap = cv2.VideoCapture(0)

W, H = 1280, 720
hand = HandController(num_dsp=len(DSP_NAMES))

while True:
    ret, cam = cap.read()
    if not ret:
        break

    frame = np.zeros((H, W, 3), dtype=np.uint8)
    frame[:] = (20,25,10)

    small = cv2.resize(cam, (360, 260))
    frame[40:300, 40:400] = small


    rgb = cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)
    res = mp_mesh.process(rgb)

    if res.multi_face_landmarks:
        lm = res.multi_face_landmarks[0].landmark
        params = extract_face_params(lm)

        with audio_lock:
            current_params = params

        for i, v in enumerate(params):
            client.send_message(f"/param{i+1}", float(v))

        draw_face_HUD(frame, params)

    idx, gesture_text = hand.update(cam)
    current_dsp_index = idx

    cv2.putText(frame, f"DSP: {DSP_NAMES[idx]}",
                (450, 690), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0,255,180), 2)

    cv2.putText(frame, f"Gesture: {gesture_text}",
                (450, 650), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, HUD_COLOR, 2)

 
    # 7. Waveform UI

    wave_area = frame[40:500, 450:1250]
    wave_area[:] = (0, 0, 0)

    h2, w2 = wave_area.shape[:2]
    mid = h2 // 2

    with audio_lock:
        chunk = last_chunk.copy()

    L = len(chunk)

    for i in range(w2 - 1):
        i1 = int(i / w2 * L)
        i2 = int((i + 1) / w2 * L)
        y1 = mid + int(chunk[i1] * 200)
        y2 = mid + int(chunk[i2] * 200)
        cv2.line(wave_area, (i, y1), (i+1, y2), HUD_COLOR, 2)


    # 8. FFT UI


    freq_area = frame[520:680, 450:1250]
    freq_area[:] = (10, 10, 10)

    fft = np.abs(np.fft.rfft(chunk))
    fft = fft / (np.max(fft) + 1e-6)

    fh, fw = freq_area.shape[:2]
    bins = 40
    bw = fw // bins

    for i in range(bins):
        s = int(i / bins * len(fft))
        e = int((i+1) / bins * len(fft))
        v = np.mean(fft[s:e])
        h = int(v * fh)
        cv2.rectangle(freq_area,
                      (i*bw, fh-h),
                      (i*bw + bw-2, fh),
                      HUD_COLOR, -1)


    # 9. Show window

    cv2.imshow("Face Tracker + DSP + Real Audio UI", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
stream.stop()
stream.close()
cv2.destroyAllWindows()
