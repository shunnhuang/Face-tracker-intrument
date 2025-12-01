import cv2
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write
import queue

SAMPLE_RATE = 44100
CHANNELS = 1
audio_queue = queue.Queue()

def audio_callback(indata, frames, time, status):
    audio_queue.put(indata.copy())

def draw_text(frame, text, x, y, scale=0.8, color=(100,255,120)):
    cv2.putText(frame, text, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)

def draw_box(frame, x, y, w, h, color=(80,255,80)):
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

def record_music():
    #"""录音界面，返回 recorded.wav"""
    W, H = 800, 400
    cv2.namedWindow("Recorder", cv2.WINDOW_NORMAL)

    audio_buffer = []
    recording = False

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        callback=audio_callback
    )

    while True:
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        frame[:] = (20,25,10)

        draw_text(frame, "MUSIC RECORDER", 40, 50)

        draw_box(frame, 40, 100, W-80, 200)

        if not recording:
            draw_text(frame, "PRESS ENTER TO START RECORDING", 60, 180)
        else:
            draw_text(frame, "RECORDING... PRESS ENTER TO STOP", 60, 180)

            while not audio_queue.empty():
                audio_buffer.append(audio_queue.get())

            # 画电平条
            if len(audio_buffer) > 0:
                chunk = audio_buffer[-1]
                rms = float(np.sqrt(np.mean(chunk**2)))
                lvl = min(1.0, rms * 40)
                bar_w = int(lvl * 500)
                cv2.rectangle(frame, (60, 230), (60 + bar_w, 250), (100,255,120), -1)

        cv2.imshow("Recorder", frame)
        k = cv2.waitKey(1) & 0xFF

        if k == 13:  # ENTER
            recording = not recording
            if recording:
                audio_buffer = []
                while not audio_queue.empty():
                    audio_queue.get()
                stream.start()
            else:
                stream.stop()
                if len(audio_buffer) > 0:
                    audio = np.concatenate(audio_buffer, axis=0)
                    audio = np.int16(audio / np.max(np.abs(audio)) * 32767)
                    write("recorded.wav", SAMPLE_RATE, audio)

                cv2.destroyWindow("Recorder")
                return "recorded.wav"

        if k == 27:  # ESC
            cv2.destroyWindow("Recorder")
            return None
