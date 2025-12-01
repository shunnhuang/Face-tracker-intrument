import numpy as np

prev_x = 0.0
prev_y = 0.0

def process(chunk, params, sr=44100):
    global prev_x, prev_y

    mouthOpen, mouthWide, browRaise, headYaw, headPitch = params

    cutoff = 200 + mouthOpen * 5800
    Q = 0.5 + mouthWide * 20
    drive = 1.0 + browRaise * 10
    pan = (headYaw - 0.5) * 0.8
    mix = 0.1 + headPitch * 0.9

    w0 = 2 * np.pi * cutoff / sr
    alpha = np.sin(w0) / (2 * Q)

    b0 = (1 - np.cos(w0)) / 2
    b1 = 1 - np.cos(w0)
    b2 = (1 - np.cos(w0)) / 2
    a0 = 1 + alpha
    a1 = -2 * np.cos(w0)
    a2 = 1 - alpha

    b0 /= a0
    b1 /= a0
    b2 /= a0
    a1 /= a0
    a2 /= a0

    driven = np.tanh(chunk * drive)

    y = np.zeros_like(driven)
    x1 = prev_x
    y1 = prev_y
    x2 = 0.0
    y2 = 0.0

    for i in range(len(driven)):
        x0 = driven[i]
        y0 = b0*x0 + b1*x1 + b2*x2 - a1*y1 - a2*y2
        y[i] = y0
        x2 = x1
        x1 = x0
        y2 = y1
        y1 = y0

    prev_x = x1
    prev_y = y1

    mixed = (1 - mix) * chunk + mix * y

    left = mixed * (1 - pan)
    right = mixed * (1 + pan)
    mono = (left + right) * 0.5

    mono = np.clip(mono, -1.0, 1.0)

    return mono.astype(np.float32)
