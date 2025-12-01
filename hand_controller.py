# hand_controller.py
# ------------------------------------------------------
# Hand gesture controller:
# - Uses MediaPipe Hands
# - Detects index + middle fingertips close together
# - Slide up → next DSP mode
# - Slide down → previous DSP mode
# - Returns (dsp_mode, gesture_text)
# ------------------------------------------------------

import mediapipe as mp
import cv2
import numpy as np

class HandController:
    def __init__(self, num_dsp=1):
        # Ensure at least 1 DSP mode (safety)
        self.num_dsp = max(1, int(num_dsp))

        self.hands = mp.solutions.hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.dsp_mode = 0
        self.prev_y = None
        self.gesture_text = "NO HAND"

        # Move thresholds
        self.slide_thresh = 0.02   # how much y change is considered a slide
        self.fingers_close_thresh = 0.05  # how close index+middle must be

    def update(self, frame):
        """Process current frame, update DSP mode and return (mode, gesture_text)."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        if not res.multi_hand_landmarks:
            self.prev_y = None
            self.gesture_text = "NO HAND"
            return self.dsp_mode, self.gesture_text

        lm = res.multi_hand_landmarks[0].landmark

        index_tip  = lm[8]
        middle_tip = lm[12]

        # Check how close the two fingertips are (in normalized coordinates)
        dist_im = np.linalg.norm(
            np.array([index_tip.x, index_tip.y]) -
            np.array([middle_tip.x, middle_tip.y])
        )

        if dist_im > self.fingers_close_thresh:
            # Fingers are not "together" → ignore gesture
            self.prev_y = None
            self.gesture_text = "FINGERS APART"
            return self.dsp_mode, self.gesture_text

        # Use the average y position of the two fingertips
        cur_y = (index_tip.y + middle_tip.y) / 2.0

        if self.prev_y is None:
            self.prev_y = cur_y
            self.gesture_text = "HOLD"
            return self.dsp_mode, self.gesture_text

        dy = cur_y - self.prev_y

        if dy < -self.slide_thresh:
            # Slide up → next DSP
            self.dsp_mode = (self.dsp_mode + 1) % self.num_dsp
            self.gesture_text = "SLIDE UP"
        elif dy > self.slide_thresh:
            # Slide down → previous DSP
            self.dsp_mode = (self.dsp_mode - 1) % self.num_dsp
            self.gesture_text = "SLIDE DOWN"
        else:
            self.gesture_text = "HOLD"

        self.prev_y = cur_y
        return self.dsp_mode, self.gesture_text
