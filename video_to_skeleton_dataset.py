import os
import numpy as np
import mediapipe as mp
import cv2

SEQ_LEN = 80  # must match your training setup
CLASSES = ["open", "close", "cut", "paste", "maximize", "minimize"]

def extract_126D_from_video(video_path):
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(video_path)
    positions = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(frame_rgb)

        if res.multi_hand_landmarks:
            hand = res.multi_hand_landmarks[0]
            pts = []
            for lm in hand.landmark:
                pts.extend([lm.x, lm.y, lm.z])
            positions.append(pts)
        else:
            # If no hand detected, repeat last frame (or zeros)
            if len(positions) > 0:
                positions.append(positions[-1])
            else:
                positions.append([0.0] * 63)

    cap.release()
    hands.close()

    positions = np.array(positions, dtype=np.float32)
    velocities = np.zeros_like(positions)
    velocities[1:] = positions[1:] - positions[:-1]

    # concat → [T, 126]
    feats = np.concatenate([positions, velocities], axis=1)

    # pad/truncate to SEQ_LEN=80
    T = feats.shape[0]
    if T >= SEQ_LEN:
        feats = feats[:SEQ_LEN]
    else:
        pad = np.tile(feats[-1:], (SEQ_LEN - T, 1))
        feats = np.concatenate([feats, pad], axis=0)

    return feats  # shape [80, 126]


def label_from_filename(fname):
    fname = fname.lower()
    for idx, cls in enumerate(CLASSES):
        if fname.startswith(cls):
            return idx
    return None


def main():
    ROOT = "/home/lynn/3.Haofei/real_videos"
    X_real = []
    y_real = []

    for f in os.listdir(ROOT):
        if f.lower().endswith(".mp4"):
            label = label_from_filename(f)
            if label is None:
                print(f"[Warning] Skip file (no class match): {f}")
                continue

            path = os.path.join(ROOT, f)
            print(f"Processing: {path} → label={label}")

            feats = extract_126D_from_video(path)
            X_real.append(feats)
            y_real.append(label)

    X_real = np.array(X_real, dtype=np.float32)
    y_real = np.array(y_real, dtype=np.int64)

    print(f"\nDone! Extracted {len(X_real)} samples.")
    print("X_real shape:", X_real.shape)
    print("y_real shape:", y_real.shape)

    np.savez("real_dataset.npz", X=X_real, y=y_real)
    print("\nSaved → real_dataset.npz")


if __name__ == "__main__":
    main()

