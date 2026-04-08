import argparse
import os
import time

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn

# ====== Config (must match training) ======
CLASSES = ["Open", "Close", "Cut", "Paste", "Maximize", "Minimize"]
SEQ_LEN = 80
INPUT_DIM = 126
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ====== Model Definition (same as in main_gesture_experiments & fine_tune_with_real) ======
class DualStreamTransformer(nn.Module):
    def __init__(self, num_classes, d_model=128, nhead=4, num_layers=2,
                 use_velocity=True, use_pos_encoding=True):
        super().__init__()
        self.use_velocity = use_velocity
        self.use_pos_encoding = use_pos_encoding

        # Spatial stream: position (63)
        self.fc_s = nn.Linear(63, d_model)
        self.pos_s = nn.Parameter(torch.randn(1, SEQ_LEN, d_model))
        enc_layer_s = nn.TransformerEncoderLayer(
            d_model, nhead, batch_first=True, dropout=0.1
        )
        self.enc_s = nn.TransformerEncoder(enc_layer_s, num_layers)

        # Temporal stream: velocity (63)
        if use_velocity:
            self.fc_t = nn.Linear(63, d_model)
            self.pos_t = nn.Parameter(torch.randn(1, SEQ_LEN, d_model))
            enc_layer_t = nn.TransformerEncoderLayer(
                d_model, nhead, batch_first=True, dropout=0.1
            )
            self.enc_t = nn.TransformerEncoder(enc_layer_t, num_layers)

        fusion_dim = d_model * (2 if use_velocity else 1)
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
        # x: [B, T, 126]
        x_pos = x[:, :, :63]
        x_vel = x[:, :, 63:]

        # Spatial stream
        emb_s = self.fc_s(x_pos)
        if self.use_pos_encoding:
            emb_s = emb_s + self.pos_s
        feat_s = self.enc_s(emb_s).mean(dim=1)

        feats = [feat_s]

        # Temporal stream
        if self.use_velocity:
            emb_t = self.fc_t(x_vel)
            if self.use_pos_encoding:
                emb_t = emb_t + self.pos_t
            feat_t = self.enc_t(emb_t).mean(dim=1)
            feats.append(feat_t)

        combined = torch.cat(feats, dim=1)
        return self.fusion_head(combined)


# ====== Skeleton Extraction Helpers ======
def frames_to_126d_sequence(positions):
    """
    positions: list of [63]-dim vectors, len = T_raw
    Return: np.array of shape [SEQ_LEN, 126] (pos + vel)
    """
    if len(positions) == 0:
        # no hand at all, just zeros
        positions = [np.zeros(63, dtype=np.float32)]

    pos = np.array(positions, dtype=np.float32)  # [T, 63]
    vel = np.zeros_like(pos)
    vel[1:] = pos[1:] - pos[:-1]

    feats = np.concatenate([pos, vel], axis=1)  # [T, 126]

    T = feats.shape[0]
    if T >= SEQ_LEN:
        feats = feats[:SEQ_LEN]
    else:
        pad = np.tile(feats[-1:], (SEQ_LEN - T, 1))
        feats = np.concatenate([feats, pad], axis=0)

    return feats  # [80, 126]


def extract_from_video_file(video_path):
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
            # if no hand, repeat last frame or zeros
            if len(positions) > 0:
                positions.append(positions[-1])
            else:
                positions.append([0.0] * 63)

    cap.release()
    hands.close()

    feats = frames_to_126d_sequence(positions)
    return feats


def extract_from_webcam(duration_sec=2.0, cam_index=0):
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print("[Error] Cannot open webcam.")
        return None

    print(f"[Webcam] Recording for ~{duration_sec} seconds. "
          f"Show your gesture (palm facing camera)...")

    positions = []
    start_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Optional: flip for selfie view, comment out if you don't want mirror
        frame = cv2.flip(frame, 1)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(frame_rgb)

        if res.multi_hand_landmarks:
            hand = res.multi_hand_landmarks[0]
            pts = []
            for lm in hand.landmark:
                pts.extend([lm.x, lm.y, lm.z])
            positions.append(pts)
        else:
            if len(positions) > 0:
                positions.append(positions[-1])
            else:
                positions.append([0.0] * 63)

        # Show preview window (optional, close with 'q')
        cv2.putText(frame, "Recording... Press 'q' to stop.",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 255), 2)
        cv2.imshow("real_demo_mediapipe", frame)

        if (time.time() - start_time) > duration_sec:
            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    hands.close()
    cv2.destroyAllWindows()

    feats = frames_to_126d_sequence(positions)
    return feats


# ====== Prediction Helper ======
def load_model():
    model = DualStreamTransformer(len(CLASSES),
                                  use_velocity=True,
                                  use_pos_encoding=True).to(DEVICE)

    # prefer finetuned weights if available
    finetuned_path = "checkpoints/DualStream_Full_finetuned.pth"
    pretrain_path = "checkpoints/DualStream_Full_best.pth"

    if os.path.exists(finetuned_path):
        ckpt_path = finetuned_path
    else:
        ckpt_path = pretrain_path

    print(f"[Model] Loading weights from {ckpt_path}")
    state = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_and_print(model, feats):
    # feats: [T, 126] => [1, T, 126]
    x = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)[0]  # [num_classes]
        probs = torch.softmax(logits, dim=0).cpu().numpy()

    # sort top-3
    idxs = np.argsort(-probs)[:3]

    print("\n🔮 Prediction Result:")
    print("-" * 30)
    for i in idxs:
        print(f"  {CLASSES[i]:<9}: {probs[i]*100:6.2f}%")
    print("-" * 30)


# ====== Main ======
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None,
                        help="Path to a gesture video (mp4). If not provided, use webcam.")
    parser.add_argument("--duration", type=float, default=2.0,
                        help="Recording duration in seconds for webcam mode.")
    args = parser.parse_args()

    print("Running on device:", DEVICE)

    model = load_model()

    if args.video is not None:
        if not os.path.exists(args.video):
            print(f"[Error] Video file not found: {args.video}")
            return
        print(f"[Mode] Video file: {args.video}")
        feats = extract_from_video_file(args.video)
    else:
        print("[Mode] Webcam")
        feats = extract_from_webcam(duration_sec=args.duration)

    if feats is None:
        print("[Error] No features extracted.")
        return

    predict_and_print(model, feats)


if __name__ == "__main__":
    main()

