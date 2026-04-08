import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F
import os
import glob

# 引入你的模型定义 (确保 main_gesture_experiments.py 在同一目录)
from main_gesture_experiments import DualStreamTransformer, CLASSES, SEQ_LEN, DEVICE

# === 配置 ===
VIDEO_FOLDER = "/home/lynn/3.Haofei/real_videos"
TARGET_CLASS = "Open"  # 我们现在只验证 Open
MODEL_PATH = "checkpoints/DualStream_Full_best.pth" # 加载你训练好的模型
SCALE_FACTOR = 10.0    # 必须与训练/Demo保持一致的放大系数

# 初始化 MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, # 视频模式
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def extract_features(video_path):
    cap = cv2.VideoCapture(video_path)
    frames_landmarks = []
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # 转换颜色
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)
        
        if results.multi_hand_landmarks:
            # 取第一只手
            hand = results.multi_hand_landmarks[0]
            coords = []
            for lm in hand.landmark:
                coords.extend([lm.x, lm.y, lm.z])
            frames_landmarks.append(coords)
            
    cap.release()
    
    if len(frames_landmarks) == 0:
        return None
        
    # === 数据预处理 (与 Demo 逻辑一致) ===
    # 1. 转 Numpy [T, 63]
    pos = np.array(frames_landmarks, dtype=np.float32)
    
    # 2. Root-Relative Normalization (关键修正)
    root = pos[:, 0:3].copy() # 手腕坐标
    pos[:, 0:3] = 0.0
    # 使用 tile 重复 root 以匹配 (x,y,z, x,y,z...)
    pos[:, 3:] -= np.tile(root, (1, 20))
    
    # 3. 尺度放大
    pos = pos * SCALE_FACTOR
    
    # 4. 计算速度
    vel = np.zeros_like(pos)
    vel[1:] = pos[1:] - pos[:-1]
    
    # 5. 拼接 [T, 126]
    seq = np.concatenate([pos, vel], axis=1)
    
    # 6. 长度对齐 (Padding/Truncating)
    L = seq.shape[0]
    if L >= SEQ_LEN:
        seq = seq[:SEQ_LEN]
    else:
        # 重复最后一帧填充
        pad = np.repeat(seq[-1:], SEQ_LEN - L, axis=0)
        seq = np.concatenate([seq, pad], axis=0)
        
    return seq

def main():
    # 1. 加载模型
    print(f"Loading model from {MODEL_PATH}...")
    model = DualStreamTransformer(len(CLASSES), use_velocity=True, use_pos_encoding=True)
    
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.to(DEVICE).eval()
    else:
        print("❌ Error: 模型文件不存在！请检查路径。")
        return

    # 2. 查找视频文件
    search_pattern = os.path.join(VIDEO_FOLDER, "open_*.mp4")
    files = sorted(glob.glob(search_pattern))
    
    if not files:
        print(f"❌ 在 {VIDEO_FOLDER} 没有找到 open_*.mp4 文件")
        return
        
    print(f"🔍 找到 {len(files)} 个视频文件，开始验证...")
    print("-" * 60)
    print(f"{'Filename':<20} | {'Pred Class':<10} | {'Conf':<8} | {'Result':<10}")
    print("-" * 60)
    
    correct_count = 0
    total_count = 0
    
    for video_file in files:
        filename = os.path.basename(video_file)
        
        # 提取特征
        seq = extract_features(video_file)
        
        if seq is None:
            print(f"{filename:<20} | {'ERROR':<10} | {'N/A':<8} | ⚠️ No Hands")
            continue
            
        # 推理
        input_tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            logits = model(input_tensor)
            probs = F.softmax(logits, dim=1)[0]
            
            top_conf, top_idx = torch.max(probs, 0)
            pred_class = CLASSES[top_idx.item()]
            
        # 统计
        is_correct = (pred_class == TARGET_CLASS)
        if is_correct:
            correct_count += 1
        total_count += 1
        
        status = "✅ PASS" if is_correct else f"❌ {pred_class}"
        print(f"{filename:<20} | {pred_class:<10} | {top_conf:.1%} | {status}")

    print("-" * 60)
    if total_count > 0:
        acc = correct_count / total_count
        print(f"📊 最终结果: {correct_count}/{total_count} 正确")
        print(f"🏆 准确率 (Accuracy): {acc:.2%}")
    else:
        print("没有处理任何有效视频。")

if __name__ == "__main__":
    main()
