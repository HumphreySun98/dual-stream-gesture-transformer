import os, cv2, numpy as np
import mediapipe as mp

# --------- CONFIG ---------
SRC_IMG = "figures/gestures.jpg"          # 你的那张 2x3 合图
OUT_DIR = "figures/skeleton"              # 中间产物目录
OUT_GRID = "figures/gestures_skeleton_grid.png"  # 最终拼图
TGT_W, TGT_H = 420, 420                   # 每块统一尺寸，便于排版
TITLES = ["Open", "Close", "Cut", "Paste", "Maximize", "Minimize"]  # 6格标题
FONT = cv2.FONT_HERSHEY_SIMPLEX
# --------------------------

os.makedirs(OUT_DIR, exist_ok=True)

# 1) 读取整张图并均匀切成 2x3
img = cv2.imread(SRC_IMG)
if img is None:
    raise FileNotFoundError(f"Cannot read {SRC_IMG}")

H, W = img.shape[:2]
rows, cols = 2, 3
cell_w, cell_h = W // cols, H // rows

tiles = []
for r in range(rows):
    for c in range(cols):
        y0, y1 = r * cell_h, (r+1) * cell_h
        x0, x1 = c * cell_w, (c+1) * cell_w
        tile = img[y0:y1, x0:x1].copy()
        tile = cv2.resize(tile, (TGT_W, TGT_H))
        tiles.append(tile)

# 2) MediaPipe 叠加骨架
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

def overlay_skeleton(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    with mp_hands.Hands(static_image_mode=True, max_num_hands=1) as hands:
        res = hands.process(rgb)
        out = bgr.copy()
        if res.multi_hand_landmarks:
            for hand in res.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    out, hand, mp_hands.HAND_CONNECTIONS,
                    mp_style.get_default_hand_landmarks_style(),
                    mp_style.get_default_hand_connections_style()
                )
        return out

overlaid = []
for i, tile in enumerate(tiles):
    out = overlay_skeleton(tile)
    # 在底部加手势标题（白底字清晰）
    pad = 36
    canvas = np.full((TGT_H+pad, TGT_W, 3), 255, dtype=np.uint8)
    canvas[:TGT_H] = out
    text = TITLES[i] if i < len(TITLES) else f"Gesture {i+1}"
    (tw, th), bl = cv2.getTextSize(text, FONT, 0.8, 2)
    tx = (TGT_W - tw) // 2
    ty = TGT_H + pad//2 + th//2
    cv2.putText(canvas, text, (tx, ty), FONT, 0.8, (0,0,0), 2, cv2.LINE_AA)
    overlaid.append(canvas)
    cv2.imwrite(os.path.join(OUT_DIR, f"overlay_{i+1}.png"), canvas)

# 3) 拼成 2x3 网格（带 8px 间隔）
gap = 8
row_imgs = []
for r in range(rows):
    row = overlaid[r*cols:(r+1)*cols]
    row_w = sum(img.shape[1] for img in row) + gap*(cols-1)
    row_h = max(img.shape[0] for img in row)
    canvas = np.full((row_h, row_w, 3), 255, dtype=np.uint8)
    x = 0
    for im in row:
        h, w = im.shape[:2]
        canvas[0:h, x:x+w] = im
        x += w + gap
    row_imgs.append(canvas)

Htot = sum(im.shape[0] for im in row_imgs) + gap*(rows-1)
Wtot = max(im.shape[1] for im in row_imgs)
grid = np.full((Htot, Wtot, 3), 255, dtype=np.uint8)
y = 0
for im in row_imgs:
    h, w = im.shape[:2]
    grid[y:y+h, 0:w] = im
    y += h + gap

cv2.imwrite(OUT_GRID, grid)
print(f"[OK] Saved skeleton grid to: {OUT_GRID}")
print(f"(Individual overlays in: {OUT_DIR})")
