import os
import cv2
import torch
import torch.nn as nn
import numpy as np

from PIL import Image
from torchvision import models, transforms

# =========================================================
# CONFIG
# =========================================================

CAMERA_INDEX = 0
MODEL_PATH = "models/corner_card_model.pth"
OUTPUT_DIR = "captured_cards_corner_model"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MIN_CARD_AREA = 5000
MAX_CARD_AREA = 300000
EPSILON_FACTOR = 0.02

MIN_ASPECT_RATIO = 1.2
MAX_ASPECT_RATIO = 1.8

MAX_CARDS = 5

# =========================================================
# FORCE CPU
# =========================================================

device = torch.device("cpu")

# =========================================================
# LABELS
# =========================================================

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
SUITS = ["clubs", "diamonds", "hearts", "spades"]

# =========================================================
# MODEL
# =========================================================

class CornerCardNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.mobilenet_v2(weights=None)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=0.2)
        self.rank_head = nn.Linear(1280, 13)
        self.suit_head = nn.Linear(1280, 4)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        rank_logits = self.rank_head(x)
        suit_logits = self.suit_head(x)
        return rank_logits, suit_logits

# =========================================================
# LOAD CHECKPOINT + SETTINGS
# =========================================================

checkpoint = torch.load(MODEL_PATH, map_location=device)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
    IMG_SIZE = checkpoint.get("img_size", 160)
    CORNER_W_FRAC = checkpoint.get("corner_w_frac", 0.32)
    CORNER_H_FRAC = checkpoint.get("corner_h_frac", 0.24)
else:
    raise ValueError("Expected checkpoint with model_state_dict, img_size, corner_w_frac, corner_h_frac")

clean_state_dict = {}
for k, v in state_dict.items():
    if k.startswith("module."):
        clean_state_dict[k[len("module."):]] = v
    else:
        clean_state_dict[k] = v

model = CornerCardNet()
model.load_state_dict(clean_state_dict)
model = model.to(device)
model.eval()

eval_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

print(f"Loaded corner model from {MODEL_PATH} on CPU")
print(f"Using img_size={IMG_SIZE}, corner_w_frac={CORNER_W_FRAC}, corner_h_frac={CORNER_H_FRAC}")

# =========================================================
# CORNER CROP
# =========================================================

def crop_corner_from_bgr(card_bgr, corner_w_frac=0.32, corner_h_frac=0.24):
    h, w = card_bgr.shape[:2]
    cw = max(1, int(w * corner_w_frac))
    ch = max(1, int(h * corner_h_frac))
    return card_bgr[0:ch, 0:cw]

# =========================================================
# INFERENCE
# =========================================================

def predict_card_bgr(full_card_bgr: np.ndarray):
    """
    Predict rank and suit from the top-left corner of a warped full-card crop.
    Returns:
      card_tuple: (rank, suit)
      rank_conf: float
      suit_conf: float
    """
    corner_bgr = crop_corner_from_bgr(
        full_card_bgr,
        corner_w_frac=CORNER_W_FRAC,
        corner_h_frac=CORNER_H_FRAC,
    )

    rgb = cv2.cvtColor(corner_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    x = eval_tfms(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        rank_logits, suit_logits = model(x)

        rank_probs = torch.softmax(rank_logits, dim=1)
        suit_probs = torch.softmax(suit_logits, dim=1)

        rank_idx = rank_probs.argmax(dim=1).item()
        suit_idx = suit_probs.argmax(dim=1).item()

        rank_conf = rank_probs[0, rank_idx].item()
        suit_conf = suit_probs[0, suit_idx].item()

    card_tuple = (RANKS[rank_idx], SUITS[suit_idx])
    return card_tuple, rank_conf, suit_conf, corner_bgr

# =========================================================
# RECTANGLE / CARD DETECTION
# =========================================================

def order_box_points(pts):
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect

def four_point_warp(image, pts):
    rect = order_box_points(pts)
    (tl, tr, br, bl) = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = int(max(width_a, width_b))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = int(max(height_a, height_b))

    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (max_width, max_height))

    h, w = warped.shape[:2]
    if w > h:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)

    return warped

def detect_card_rectangles(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blur, 50, 150)

    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges = cv2.erode(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_CARD_AREA or area > MAX_CARD_AREA:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, EPSILON_FACTOR * peri, True)

        if len(approx) != 4:
            continue

        x, y, w, h = cv2.boundingRect(approx)
        if w == 0 or h == 0:
            continue

        aspect_ratio = max(w, h) / min(w, h)
        if aspect_ratio < MIN_ASPECT_RATIO or aspect_ratio > MAX_ASPECT_RATIO:
            continue

        pts = approx.reshape(4, 2).astype("float32")
        warped = four_point_warp(frame_bgr, pts)

        cx = x + w / 2.0

        detections.append({
            "contour": cnt,
            "approx": approx,
            "cx": cx,
            "warp": warped,
            "bbox": (x, y, w, h),
            "area": area,
        })

    detections.sort(key=lambda d: d["cx"])
    return detections

# =========================================================
# MAIN PROGRAM
# =========================================================

def cameraCodeOutput(show_snapshot_on_space=1):
    if show_snapshot_on_space not in (0, 1):
        raise ValueError("show_snapshot_on_space must be 0 or 1")

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Could not open webcam.")
        print("Try changing CAMERA_INDEX from 0 to 1.")
        return None

    print("Controls:")
    print("  SPACE = capture frame and detect cards")
    print("  Q     = quit")
    print(f"  Pop-up screenshot after SPACE: {'ON' if show_snapshot_on_space else 'OFF'}")

    community_cards = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from webcam.")
            break

        display = frame.copy()
        cv2.putText(
            display,
            "SPACE: capture  |  Q: quit",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Webcam", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == 32:  # SPACE
            snapshot = frame.copy()
            detections = detect_card_rectangles(snapshot)

            if len(detections) == 0:
                print("No card-like rectangles found.")
                continue

            detections = detections[:MAX_CARDS]

            annotated = snapshot.copy()
            community_cards = []

            print(f"\nDetected {len(detections)} candidate cards:")

            for i, det in enumerate(detections):
                x, y, w, h = det["bbox"]
                full_card = det["warp"]

                full_crop_path = os.path.join(OUTPUT_DIR, f"card_{i+1}_full.jpg")
                cv2.imwrite(full_crop_path, full_card)

                card_tuple, rank_conf, suit_conf, corner_bgr = predict_card_bgr(full_card)
                community_cards.append(card_tuple)

                corner_path = os.path.join(OUTPUT_DIR, f"card_{i+1}_corner.jpg")
                cv2.imwrite(corner_path, corner_bgr)

                short_label = f"{card_tuple[0]}-{card_tuple[1][0].upper()}"

                cv2.drawContours(annotated, [det["approx"]], -1, (0, 255, 0), 3)
                cv2.putText(
                    annotated,
                    short_label,
                    (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2
                )

                print(
                    f"  card_{i+1}: {card_tuple} "
                    f"(rank_conf={rank_conf:.3f}, suit_conf={suit_conf:.3f}) "
                    f"saved full={full_crop_path}, corner={corner_path}"
                )

            print("community_cards =", community_cards)

            if show_snapshot_on_space == 1:
                cv2.imshow("Detected Cards", annotated)
                cv2.waitKey(500)  # optional brief preview

            break

    cap.release()
    cv2.destroyAllWindows()
    return community_cards
