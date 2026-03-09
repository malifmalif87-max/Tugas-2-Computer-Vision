"""
==========================================================================
 SIMULATOR EFEK LENSA KAMERA
 Project 2 — Praktikum Komputer Vision

 Fitur:
   (a) Simulasi focal length berbeda (wide, normal, tele)
   (b) Simulasi depth of field (bokeh)
   (c) Simulasi distorsi barrel dan pincushion
   (d) Simulasi vignette effect
   (e) Simulasi chromatic aberration
   (f) Perbandingan side-by-side antar "lensa"
   (g) Mode interaktif dengan slider parameter

 Dependensi: opencv-python, numpy, matplotlib
==========================================================================
"""

import cv2
import numpy as np
import os
import sys
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ======================== KONFIGURASI PATH ========================

SCRIPT_DIR     = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR     = os.path.join(SCRIPT_DIR, "sample_data")
SCREENSHOT_DIR = os.path.join(SCRIPT_DIR, "screenshots")
KALIBRASI_DIR  = os.path.join(SCRIPT_DIR, "hasil_kalibrasi")

for _d in [SAMPLE_DIR, SCREENSHOT_DIR, KALIBRASI_DIR]:
    os.makedirs(_d, exist_ok=True)


# ======================== PEMBUATAN SCENE 3D SINTETIS ========================

def buat_scene_sintetis_v2(width=1200, height=800):
    """
    Membuat scene 3D sintetis IMPROVED dengan warna lebih cerah dan colorful.
    Scene dengan langit gradien cerah, object berwarna, DOF yang jelas.
    Returns: (img_bgr uint8, depth_map float32)
    """
    img   = np.zeros((height, width, 3), dtype=np.uint8)
    depth = np.ones((height, width), dtype=np.float32) * 100.0
    mid   = height // 2

    # --- Langit gradien CERAH (biru cerah ke putih) ---
    t = np.linspace(0, 1, mid).reshape(-1, 1)
    sky = np.zeros((mid, width, 3), dtype=np.uint8)
    # Gradien dari biru terang ke putih
    sky[:, :, 0] = np.clip(100 + 155 * t, 0, 255).astype(np.uint8)  # B: 100->255
    sky[:, :, 1] = np.clip(150 + 105 * t, 0, 255).astype(np.uint8)  # G: 150->255
    sky[:, :, 2] = np.clip(220 + 35 * t, 0, 255).astype(np.uint8)   # R: 220->255
    img[:mid] = sky

    # --- Bukit/Gunung dengan warna lebih cerah ---
    pts_top = []
    for x in range(0, width + 1, 3):
        mh = int(mid - 50
                 + 40 * np.sin(x * 0.010)
                 + 25 * np.sin(x * 0.025)
                 + 15 * np.cos(x * 0.005))
        pts_top.append([x, mh])
    pts = pts_top + [[width, mid], [0, mid]]
    # Warna hijau lebih cerah
    cv2.fillPoly(img, [np.array(pts)], (85, 155, 75))
    mask_mt = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask_mt, [np.array(pts)], 255)
    depth[mask_mt > 0] = 85.0

    # --- Tanah dengan perspektif (lebih terang) ---
    t_g = np.linspace(0, 1, height - mid).reshape(-1, 1)
    ground = np.zeros((height - mid, width, 3), dtype=np.uint8)
    ground[:, :, 0] = np.clip(80 + 50 * t_g, 0, 255).astype(np.uint8)   # B
    ground[:, :, 1] = np.clip(140 + 50 * t_g, 0, 255).astype(np.uint8)  # G
    ground[:, :, 2] = np.clip(100 + 60 * t_g, 0, 255).astype(np.uint8)  # R
    img[mid:] = ground
    depth_ground = 78.0 * (1 - t_g) + 2.0 * t_g
    depth[mid:] = np.broadcast_to(depth_ground, (height - mid, width))

    # Garis grid di tanah
    for y in range(mid, height, 25):
        base = img[y, width // 2].astype(int)
        color = tuple(int(min(c + 30, 255)) for c in base)
        cv2.line(img, (0, y), (width, y), color, 1)

    # --- Object dengan warna VIBRANT ---
    objs = [
        (int(width * 0.78), int(height * 0.30), 55, (30, 50, 255), 72),      # Merah cerah
        (int(width * 0.18), int(height * 0.35), 50, (50, 200, 255), 52),     # Orange cerah
        (int(width * 0.48), int(height * 0.40), 65, (50, 220, 100), 32),     # Hijau cerah
        (int(width * 0.13), int(height * 0.50), 52, (255, 200, 50), 14),     # Cyan cerah
        (int(width * 0.72), int(height * 0.54), 60, (255, 100, 200), 7),     # Magenta cerah
    ]
    for cx, cy, r, color, d in objs:
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
        # Highlight lebih terang
        highlight = tuple(min(255, c + 100) for c in color)
        cv2.circle(img, (cx - r // 3, cy - r // 3), r // 3,
                   highlight, -1, cv2.LINE_AA)
        cv2.circle(depth, (cx, cy), r, float(d), -1)

    # --- Pohon dengan warna lebih cerah ---
    trees = [
        (int(width * 0.06), int(height * 0.38), 32, 52, 75),
        (int(width * 0.55), int(height * 0.35), 28, 46, 60),
        (int(width * 0.90), int(height * 0.37), 26, 42, 68),
    ]
    for tx, ty, tw, th, td in trees:
        cv2.rectangle(img, (tx - 4, ty), (tx + 4, ty + th), (40, 80, 50), -1)
        cv2.circle(img, (tx, ty - 12), tw, (50, 180, 80), -1, cv2.LINE_AA)
        cv2.circle(img, (tx, ty - 12), tw - 8, (70, 200, 110), -1, cv2.LINE_AA)
        cv2.circle(depth, (tx, ty - 12), tw, float(td), -1)

    # --- Awan lebih cerah ---
    for cx_f, cy_f, rr in [(0.25, 0.08, 50), (0.60, 0.12, 60), (0.85, 0.06, 42)]:
        cx_a, cy_a = int(width * cx_f), int(height * cy_f)
        cv2.ellipse(img, (cx_a, cy_a), (rr, rr // 2), 0, 0, 360,
                    (255, 255, 255), -1, cv2.LINE_AA)

    return img, depth


def buat_scene_sintetis(width=1200, height=800):
    """
    Membuat scene 3D sintetis dengan langit, gunung, tanah perspektif,
    dan objek-objek pada kedalaman berbeda.
    Returns: (img_bgr uint8, depth_map float32)
    """
    img   = np.zeros((height, width, 3), dtype=np.uint8)
    depth = np.ones((height, width), dtype=np.float32) * 100.0
    mid   = height // 2

    # --- Langit gradien ---
    t = np.linspace(0, 1, mid).reshape(-1, 1)
    sky = np.zeros((mid, width, 3), dtype=np.uint8)
    sky[:, :, 0] = np.clip(230 - 80 * t, 0, 255).astype(np.uint8)
    sky[:, :, 1] = np.clip(195 - 55 * t, 0, 255).astype(np.uint8)
    sky[:, :, 2] = np.clip(135 - 55 * t, 0, 255).astype(np.uint8)
    img[:mid] = sky

    # --- Gunung ---
    pts_top = []
    for x in range(0, width + 1, 3):
        mh = int(mid - 60
                 + 35 * np.sin(x * 0.011)
                 + 22 * np.sin(x * 0.028)
                 + 12 * np.cos(x * 0.006))
        pts_top.append([x, mh])
    pts = pts_top + [[width, mid], [0, mid]]
    cv2.fillPoly(img, [np.array(pts)], (100, 120, 85))
    mask_mt = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask_mt, [np.array(pts)], 255)
    depth[mask_mt > 0] = 88.0

    # --- Tanah dengan perspektif ---
    t_g = np.linspace(0, 1, height - mid).reshape(-1, 1)
    ground = np.zeros((height - mid, width, 3), dtype=np.uint8)
    ground[:, :, 0] = np.clip(35 + 25 * t_g, 0, 255).astype(np.uint8)
    ground[:, :, 1] = np.clip(75 + 75 * t_g, 0, 255).astype(np.uint8)
    ground[:, :, 2] = np.clip(30 + 20 * t_g, 0, 255).astype(np.uint8)
    img[mid:] = ground
    depth_ground = 78.0 * (1 - t_g) + 2.0 * t_g
    depth[mid:] = np.broadcast_to(depth_ground, (height - mid, width))

    # Garis grid horizontal di tanah
    for y in range(mid, height, 25):
        base = img[y, width // 2].astype(int)
        color = tuple(int(min(c + 20, 255)) for c in base)
        cv2.line(img, (0, y), (width, y), color, 1)

    # --- Objek (bola berwarna pada kedalaman berbeda) ---
    objs = [
        (int(width * 0.78), int(height * 0.32), 52, (25, 25, 200), 72),
        (int(width * 0.18), int(height * 0.36), 45, (185, 85, 25), 52),
        (int(width * 0.48), int(height * 0.42), 62, (35, 175, 35), 32),
        (int(width * 0.13), int(height * 0.52), 48, (45, 195, 215), 14),
        (int(width * 0.72), int(height * 0.56), 58, (195, 45, 195), 7),
    ]
    for cx, cy, r, color, d in objs:
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
        highlight = tuple(min(255, c + 80) for c in color)
        cv2.circle(img, (cx - r // 3, cy - r // 3), r // 3,
                   highlight, -1, cv2.LINE_AA)
        cv2.circle(depth, (cx, cy), r, float(d), -1)

    # --- Pohon sederhana ---
    trees = [
        (int(width * 0.06), int(height * 0.40), 28, 48, 75),
        (int(width * 0.55), int(height * 0.37), 24, 42, 60),
        (int(width * 0.90), int(height * 0.39), 22, 38, 68),
    ]
    for tx, ty, tw, th, td in trees:
        cv2.rectangle(img, (tx - 4, ty), (tx + 4, ty + th), (28, 55, 38), -1)
        cv2.circle(img, (tx, ty - 12), tw, (22, 128, 28), -1, cv2.LINE_AA)
        cv2.circle(img, (tx, ty - 12), tw - 8, (28, 148, 32), -1, cv2.LINE_AA)
        cv2.circle(depth, (tx, ty - 12), tw, float(td), -1)

    # --- Awan ---
    for cx_f, cy_f, rr in [(0.25, 0.08, 45), (0.60, 0.12, 55), (0.85, 0.06, 38)]:
        cx_a, cy_a = int(width * cx_f), int(height * cy_f)
        cv2.ellipse(img, (cx_a, cy_a), (rr, rr // 2), 0, 0, 360,
                    (235, 230, 225), -1, cv2.LINE_AA)

    return img, depth


# ======================== EFEK LENSA ========================

def efek_focal_length(img, focal_mm=50):
    """
    (a) Simulasi focal length dengan cropping dari center.
    Focal kecil = wide (lebih banyak scene).
    Focal besar = tele (zoom in).
    """
    h, w = img.shape[:2]
    crop_ratio = np.clip(28.0 / max(focal_mm, 1), 0.08, 1.0)
    cw, ch = int(w * crop_ratio), int(h * crop_ratio)
    x1, y1 = (w - cw) // 2, (h - ch) // 2
    cropped = img[y1:y1 + ch, x1:x1 + cw]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


def _crop_depth(depth, focal_mm):
    """Crop depth map sesuai focal length."""
    h, w = depth.shape
    crop_ratio = np.clip(28.0 / max(focal_mm, 1), 0.08, 1.0)
    cw, ch = int(w * crop_ratio), int(h * crop_ratio)
    x1, y1 = (w - cw) // 2, (h - ch) // 2
    cropped = depth[y1:y1 + ch, x1:x1 + cw]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_NEAREST)


def efek_depth_of_field(img, depth_map, focus_depth=35.0, f_stop=2.8):
    """
    (b) Simulasi depth of field (bokeh).
    f_stop kecil = DOF dangkal (blur kuat di luar fokus).
    f_stop besar = DOF lebar (tajam semua).
    """
    h, w = img.shape[:2]
    diff = np.abs(depth_map - focus_depth)
    max_d = max(diff.max(), 1.0)
    blur_norm = np.clip(diff / max_d * (12.0 / max(f_stop, 0.5)), 0, 1)

    N = 6
    blurs = [img.astype(np.float32)]
    for i in range(1, N):
        k = 2 * (i * 5) + 1
        blurs.append(cv2.GaussianBlur(img, (k, k), 0).astype(np.float32))

    stack = np.stack(blurs)                       # (N, h, w, 3)
    lf    = blur_norm * (N - 1)
    lo    = np.floor(lf).astype(np.int32).clip(0, N - 2)
    frac  = (lf - lo)[:, :, np.newaxis]
    yi, xi = np.mgrid[0:h, 0:w]
    result = stack[lo, yi, xi] * (1 - frac) + stack[lo + 1, yi, xi] * frac
    return result.clip(0, 255).astype(np.uint8)


def efek_distorsi(img, k1=0.3, k2=0.0):
    """
    (c) Distorsi barrel (k1 > 0, khas wide-angle)
        atau pincushion (k1 < 0, khas telephoto).
    """
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    yi, xi = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xi - cx) / cx
    yn = (yi - cy) / cy
    r2 = xn ** 2 + yn ** 2
    factor = 1 + k1 * r2 + k2 * r2 ** 2
    map_x = (xn * factor * cx + cx).astype(np.float32)
    map_y = (yn * factor * cy + cy).astype(np.float32)
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


def efek_vignette(img, strength=0.6):
    """(d) Efek vignette: tepi gelap, pusat terang."""
    h, w = img.shape[:2]
    yi, xi = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xi - w / 2) / (w / 2)
    yn = (yi - h / 2) / (h / 2)
    r  = np.sqrt(xn ** 2 + yn ** 2)
    mask = np.clip(1.0 - r * strength * 0.7, 0, 1) ** 1.8
    result = img.astype(np.float32) * mask[:, :, np.newaxis]
    return result.clip(0, 255).astype(np.uint8)


def efek_chromatic_aberration(img, strength=3.0):
    """(e) Simulasi chromatic aberration (pergeseran channel R dan B)."""
    h, w = img.shape[:2]
    b, g, r = cv2.split(img)
    cx, cy = w / 2.0, h / 2.0
    factor = strength / 1000.0

    def _scale(ch, s):
        M = np.float32([[s, 0, cx * (1 - s)],
                        [0, s, cy * (1 - s)]])
        return cv2.warpAffine(ch, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    return cv2.merge([_scale(b, 1.0 - factor), g, _scale(r, 1.0 + factor)])


# ======================== PRESET LENSA ========================

LENSA_PRESETS = {
    "Wide 16mm": {
        "focal": 16, "f_stop": 8.0,
        "distorsi": 0.35, "vignette": 0.5, "ca": 4.0,
    },
    "Normal 50mm": {
        "focal": 50, "f_stop": 5.6,
        "distorsi": 0.0, "vignette": 0.15, "ca": 0.5,
    },
    "Tele 200mm": {
        "focal": 200, "f_stop": 4.0,
        "distorsi": -0.15, "vignette": 0.1, "ca": 2.0,
    },
}


def terapkan_preset(img, depth, preset):
    """Terapkan seluruh efek lensa sesuai preset."""
    result = efek_focal_length(img, preset["focal"])
    d = _crop_depth(depth, preset["focal"])
    result = efek_depth_of_field(result, d, focus_depth=35.0,
                                 f_stop=preset["f_stop"])
    result = efek_distorsi(result, preset["distorsi"])
    result = efek_vignette(result, preset["vignette"])
    result = efek_chromatic_aberration(result, preset["ca"])
    return result


# ======================== (f) PERBANDINGAN SIDE-BY-SIDE ========================

def perbandingan_side_by_side(img, depth):
    """Buat figur perbandingan side-by-side: original + 3 preset lensa."""
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))

    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Scene", fontsize=11)
    axes[0].axis("off")

    for i, (nama, preset) in enumerate(LENSA_PRESETS.items()):
        result = terapkan_preset(img, depth, preset)
        axes[i + 1].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        axes[i + 1].set_title(nama, fontsize=11)
        axes[i + 1].axis("off")

    plt.suptitle("(f) Perbandingan Side-by-Side Efek Lensa Kamera",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig


# ======================== (g) MODE INTERAKTIF ========================

def mode_interaktif(img_full, depth_full):
    """Mode interaktif dengan slider (trackbar) OpenCV."""
    pw, ph = 800, 533
    img   = cv2.resize(img_full, (pw, ph))
    depth = cv2.resize(depth_full, (pw, ph))

    win = "Simulator Lensa - [ESC] Keluar | [S] Simpan"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    noop = lambda x: None
    cv2.createTrackbar("Focal (mm)",  win, 50,  200, noop)
    cv2.createTrackbar("F-Stop x10",  win, 56,  220, noop)
    cv2.createTrackbar("Distorsi+50", win, 50,  100, noop)
    cv2.createTrackbar("Vignette %",  win, 15,  100, noop)
    cv2.createTrackbar("Chrom.Ab.",   win, 5,   50,  noop)
    cv2.createTrackbar("Focus Depth", win, 35,  100, noop)

    print("\n[INTERAKTIF] Geser slider untuk mengubah parameter lensa.")
    print("  ESC = Keluar  |  S = Simpan screenshot\n")

    while True:
        focal    = max(cv2.getTrackbarPos("Focal (mm)",  win), 1)
        fstop    = max(cv2.getTrackbarPos("F-Stop x10",  win), 10) / 10.0
        dist_raw = cv2.getTrackbarPos("Distorsi+50", win)
        k1       = (dist_raw - 50) / 100.0
        vig      = cv2.getTrackbarPos("Vignette %",  win) / 100.0
        ca       = cv2.getTrackbarPos("Chrom.Ab.",   win) / 10.0
        focus_d  = float(max(cv2.getTrackbarPos("Focus Depth", win), 1))

        result = efek_focal_length(img, focal)
        d = _crop_depth(depth, focal)
        result = efek_depth_of_field(result, d, focus_d, fstop)

        if abs(k1) > 0.01:
            result = efek_distorsi(result, k1)
        if vig > 0.01:
            result = efek_vignette(result, vig)
        if ca > 0.05:
            result = efek_chromatic_aberration(result, ca)

        info = (f"f={focal}mm  f/{fstop:.1f}  k1={k1:+.2f}  "
                f"vig={vig:.0%}  CA={ca:.1f}  focus={int(focus_d)}")
        cv2.putText(result, info, (10, ph - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(win, result)

        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            break
        elif key in (ord("s"), ord("S")):
            path = os.path.join(SCREENSHOT_DIR, "interaktif_snapshot.png")
            cv2.imwrite(path, result)
            print(f"  [SIMPAN] {path}")

        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


# ======================== GENERATE SEMUA OUTPUT ========================

def generate_screenshots(img, depth):
    """Generate minimal 7 screenshot untuk dokumentasi."""
    print("\n[GENERATE] Membuat screenshots ...")

    # 1 — Scene sintetis + depth map
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Scene 3D Sintetis"); axes[0].axis("off")
    dm = depth.copy()
    dm = ((dm - dm.min()) / max(dm.max() - dm.min(), 1) * 255).astype(np.uint8)
    axes[1].imshow(dm, cmap="plasma")
    axes[1].set_title("Depth Map"); axes[1].axis("off")
    plt.suptitle("Scene Sintetis dan Depth Map", fontweight="bold")
    plt.tight_layout()
    p = os.path.join(SCREENSHOT_DIR, "01_scene_dan_depth_map.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [v] {p}")

    # 2 — Focal length
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, (fl, lbl) in enumerate([
        (16, "Wide 16mm"), (50, "Normal 50mm"), (200, "Tele 200mm")
    ]):
        r = efek_focal_length(img, fl)
        axes[i].imshow(cv2.cvtColor(r, cv2.COLOR_BGR2RGB))
        axes[i].set_title(lbl); axes[i].axis("off")
    plt.suptitle("(a) Simulasi Focal Length", fontweight="bold")
    plt.tight_layout()
    p = os.path.join(SCREENSHOT_DIR, "02_focal_length.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [v] {p}")

    # 3 — Depth of field
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, (fs, lbl) in enumerate([
        (1.4, "f/1.4 (Bokeh kuat)"),
        (5.6, "f/5.6 (Sedang)"),
        (16,  "f/16 (Tajam semua)")
    ]):
        r = efek_depth_of_field(img, depth, 35.0, fs)
        axes[i].imshow(cv2.cvtColor(r, cv2.COLOR_BGR2RGB))
        axes[i].set_title(lbl); axes[i].axis("off")
    plt.suptitle("(b) Simulasi Depth of Field (Bokeh)", fontweight="bold")
    plt.tight_layout()
    p = os.path.join(SCREENSHOT_DIR, "03_depth_of_field.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [v] {p}")

    # 4 — Distorsi
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, (k, lbl) in enumerate([
        (0.4, "Barrel (Wide-Angle)\nk1=+0.4"),
        (0.0, "Tanpa Distorsi\nk1=0"),
        (-0.25, "Pincushion (Tele)\nk1=-0.25")
    ]):
        r = efek_distorsi(img, k)
        axes[i].imshow(cv2.cvtColor(r, cv2.COLOR_BGR2RGB))
        axes[i].set_title(lbl); axes[i].axis("off")
    plt.suptitle("(c) Simulasi Distorsi Barrel & Pincushion", fontweight="bold")
    plt.tight_layout()
    p = os.path.join(SCREENSHOT_DIR, "04_distorsi.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [v] {p}")

    # 5 — Vignette
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, (s, lbl) in enumerate([
        (0.3, "Ringan (0.3)"), (0.6, "Sedang (0.6)"), (1.0, "Kuat (1.0)")
    ]):
        r = efek_vignette(img, s)
        axes[i].imshow(cv2.cvtColor(r, cv2.COLOR_BGR2RGB))
        axes[i].set_title(lbl); axes[i].axis("off")
    plt.suptitle("(d) Simulasi Vignette Effect", fontweight="bold")
    plt.tight_layout()
    p = os.path.join(SCREENSHOT_DIR, "05_vignette.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [v] {p}")

    # 6 — Chromatic aberration
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, (s, lbl) in enumerate([
        (2, "Ringan (2)"), (6, "Sedang (6)"), (14, "Kuat (14)")
    ]):
        r = efek_chromatic_aberration(img, s)
        axes[i].imshow(cv2.cvtColor(r, cv2.COLOR_BGR2RGB))
        axes[i].set_title(lbl); axes[i].axis("off")
    plt.suptitle("(e) Simulasi Chromatic Aberration", fontweight="bold")
    plt.tight_layout()
    p = os.path.join(SCREENSHOT_DIR, "06_chromatic_aberration.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [v] {p}")

    # 7 — Side-by-side
    fig = perbandingan_side_by_side(img, depth)
    p = os.path.join(SCREENSHOT_DIR, "07_perbandingan_lensa.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [v] {p}")


def generate_sample_data(img, depth):
    """Simpan data sample: scene, depth map, hasil tiap preset."""
    print("\n[GENERATE] Menyimpan sample data ...")
    cv2.imwrite(os.path.join(SAMPLE_DIR, "scene_3d.png"), img)

    dm = ((depth - depth.min()) / max(depth.max() - depth.min(), 1) * 255)
    cv2.imwrite(os.path.join(SAMPLE_DIR, "depth_map.png"),
                dm.astype(np.uint8))
    np.save(os.path.join(SAMPLE_DIR, "depth_map.npy"), depth)

    for nama, preset in LENSA_PRESETS.items():
        result = terapkan_preset(img, depth, preset)
        fname = nama.lower().replace(" ", "_") + ".png"
        cv2.imwrite(os.path.join(SAMPLE_DIR, fname), result)
    print(f"  [v] Sample data tersimpan di {SAMPLE_DIR}")


def generate_kalibrasi():
    """Simpan hasil kalibrasi / parameter setiap tipe lensa."""
    print("\n[GENERATE] Menyimpan hasil kalibrasi ...")
    kalibrasi = {}
    for nama, preset in LENSA_PRESETS.items():
        focal = preset["focal"]
        fov_h = round(2 * np.degrees(np.arctan(36 / (2 * focal))), 2)
        fov_v = round(2 * np.degrees(np.arctan(24 / (2 * focal))), 2)
        kalibrasi[nama] = {
            "focal_length_mm": focal,
            "f_stop": preset["f_stop"],
            "field_of_view_horizontal_deg": fov_h,
            "field_of_view_vertical_deg": fov_v,
            "distortion_k1": preset["distorsi"],
            "distortion_k2": 0.0,
            "vignette_strength": preset["vignette"],
            "chromatic_aberration": preset["ca"],
            "camera_matrix": {
                "fx": focal * 30,
                "fy": focal * 30,
                "cx": 600,
                "cy": 400,
            },
            "distortion_coefficients": [
                preset["distorsi"], 0.0, 0.0, 0.0, 0.0
            ],
        }

    p_json = os.path.join(KALIBRASI_DIR, "parameter_lensa.json")
    with open(p_json, "w", encoding="utf-8") as f:
        json.dump(kalibrasi, f, indent=2, ensure_ascii=False)
    print(f"  [v] {p_json}")

    p_txt = os.path.join(KALIBRASI_DIR, "ringkasan_kalibrasi.txt")
    with open(p_txt, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(" HASIL KALIBRASI SIMULATOR LENSA KAMERA\n")
        f.write("=" * 60 + "\n\n")
        for nama, data in kalibrasi.items():
            f.write(f"--- {nama} ---\n")
            f.write(f"  Focal length    : {data['focal_length_mm']} mm\n")
            f.write(f"  F-stop          : f/{data['f_stop']}\n")
            f.write(f"  FOV horizontal  : {data['field_of_view_horizontal_deg']}\n")
            f.write(f"  FOV vertical    : {data['field_of_view_vertical_deg']}\n")
            f.write(f"  Distorsi k1     : {data['distortion_k1']}\n")
            f.write(f"  Vignette        : {data['vignette_strength']}\n")
            f.write(f"  Chrom. Ab.      : {data['chromatic_aberration']}\n")
            cm = data["camera_matrix"]
            f.write(f"  Camera Matrix   : fx={cm['fx']}, fy={cm['fy']}, "
                    f"cx={cm['cx']}, cy={cm['cy']}\n")
            f.write(f"  Dist. Coeffs    : {data['distortion_coefficients']}\n\n")
    print(f"  [v] {p_txt}")


# ======================== HELPERS ========================

def _load_or_create_scene():
    """Muat scene dari cache atau buat baru."""
    scene_path = os.path.join(SAMPLE_DIR, "scene_3d.png")
    depth_path = os.path.join(SAMPLE_DIR, "depth_map.npy")
    if os.path.exists(scene_path) and os.path.exists(depth_path):
        print("\n[INFO] Scene dimuat dari cache.")
        return cv2.imread(scene_path), np.load(depth_path)
    print("\n[INFO] Membuat scene 3D sintetis ...")
    return buat_scene_sintetis()


# ======================== MAIN ========================

def main():
    print("=" * 60)
    print(" SIMULATOR EFEK LENSA KAMERA")
    print(" Project 2 - Praktikum Komputer Vision")
    print("=" * 60)

    img, depth = _load_or_create_scene()
    print(f"  Scene   : {img.shape[1]}x{img.shape[0]}")
    print(f"  Depth   : [{depth.min():.1f}, {depth.max():.1f}]")

    while True:
        print("\n" + "-" * 40)
        print(" MENU:")
        print("  1. Generate semua output")
        print("     (screenshots, sample data, kalibrasi)")
        print("  2. Mode interaktif (slider)")
        print("  3. Perbandingan side-by-side")
        print("  0. Keluar")
        print("-" * 40)

        pilihan = input(" Pilih [0-3]: ").strip()

        if pilihan == "1":
            generate_sample_data(img, depth)
            generate_screenshots(img, depth)
            generate_kalibrasi()
            print("\n[OK] Semua output berhasil di-generate!")

        elif pilihan == "2":
            mode_interaktif(img, depth)

        elif pilihan == "3":
            fig = perbandingan_side_by_side(img, depth)
            out = os.path.join(SCREENSHOT_DIR, "07_perbandingan_lensa.png")
            plt.savefig(out, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  [SIMPAN] {out}")
            comp = cv2.imread(out)
            if comp is not None:
                cv2.imshow("Perbandingan Lensa", comp)
                print("  Tekan tombol apa saja untuk menutup.")
                cv2.waitKey(0)
                cv2.destroyAllWindows()

        elif pilihan == "0":
            break
        else:
            print("  Pilihan tidak valid.")


if __name__ == "__main__":
    if "--auto" in sys.argv:
        print("=" * 60)
        print(" SIMULATOR EFEK LENSA KAMERA (AUTO MODE)")
        print("=" * 60)
        img, depth = _load_or_create_scene()
        generate_sample_data(img, depth)
        generate_screenshots(img, depth)
        generate_kalibrasi()
        print("\n[OK] Semua output berhasil di-generate!")
    else:
        main()
