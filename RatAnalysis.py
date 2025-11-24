import argparse, os, csv, sys, math
from typing import List, Tuple, Optional

# ---------- robust imports ----------
try:
    import numpy as np
except Exception as e:
    raise SystemExit(
        "Failed to import NumPy. Fix with:\n"
        "  pip install --upgrade pip wheel setuptools\n"
        "  pip install --upgrade numpy\n"
        f"\nOriginal error: {e}"
    )

try:
    import cv2
except Exception as e:
    raise SystemExit(
        "Failed to import OpenCV (cv2). Fix with:\n"
        "  pip install --upgrade opencv-python opencv-contrib-python\n"
        "If on Windows and you see a DLL error, install the latest "
        "Microsoft Visual C++ Redistributable (x64).\n"
        f"\nOriginal error: {e}"
    )

# ---------------- defaults (same as WHM look) ----------------
UNIT_DEFAULT = "cm"
SPEED_MULTIPLIER = 2
SMOOTH_ALPHA_DEFAULT = 1.0  # 1.0 = no smoothing → zero-lag
BLUR_KSIZE_DEFAULT = 31
HEAT_STYLE_DEFAULT = "vivid"   # vivid|turbo|jet
HEAT_PCTL_DEFAULT = 99
HEAT_GAMMA_DEFAULT = 0.6
HEAT_ALPHA_DEFAULT = 1.0
HEAT_MIN_VIS_FRAC = 0.01

# small marker radii (user requested smaller dot for placement/tracking)
PLACEMENT_MARKER_RADIUS = 2   # very small while picking
TRACKING_MARKER_RADIUS = 2    # very small while tracking
TRAJ_LINE_THICKNESS = 1

# gating for accepted contour-to-track jumps (px)
DEFAULT_GATING_DIST = 80  # if measurement farther than this from predicted state, ignore (reduces jumps)

# ---------------- utilities ----------------
def autoselect_video(path_arg: Optional[str]) -> str:
    exts = (".mp4", ".avi", ".mov", ".mkv")
    if path_arg and os.path.isfile(path_arg) and path_arg.lower().endswith(exts):
        return path_arg
    for f in os.listdir():
        if f.lower().endswith(exts):
            print(f"Using default video file: {f}")
            return f
    while True:
        vp = input("Enter path to video file: ").strip()
        if os.path.isfile(vp): return vp
        print(f"File not found: {vp}")

def compute_crop_rect(mask: np.ndarray, margin: int = 10) -> Optional[Tuple[int,int,int,int]]:
    ys, xs = np.where(mask > 0)
    if xs.size == 0: return None
    h, w = mask.shape[:2]
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    x1 = max(0, x1 - margin); y1 = max(0, y1 - margin)
    x2 = min(w - 1, x2 + margin); y2 = min(h - 1, y2 + margin)
    return (x1, y1, x2, y2)

def crop_img(img: np.ndarray, rect: Optional[Tuple[int,int,int,int]]) -> np.ndarray:
    if rect is None: return img
    x1, y1, x2, y2 = rect
    return img[y1:y2+1, x1:x2+1].copy()

def save_bgra_with_alpha_from_mask(bgr: np.ndarray, mask: np.ndarray,
                                   rect: Optional[Tuple[int,int,int,int]], out_path: str):
    if rect is not None:
        x1, y1, x2, y2 = rect
        bgr = bgr[y1:y2+1, x1:x2+1].copy()
        mask = mask[y1:y2+1, x1:x2+1]
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    bgra[..., 3] = np.where(mask > 0, 255, 0).astype(np.uint8)
    cv2.imwrite(out_path, bgra)

def blend_bgr(base: np.ndarray, overlay: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    return (base.astype(np.float32) * (1.0 - alpha[..., None]) +
            overlay.astype(np.float32) * alpha[..., None]).astype(np.uint8)

# ---------------- UI steps ----------------
def calibrate(cap: cv2.VideoCapture) -> float:
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    ret, frame = cap.read()
    if not ret: print("[Calibration] Cannot read frame; default scale=1.0"); return 1.0
    pts: List[Tuple[int,int]] = []
    win = "Calibration"; cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    def on_click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x, y))
    cv2.setMouseCallback(win, on_click)
    print("[Calibration] Click two points, then enter real distance (cm). Press 'q' to cancel.")
    while len(pts) < 2:
        disp = frame.copy()
        for p in pts: cv2.circle(disp, p, 5, (0,255,0), -1)
        cv2.imshow(win, disp)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            cv2.destroyWindow(win); cap.set(cv2.CAP_PROP_POS_FRAMES, pos); return 1.0
    cv2.destroyWindow(win)
    while True:
        s = input("Real distance between clicked points (cm): ")
        try: dist_cm = float(s); break
        except ValueError: print("Enter a valid number.")
    (x1,y1), (x2,y2) = pts; px = float(np.hypot(x2-x1, y2-y1))
    scale = dist_cm/px if px>0 else 1.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
    print(f"[Calibration] scale {scale:.4f} cm/px"); return scale

def select_frame(cap: cv2.VideoCapture, total_frames: int) -> int:
    idx=0; win="Frame Selection"; cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print("[Frame] A/D prev/next  S select  Q skip")
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ret, img = cap.read()
        if not ret: cv2.destroyWindow(win); return 0
        disp = img.copy()
        cv2.putText(disp, f"Frame {idx}/{total_frames}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255),2)
        cv2.putText(disp, "A/D prev/next | S select | Q skip", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255),1)
        cv2.imshow(win, disp)
        k = cv2.waitKey(0) & 0xFF
        if k==ord('a') and idx>0: idx-=1
        elif k==ord('d') and idx<total_frames-1: idx+=1
        elif k==ord('s'): cv2.destroyWindow(win); return idx
        elif k in (ord('q'),27): cv2.destroyWindow(win); return 0

def draw_arena(frame: np.ndarray) -> Optional[np.ndarray]:
    pts: List[Tuple[int,int]] = []; win="Arena ROI"; cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    def on_click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN: pts.append((x, y))
    cv2.setMouseCallback(win, on_click)
    print("[Arena] Click vertices. Enter=finish  R=reset  Q=skip")
    while True:
        disp = frame.copy()
        if len(pts)>1: cv2.polylines(disp, [np.array(pts)], False, (0,255,0), 2)
        for p in pts: cv2.circle(disp, p, 3, (0,255,0), -1)
        cv2.imshow(win, disp)
        k = cv2.waitKey(1) & 0xFF
        if k==13 and len(pts)>=3: cv2.destroyWindow(win); return np.array(pts, np.int32)
        elif k in (ord('r'),ord('R')): pts.clear()
        elif k in (ord('q'),27): cv2.destroyWindow(win); return None

def draw_zones(frame: np.ndarray) -> List[Tuple[str, List[Tuple[int,int]]]]:
    zones=[]; base=frame.copy(); disp=base.copy(); drawing=False; x0=y0=0
    win="Zone Drawing"; cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    def on_mouse(ev, x, y, flags, _):
        nonlocal drawing, x0, y0, base, disp
        if ev==cv2.EVENT_LBUTTONDOWN: drawing=True; x0,y0=x,y
        elif ev==cv2.EVENT_MOUSEMOVE and drawing: disp = base.copy(); cv2.rectangle(disp,(x0,y0),(x,y),(255,0,0),2)
        elif ev==cv2.EVENT_LBUTTONUP and drawing:
            drawing=False; disp=base.copy(); cv2.rectangle(disp,(x0,y0),(x,y),(0,255,0),2)
            poly=[(x0,y0),(x,y0),(x,y),(x0,y)]
            base=disp.copy(); nm=input(f"Enter name for zone {len(zones)+1}: ") or f"Zone{len(zones)+1}"
            zones.append((nm, poly))
    cv2.setMouseCallback(win, on_mouse)
    print("[Zones] Drag rectangles. U undo  C clear  Q finish")
    while True:
        tmp=disp.copy()
        for nm, poly in zones:
            p=np.array(poly,np.int32); cv2.polylines(tmp,[p],True,(0,255,0),2)
            cx=int((poly[0][0]+poly[2][0])/2); cy=int((poly[0][1]+poly[2][1])/2)
            cv2.putText(tmp, nm, (cx-20,cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5,(0,255,0),1)
        cv2.imshow(win, tmp)
        k=cv2.waitKey(1) & 0xFF
        if k in (ord('u'),ord('U')) and zones: zones.pop(); base=frame.copy(); disp=base.copy()
        elif k in (ord('c'),ord('C')): zones.clear(); base=frame.copy(); disp=base.copy()
        elif k in (ord('q'),27): cv2.destroyWindow(win); return zones

# ---- Optimized live point picker (zero-lag, redraw-on-change, tiny-ROI restore)
def pick_point_live(frame: np.ndarray, ui_scale: float = 1.0) -> Optional[Tuple[int,int]]:
    """
    Shows a live window that tracks the mouse with minimal latency.
    - Only repaints when mouse moves.
    - Draws crosshair into a small ROI and restores from the original frame to avoid full-frame copies.
    - ui_scale < 1.0 speeds up UI drawing while mapping back to full-res coordinates.
    - Placement marker is intentionally small (PLACEMENT_MARKER_RADIUS).
    """
    h, w = frame.shape[:2]
    win = "Click Object (Live)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    # Prepare a display image (scaled view to speed up UI while keeping precise mapping)
    if ui_scale != 1.0:
        disp_base = cv2.resize(frame, None, fx=ui_scale, fy=ui_scale, interpolation=cv2.INTER_AREA)
    else:
        disp_base = frame  # reference; do NOT modify in-place

    disp_view = disp_base.copy()  # mutable view for drawing
    last_xy_scaled: Optional[Tuple[int,int]] = None
    chosen_pt_fullres: Optional[Tuple[int,int]] = None

    # ROI backup for tiny-restore
    roi_backup = None
    roi_rect = None

    # Mouse callback (scaled coordinates)
    mouse_xy_scaled = [None]
    def on_mouse(ev, x, y, *_):
        mouse_xy_scaled[0] = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            # Map scaled coords back to full-res
            fx = 1.0 / ui_scale
            fy = 1.0 / ui_scale
            full_x = int(round(x * fx))
            full_y = int(round(y * fy))
            # clamp
            full_x = max(0, min(w - 1, full_x))
            full_y = max(0, min(h - 1, full_y))
            nonlocal chosen_pt_fullres
            chosen_pt_fullres = (full_x, full_y)

    cv2.setMouseCallback(win, on_mouse)

    # Helper: draw crosshair at scaled coords on disp_view (smaller marker)
    def draw_crosshair(img, x, y, size=12, thickness=1):
        cv2.line(img, (x - size, y), (x + size, y), (0, 255, 255), thickness, cv2.LINE_AA)
        cv2.line(img, (x, y - size), (x, y + size), (0, 255, 255), thickness, cv2.LINE_AA)
        cv2.circle(img, (x, y), PLACEMENT_MARKER_RADIUS, (0, 255, 255), -1, cv2.LINE_AA)

    # Helper: compute a small ROI around (x,y) for backup/restore
    def roi_bounds(x, y, pad=20):
        x1 = max(0, x - pad); y1 = max(0, y - pad)
        x2 = min(disp_view.shape[1] - 1, x + pad)
        y2 = min(disp_view.shape[0] - 1, y + pad)
        return x1, y1, x2, y2

    # Initial paint
    cv2.imshow(win, disp_view)

    while True:
        k = cv2.waitKey(1) & 0xFF

        # If a point was chosen, clean up and return mapped full-res coords
        if chosen_pt_fullres is not None:
            cv2.destroyWindow(win)
            return chosen_pt_fullres

        # Allow cancel
        if k in (27, ord('q')):
            cv2.destroyWindow(win)
            return None

        # Only repaint when the mouse moved to a new location
        xy = mouse_xy_scaled[0]
        if xy is None or xy == last_xy_scaled:
            continue

        x, y = xy
        # Clamp to display bounds
        x = max(0, min(disp_view.shape[1]-1, x))
        y = max(0, min(disp_view.shape[0]-1, y))

        # Restore previous ROI (tiny patch) instead of full-frame copy
        if roi_backup is not None and roi_rect is not None:
            x1, y1, x2, y2 = roi_rect
            disp_view[y1:y2+1, x1:x2+1] = roi_backup

        # Backup new ROI before drawing
        x1, y1, x2, y2 = roi_bounds(x, y)
        roi_rect = (x1, y1, x2, y2)
        roi_backup = disp_base[y1:y2+1, x1:x2+1].copy()

        # Draw crosshair only in the ROI region on disp_view
        # Start by copying the ROI region from base to view
        disp_view[y1:y2+1, x1:x2+1] = disp_base[y1:y2+1, x1:x2+1]
        draw_crosshair(disp_view, x, y)

        # Present updated view
        cv2.imshow(win, disp_view)
        last_xy_scaled = (x, y)

def select_object(frame: np.ndarray, ui_scale: float = 1.0) -> Tuple[int,int]:
    win="Object Select"; cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    disp=frame.copy()
    cv2.putText(disp,"Press B=box  P=point (live)  Q=skip",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    cv2.imshow(win,disp)
    while True:
        k=cv2.waitKey(0) & 0xFF
        if k in (ord('b'),ord('B')):
            cv2.destroyWindow(win)
            try: r=cv2.selectROI("Select ROI", frame, True)
            except Exception: r=(0,0,0,0)
            cv2.destroyWindow("Select ROI")
            x,y,w,h=map(int,r)
            if w>0 and h>0: 
                cx = x + w//2; cy = y + h//2
                # small visual marker while placing: draw on a temporary window then close
                tmp = frame.copy()
                cv2.circle(tmp, (cx, cy), PLACEMENT_MARKER_RADIUS, (0,255,255), -1)
                cv2.imshow("Placement", tmp)
                cv2.waitKey(300)
                cv2.destroyWindow("Placement")
                return cx, cy
        elif k in (ord('p'),ord('P')):
            cv2.destroyWindow(win)
            pt = pick_point_live(frame, ui_scale=ui_scale)
            if pt is not None:
                return pt
            # fallback to center if cancelled
            h,w = frame.shape[:2]; return w//2, h//2
        elif k in (ord('q'),27):
            cv2.destroyWindow(win); h,w=frame.shape[:2]; return w//2, h//2

def point_in_poly(pt, poly): 
    return cv2.pointPolygonTest(np.array(poly, np.int32), pt, False) >= 0

# ---------------- trajectory images ----------------
def save_trajectory_images(first_frame, positions, out_png, out_overlay_png, mask, crop_rect,
                           rgba_path=None, rgba_overlay_path=None, draw_overlays: bool = False,
                           arena_poly: Optional[np.ndarray] = None, zones_list: Optional[List[Tuple[str, List[Tuple[int,int]]]]] = None):
    """
    draw_overlays: if True, draw arena and zones on overlay image. Default False to keep saved outputs clean.
    """
    h, w = first_frame.shape[:2]
    path = np.zeros((h,w,3), np.uint8)
    pts = [(int(x),int(y)) for (_,x,y) in positions if 0<=x<w and 0<=y<h]
    for i in range(1,len(pts)):
        if mask is not None:
            if mask[pts[i][1],pts[i][0]]==0 or mask[pts[i-1][1],pts[i-1][0]]==0: continue
        cv2.line(path, pts[i-1], pts[i], (255,255,255), TRAJ_LINE_THICKNESS, cv2.LINE_AA)

    # Use original first_frame for overlay (no interactive boxes/text by default)
    overlay_base = first_frame.copy()
    if draw_overlays:
        if arena_poly is not None:
            cv2.polylines(overlay_base, [arena_poly], True, (0,200,0), 2)
        if zones_list:
            for nm, poly in zones_list:
                p = np.array(poly, np.int32)
                cv2.polylines(overlay_base, [p], True, (80,180,80), 1)
                cx = int((poly[0][0] + poly[2][0]) / 2); cy = int((poly[0][1] + poly[2][1]) / 2)
                cv2.putText(overlay_base, nm, (cx-20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80,180,80), 1)

    ov = cv2.addWeighted(overlay_base, 1.0, path, 1.0, 0.0)
    cv2.imwrite(out_png, crop_img(path, crop_rect))
    cv2.imwrite(out_overlay_png, crop_img(ov, crop_rect))

    if mask is not None:
        save_bgra_with_alpha_from_mask(path, mask, crop_rect, rgba_path or out_png.replace(".png","_rgba.png"))
        if rgba_overlay_path:
            cut_base = first_frame.copy(); cut_base[mask==0] = 0
            alpha_traj = (cv2.cvtColor(path, cv2.COLOR_BGR2GRAY) > 0).astype(np.float32)
            alpha_traj[mask==0] = 0.0
            blended = blend_bgr(cut_base, path, alpha_traj)
            save_bgra_with_alpha_from_mask(blended, mask, crop_rect, rgba_overlay_path)

# ---------------- heatmap ----------------
def _heat_colormap(norm, style):
    style = style.lower()
    if style == "vivid":
        R = (norm * 255.0).astype(np.uint8)
        G = (np.sqrt(norm) * 255.0).astype(np.uint8)
        B = np.zeros_like(R, np.uint8)
        return cv2.merge([B, G, R])
    else:
        u8 = (np.clip(norm,0,1)*255).astype(np.uint8)
        if style=="turbo" and hasattr(cv2,"COLORMAP_TURBO"):
            return cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
        return cv2.applyColorMap(u8, cv2.COLORMAP_JET)

def save_heatmap_images(first_frame, positions, out_png, out_overlay_png, mask,
                        style, blur_ksize, pctl, gamma, alpha_vis,
                        crop_rect, rgba_path=None, rgba_overlay_path=None, arena_mask_rgba=None,
                        draw_overlays: bool = False, arena_poly: Optional[np.ndarray]=None, zones_list: Optional[List[Tuple[str, List[Tuple[int,int]]]]]=None):
    h, w = first_frame.shape[:2]
    xs = np.array([int(x) for (_,x,_) in positions], np.int32)
    ys = np.array([int(y) for (_,_,y) in positions], np.int32)
    xs = np.clip(xs,0,w-1); ys = np.clip(ys,0,h-1)
    if mask is not None:
        ok = mask[ys,xs] > 0; xs, ys = xs[ok], ys[ok]
    if xs.size == 0: print("[Heatmap] No valid samples inside arena; skipping."); return

    occ = np.zeros((h,w), np.float32); np.add.at(occ, (ys,xs), 1.0)
    k = max(3, int(blur_ksize) | 1); occ = cv2.GaussianBlur(occ,(k,k),0)
    nz = occ[occ>0]
    if nz.size == 0: print("[Heatmap] No nonzero occupancy after blur; skipping."); return

    scale = float(np.percentile(nz, max(1,min(100,int(pctl)))))
    scale = max(scale, 1e-6)
    norm = np.clip(occ/scale, 0, 1)
    if gamma and gamma>0: norm = np.power(norm, float(gamma))

    vis = occ > (HEAT_MIN_VIS_FRAC * scale)
    heat = _heat_colormap(norm, style)

    if mask is not None:
        m3 = cv2.merge([mask,mask,mask]); heat = cv2.bitwise_and(heat, m3)
    vis_u8 = (vis.astype(np.uint8)*255); heat = cv2.bitwise_and(heat, cv2.merge([vis_u8]*3))

    alpha = np.zeros((h,w), np.float32); alpha[vis] = float(alpha_vis)

    blueprint = np.zeros_like(first_frame, np.uint8); blueprint[:] = (70,0,0)
    if mask is not None:
        arena_blue = np.zeros_like(first_frame, np.uint8); arena_blue[:] = (140,0,0)
        m3 = cv2.merge([mask,mask,mask]); blueprint = np.where(m3>0, arena_blue, blueprint)

    arena_style = blend_bgr(blueprint, heat, alpha)
    overlay_img = blend_bgr(first_frame, heat, alpha)

    # If draw_overlays is False, ensure overlay_img uses the clean first_frame (no extra boxes/text)
    if draw_overlays:
        # optionally draw arena & zones on the overlay_img for debug, but not by default
        if arena_poly is not None:
            cv2.polylines(overlay_img, [arena_poly], True, (0,200,0), 2)
        if zones_list:
            for nm, poly in zones_list:
                p = np.array(poly, np.int32)
                cv2.polylines(overlay_img, [p], True, (80,180,80), 1)
                cx = int((poly[0][0] + poly[2][0]) / 2); cy = int((poly[0][1] + poly[2][1]) / 2)
                cv2.putText(overlay_img, nm, (cx-20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80,180,80), 1)

    cv2.imwrite(out_png, crop_img(arena_style, crop_rect))
    cv2.imwrite(out_overlay_png, crop_img(overlay_img, crop_rect))

    if mask is not None:
        save_bgra_with_alpha_from_mask(heat, mask, crop_rect, rgba_path or out_png.replace(".png","_rgba.png"))
        if rgba_overlay_path:
            cut_base = first_frame
