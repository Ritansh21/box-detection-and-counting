import cv2
import numpy as np
from ultralytics import YOLO
import time

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_PATH    = "best (3).pt"
CAM_TOP_IDX   = 0
CAM_SIDE_IDX  = 1

CONF_TOP      = 0.22   # Top cam: far view, lower threshold
CONF_SIDE     = 0.55   # Side cam: close view, stricter

IMG_SIZE      = 416

MIN_HITS_TO_CONFIRM  = 4    # Frames before a new footprint is confirmed
MAX_MISSING_TO_DELETE = 60  # Frames (~2s) before a gone footprint is deleted
MATCH_DIST    = 80          # Max pixel distance to match detection → existing column

MOTION_THRESH = 10.0   # Mean pixel diff to detect hand entering
SETTLE_THRESH = 2.0    # Mean pixel diff to detect hand leaving
SCAN_COOLDOWN = 1.5    # Min seconds between transactions
MIN_BUF_LEN   = 5      # Min motion path points to register a transaction


# ─────────────────────────────────────────────
# COLUMN (FOOTPRINT) TRACKER
# ─────────────────────────────────────────────
class Column:
    """Represents one stack/column of boxes seen from the top camera."""
    def __init__(self, cid, cx, cy, rect):
        self.id           = cid
        self.cx, self.cy  = cx, cy
        self.rect         = rect
        self.stack        = 1         # Boxes in this stack
        self.hits         = 1         # Frames this footprint has been seen (hysteresis)
        self.missing      = 0         # Frames this footprint has been absent
        self.is_confirmed = False
        self.matched      = False


class IndustrialTracker:
    def __init__(self):
        self.columns          = []
        self.next_id          = 1
        self.pending_stack    = 0   # Bunch count waiting to be assigned to next confirmed column

    # ── Core tracker update ──────────────────────────────────────
    def update_top(self, detections):
        """
        Match detections to existing columns.
        Returns list of (id, stack) for any columns deleted this frame (whole-pile removal).
        """
        for col in self.columns:
            col.matched = False

        for det in detections:
            best_dist, best_col = MATCH_DIST, None
            for col in self.columns:
                d = np.hypot(det['cx'] - col.cx, det['cy'] - col.cy)
                if d < best_dist:
                    best_dist, best_col = d, col

            if best_col:
                # Update existing entry
                best_col.cx, best_col.cy = det['cx'], det['cy']
                best_col.rect   = det['rect']
                best_col.missing = 0
                best_col.matched = True
                if not best_col.is_confirmed:
                    best_col.hits += 1
                    if best_col.hits >= MIN_HITS_TO_CONFIRM:
                        best_col.is_confirmed = True
                        # ── Assign pending bunch as initial stack ──────────
                        if self.pending_stack > 0:
                            best_col.stack = self.pending_stack
                            self.pending_stack = 0
                        print(f"[NEW FOOTPRINT] ID {best_col.id} confirmed | "
                              f"Stack={best_col.stack}")
            else:
                # Brand-new footprint candidate
                nc = Column(self.next_id, det['cx'], det['cy'], det['rect'])
                self.columns.append(nc)
                self.next_id += 1

        # Increment missing counter for unmatched columns
        for col in self.columns:
            if not col.matched:
                col.missing += 1

        # Delete columns that have been gone too long (Case 4: whole pile removed)
        deleted = []
        for c in [col for col in self.columns
                  if col.missing > MAX_MISSING_TO_DELETE]:
            if c.is_confirmed:
                deleted.append((c.id, c.stack))
                print(f"[PILE GONE] ID {c.id} auto-deleted — "
                      f"subtracting stack of {c.stack}")
            self.columns.remove(c)

        return deleted

    # ── Helpers ──────────────────────────────────────────────────
    def nearest_confirmed(self, point, max_dist=None):
        pool = [c for c in self.columns if c.is_confirmed]
        if not pool:
            return None, float('inf')
        best = min(pool, key=lambda c: np.hypot(c.cx - point[0], c.cy - point[1]))
        dist = np.hypot(best.cx - point[0], best.cy - point[1])
        if max_dist and dist > max_dist:
            return None, dist
        return best, dist

    def total(self):
        return sum(c.stack for c in self.columns if c.is_confirmed)


# ─────────────────────────────────────────────
# HUD RENDERER
# ─────────────────────────────────────────────
def draw_hud(display, tracker, curr_side, roi_t, roi_s,
             frame_w, hand_active, peak_bunch):
    H, W = display.shape[:2]
    total = tracker.total()

    # ── Total counter (top-left) ──────────────────────────────────
    cv2.rectangle(display, (0, 0), (380, 85), (10, 10, 10), -1)
    cv2.putText(display, "TOTAL IN CARTON",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (150, 150, 150), 1)
    cv2.putText(display, str(total),
                (12, 76), cv2.FONT_HERSHEY_SIMPLEX, 2.3, (0, 255, 120), 3)

    # ── Staged count (top of side panel) ─────────────────────────
    cv2.rectangle(display, (frame_w, 0), (frame_w + 300, 85), (10, 10, 10), -1)
    sc = (0, 230, 255) if curr_side > 0 else (70, 70, 70)
    cv2.putText(display, "STAGED (side cam)",
                (frame_w + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (150, 150, 150), 1)
    cv2.putText(display, str(curr_side),
                (frame_w + 12, 76), cv2.FONT_HERSHEY_SIMPLEX, 2.3, sc, 3)

    # ── Motion / action feedback ──────────────────────────────────
    if hand_active:
        label = f"Hand detected | peak bunch = {peak_bunch}"
        cv2.putText(display, label,
                    (12, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 200, 255), 2)

    # ── Per-column labels on top frame ────────────────────────────
    for col in tracker.columns:
        if col.is_confirmed:
            r = col.rect
            cv2.rectangle(display, (r[0], r[1]), (r[2], r[3]), (0, 255, 80), 2)
            cv2.putText(display, f"ID{col.id} x{col.stack}",
                        (r[0], r[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 80), 2)

    # ── ROI borders ───────────────────────────────────────────────
    if roi_t and roi_t[2] > 0:
        x, y, w, h = roi_t
        cv2.rectangle(display, (x, y), (x+w, y+h), (0, 200, 255), 2)
    if roi_s and roi_s[2] > 0:
        x, y, w, h = roi_s
        cv2.rectangle(display, (frame_w+x, y), (frame_w+x+w, y+h), (0, 200, 255), 2)

    # ── ROI status (bottom-left) ──────────────────────────────────
    tl = "TOP  ROI: LOCKED [D=redraw]" if (roi_t and roi_t[2] > 0) else "TOP  ROI: [press D to draw]"
    sl = "SIDE ROI: LOCKED [S=redraw]" if (roi_s and roi_s[2] > 0) else "SIDE ROI: [press S to draw]"
    tc = (0, 255, 80) if (roi_t and roi_t[2] > 0) else (0, 160, 255)
    sc2 = (0, 255, 80) if (roi_s and roi_s[2] > 0) else (0, 160, 255)
    cv2.putText(display, tl, (10, H - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.46, tc,  1)
    cv2.putText(display, sl, (10, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, sc2, 1)

    # ── Key guide (bottom-right) ──────────────────────────────────
    guide = "Q=quit  R=reset  D=top-ROI  S=side-ROI"
    cv2.putText(display, guide, (W - 400, H - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 100, 100), 1)


# ─────────────────────────────────────────────
# ROI SELECTION HELPER
# ─────────────────────────────────────────────
def pick_roi(title, frame):
    """Freeze a frame, let user draw ROI, return it or None if cancelled."""
    frozen = frame.copy()
    cv2.imshow(title, frozen)
    r = cv2.selectROI(title, frozen, False, False)
    cv2.destroyWindow(title)
    return r if (r[2] > 0 and r[3] > 0) else None


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    model   = YOLO(MODEL_PATH)
    tracker = IndustrialTracker()

    cap_t = cv2.VideoCapture(CAM_TOP_IDX)
    cap_s = cv2.VideoCapture(CAM_SIDE_IDX)

    roi_t, roi_s = None, None

    # Motion state
    hand_active = False
    peak_bunch  = 0
    motion_buf  = []
    prev_gray   = None
    last_action = 0.0

    # Grand total — adjusted when piles auto-delete
    bonus_total = 0   # subtracted when a pile disappears (Case 4 handled in tracker)

    print(f"[READY]  TOP conf={CONF_TOP}  SIDE conf={CONF_SIDE}")
    print("D=top ROI  S=side ROI  R=reset  Q=quit")

    while True:
        ret_t, frame_t = cap_t.read()
        ret_s, frame_s = cap_s.read()
        if not ret_t or not ret_s:
            break

        # ── INFERENCE ─────────────────────────────────────────────
        res_t = model.predict(frame_t, conf=CONF_TOP,  imgsz=IMG_SIZE, verbose=False)[0]
        res_s = model.predict(frame_s, conf=CONF_SIDE, imgsz=IMG_SIZE, verbose=False)[0]

        # ── SIDE: Count boxes in staging ROI ─────────────────────
        curr_side = 0
        if roi_s and roi_s[2] > 0 and roi_s[3] > 0:
            sx, sy, sw, sh = roi_s
            for b in res_s.boxes:
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                cx, cy = (x1+x2)//2, (y1+y2)//2
                if sx < cx < sx+sw and sy < cy < sy+sh:
                    curr_side += 1
                    cv2.rectangle(frame_s, (x1, y1), (x2, y2), (0, 230, 255), 2)
                    cv2.putText(frame_s, f"{int(b.conf[0]*100)}%",
                                (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 230, 255), 1)

        # ── TOP: Footprint detections ─────────────────────────────
        dets_t = []
        if roi_t and roi_t[2] > 0 and roi_t[3] > 0:
            tx, ty, tw, th = roi_t
            for b in res_t.boxes:
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                cx, cy = (x1+x2)//2, (y1+y2)//2
                if tx < cx < tx+tw and ty < cy < ty+th:
                    dets_t.append({'cx': cx, 'cy': cy, 'rect': (x1, y1, x2, y2)})

            # ── Motion Detection on top-ROI crop ──────────────────
            crop = frame_t[ty:ty+th, tx:tx+tw]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

            if prev_gray is None or prev_gray.shape != gray.shape:
                prev_gray = gray

            diff  = cv2.absdiff(gray, prev_gray)
            prev_gray = gray
            m_val = float(np.mean(diff))

            if m_val > MOTION_THRESH:
                # ── Hand moving in ─────────────────────────────────
                hand_active = True
                peak_bunch  = max(peak_bunch, curr_side)
                M = cv2.moments(cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)[1])
                if M["m00"] > 0:
                    motion_buf.append((
                        int(M["m10"] / M["m00"]) + tx,
                        int(M["m01"] / M["m00"]) + ty
                    ))

            elif hand_active and m_val < SETTLE_THRESH:
                # ── Hand settled — evaluate transaction ────────────
                now = time.time()
                if (now - last_action > SCAN_COOLDOWN
                        and len(motion_buf) >= MIN_BUF_LEN):

                    start_p, end_p = motion_buf[0], motion_buf[-1]
                    roi_cx = tx + tw // 2
                    roi_cy = ty + th // 2

                    d_in  = np.hypot(start_p[0] - roi_cx, start_p[1] - roi_cy)
                    d_out = np.hypot(end_p[0]   - roi_cx, end_p[1]   - roi_cy)

                    bunch = max(1, peak_bunch)

                    if d_in > d_out:
                        # ── INWARD: Placing boxes into carton ─────
                        existing, dist = tracker.nearest_confirmed(end_p, MATCH_DIST)
                        if existing:
                            # Case 2: Adding to an existing stack
                            existing.stack += bunch
                            print(f"[ADD TO ID {existing.id}] +{bunch} "
                                  f"→ stack={existing.stack}")
                        else:
                            # Case 1: New placement — store for next confirmed footprint
                            tracker.pending_stack = bunch
                            print(f"[NEW PLACEMENT] pending_stack={bunch}, "
                                  f"waiting for footprint to confirm…")
                    else:
                        # Case 3: OUTWARD — removing boxes
                        target, _ = tracker.nearest_confirmed(start_p)
                        if target:
                            target.stack = max(0, target.stack - bunch)
                            print(f"[REMOVE FROM ID {target.id}] -{bunch} "
                                  f"→ stack={target.stack}")

                    last_action = now

                # Reset motion state
                hand_active = False
                peak_bunch  = 0
                motion_buf  = []

        # ── TRACKER UPDATE (handles Case 4: auto-delete) ──────────
        deleted = tracker.update_top(dets_t)
        # (deleted piles auto-reduce total since they're removed from tracker.columns)

        # ── BUILD DISPLAY ─────────────────────────────────────────
        h, w, _ = frame_t.shape
        side_v  = cv2.resize(frame_s, (w, h))
        display = np.hstack((frame_t, side_v))

        draw_hud(display, tracker, curr_side, roi_t, roi_s,
                 w, hand_active, peak_bunch)

        cv2.imshow("Haldiram Carton Counter", display)

        # ── KEY HANDLING ──────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('d'):
            r = pick_roi("Set TOP ROI — draw then ENTER | C=cancel", frame_t)
            if r:
                roi_t     = r
                prev_gray = None     # reset motion buffer
                print(f"[ROI] Top locked: {roi_t}")
            else:
                print("[ROI] Top cancelled — keeping previous.")

        elif key == ord('s'):
            r = pick_roi("Set SIDE ROI — draw then ENTER | C=cancel", frame_s)
            if r:
                roi_s = r
                print(f"[ROI] Side locked: {roi_s}")
            else:
                print("[ROI] Side cancelled — keeping previous.")

        elif key == ord('r'):
            tracker     = IndustrialTracker()
            hand_active = False
            peak_bunch  = 0
            motion_buf  = []
            prev_gray   = None
            print("[RESET] Tracker and motion state reset.")

    cap_t.release()
    cap_s.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()