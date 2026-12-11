"""
Conveyor Parcel Monitor — Final Integrated Candidate (V13)
Self-contained OpenCV implementation; no external model downloads required.

Features:
- ROI-constrained motion detection with slow-adapting MOG2 foreground model
- Geometric sanity checks and duplicate contour suppression
- One-to-one motion-predictive tracking with smoothed boxes
- Right-to-left crossing confirmation; each track counted once
- Short-window duplicate crossing guard for fragmented identities
- Belt-surface sparse optical flow with forward/backward validation
- Rolling median + EMA speed smoothing; brief, labelled hold only
- Annotated MP4 and crossing, observation, and speed CSV logs

Important:
- Speed is image-plane px/s unless the scene is calibrated.
- Motion detection is a classical CV baseline, not a trained parcel detector.
- Final count must be compared with manually verified line crossings.
"""

import argparse
import csv
import math
import os
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


ROI_NORMALIZED = [(0.00, 0.18), (1.00, 0.36), (1.00, 0.66), (0.00, 0.44)]


def build_roi(width, height):
    poly = np.array([[(int(x * width), int(y * height))
                      for x, y in ROI_NORMALIZED]], dtype=np.int32)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, poly, 255)
    return mask, poly[0]


def draw_label(frame, text, xy, scale=0.58, color=(245, 245, 245)):
    cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (10, 10, 10), 4, cv2.LINE_AA)
    cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 1, cv2.LINE_AA)


def box_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class ParcelDetector:
    def __init__(self, width, height, min_area=3200):
        self.width = width
        self.height = height
        self.min_area = min_area
        self.mog = cv2.createBackgroundSubtractorMOG2(
            history=350, varThreshold=32, detectShadows=False
        )
        self.open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    def detect(self, frame, roi_mask):
        # Slow adaptation helps retain parcels as foreground while allowing
        # gradual illumination drift to be absorbed.
        fg = self.mog.apply(frame, learningRate=0.003)
        fg = cv2.bitwise_and(fg, roi_mask)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.open_kernel, iterations=1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.close_kernel, iterations=2)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_w = int(self.width * 0.38)
        max_h = int(self.height * 0.52)
        max_box_area = int(self.width * self.height * 0.11)
        detections = []

        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w < 28 or h < 22 or w > max_w or h > max_h:
                continue
            if w * h > max_box_area:
                continue
            aspect = w / max(float(h), 1.0)
            if aspect < 0.10 or aspect > 6.0:
                continue
            cx, cy = x + w // 2, y + h // 2
            if roi_mask[cy, cx] == 0:
                continue
            fill = area / max(float(w * h), 1.0)
            if fill < 0.10:
                continue
            detections.append({
                "bbox": (int(x), int(y), int(w), int(h)),
                "centroid": (int(cx), int(cy)),
                "area": area,
            })

        # Suppress only near-identical overlapping contours; do not merge
        # separate neighbouring parcels merely because they are close.
        detections.sort(key=lambda d: d["area"], reverse=True)
        kept = []
        for det in detections:
            if any(box_iou(det["bbox"], prior["bbox"]) > 0.58 for prior in kept):
                continue
            kept.append(det)
        return kept


@dataclass
class Track:
    track_id: int
    centroid: tuple
    bbox: tuple
    last_seen: int
    previous_centroid: tuple
    history: list = field(default_factory=list)
    hits: int = 1
    missed: int = 0
    counted: bool = False
    direction: str = "unknown"


class ParcelTracker:
    def __init__(self, max_distance=135, max_age=20, max_vertical=75):
        self.max_distance = max_distance
        self.max_age = max_age
        self.max_vertical = max_vertical
        self.tracks = {}
        self.next_id = 1

    def update(self, detections, frame_index, fps):
        candidates = []
        for tid, tr in self.tracks.items():
            cx, cy = tr.centroid
            px, py = tr.previous_centroid
            gap = max(1, frame_index - tr.last_seen)
            vx, vy = cx - px, cy - py
            pred = (cx + vx * min(gap, 2), cy + vy * min(gap, 2))
            for di, det in enumerate(detections):
                dx, dy = det["centroid"]
                dist = math.hypot(dx - pred[0], dy - pred[1])
                vertical = abs(dy - cy)
                if vertical > self.max_vertical:
                    continue
                gate = max(self.max_distance, 0.48 * max(tr.bbox[2], tr.bbox[3]))
                if dist > gate:
                    continue
                overlap = box_iou(tr.bbox, det["bbox"])
                moving_left = (len(tr.history) >= 2 and
                               tr.history[-1][1] < tr.history[-2][1] - 1)
                reverse_penalty = 30 if moving_left and dx > cx + 12 else 0
                score = dist + reverse_penalty - 28 * overlap
                candidates.append((score, tid, di))

        candidates.sort()
        used_t, used_d = set(), set()
        for _, tid, di in candidates:
            if tid in used_t or di in used_d:
                continue
            tr, det = self.tracks[tid], detections[di]
            old = tr.centroid
            elapsed = max((frame_index - tr.last_seen) / max(float(fps), 1e-6), 1e-6)
            cx, cy = det["centroid"]
            alpha = 0.72
            tr.previous_centroid = old
            tr.centroid = (int(alpha * cx + (1-alpha) * old[0]),
                           int(alpha * cy + (1-alpha) * old[1]))
            bx, by, bw, bh = tr.bbox
            dx, dy, dw, dh = det["bbox"]
            tr.bbox = (int(alpha*dx+(1-alpha)*bx), int(alpha*dy+(1-alpha)*by),
                       int(alpha*dw+(1-alpha)*bw), int(alpha*dh+(1-alpha)*bh))
            tr.last_seen = frame_index
            tr.missed = 0
            tr.hits += 1
            tr.history.append((frame_index, tr.centroid[0], tr.centroid[1]))
            tr.history = tr.history[-30:]
            if len(tr.history) >= 3:
                net_dx = tr.history[-1][1] - tr.history[0][1]
                tr.direction = "left" if net_dx < -5 else ("right" if net_dx > 5 else "unknown")
            used_t.add(tid)
            used_d.add(di)

        for tid, tr in self.tracks.items():
            if tid not in used_t:
                tr.missed = frame_index - tr.last_seen

        for di, det in enumerate(detections):
            if di in used_d:
                continue
            cx, cy = det["centroid"]
            # Avoid immediate duplicate ID creation only for actual overlap or
            # very close centres; preserve separate adjacent parcels.
            duplicate = False
            for tr in self.tracks.values():
                if frame_index - tr.last_seen > 3:
                    continue
                if box_iou(tr.bbox, det["bbox"]) > 0.30:
                    duplicate = True
                    break
                tx, ty = tr.centroid
                if math.hypot(cx - tx, cy - ty) < 22:
                    duplicate = True
                    break
            if duplicate:
                continue
            self.tracks[self.next_id] = Track(
                self.next_id, (cx, cy), det["bbox"], frame_index, (cx, cy),
                history=[(frame_index, cx, cy)]
            )
            self.next_id += 1

        for tid in [tid for tid, tr in self.tracks.items()
                    if frame_index - tr.last_seen > self.max_age]:
            del self.tracks[tid]
        return list(self.tracks.values())


class BeltSpeedEstimator:
    def __init__(self, history=9, max_hold=8):
        self.prev_gray = None
        self.samples = deque(maxlen=history)
        self.smoothed = None
        self.alpha = 0.16
        self.last_valid_frame = None
        self.max_hold = max_hold
        self.min_vectors = 10

    def make_mask(self, roi_mask, boxes):
        h, w = roi_mask.shape
        # Lower interior strip is less likely to contain parcels than the upper
        # edge; exclusions are expanded around all active parcel boxes.
        band = np.zeros_like(roi_mask)
        band[int(h*0.43):int(h*0.66), :] = 255
        mask = cv2.bitwise_and(roi_mask, band)
        for x, y, bw, bh in boxes:
            pad = max(14, int(0.12 * max(bw, bh)))
            x1, y1 = max(0, x-pad), max(0, y-pad)
            x2, y2 = min(w, x+bw+pad), min(h, y+bh+pad)
            mask[y1:y2, x1:x2] = 0
        return mask

    def robust_median(self, values):
        v = np.asarray(values, np.float32)
        v = v[np.isfinite(v)]
        if len(v) < self.min_vectors:
            return None, len(v)
        med = float(np.median(v))
        mad = float(np.median(np.abs(v-med)))
        lim = max(0.55, 3.0*1.4826*mad)
        inliers = v[np.abs(v-med) <= lim]
        if len(inliers) < self.min_vectors:
            return None, len(inliers)
        return float(np.median(inliers)), len(inliers)

    def estimate(self, frame, roi_mask, dt, frame_index, boxes):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = self.make_mask(roi_mask, boxes)
        result = {"speed": None, "source": "unavailable", "features": 0, "age": None}

        if self.prev_gray is not None:
            pts = cv2.goodFeaturesToTrack(self.prev_gray, maxCorners=500,
                qualityLevel=0.004, minDistance=5, blockSize=5, mask=mask)
            flow_x = []
            if pts is not None and len(pts) >= self.min_vectors:
                nxt, sf, _ = cv2.calcOpticalFlowPyrLK(
                    self.prev_gray, gray, pts, None, winSize=(25,25), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 30, .01))
                if nxt is not None and sf is not None:
                    back, sb, _ = cv2.calcOpticalFlowPyrLK(
                        gray, self.prev_gray, nxt, None, winSize=(25,25), maxLevel=3,
                        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 30, .01))
                    if back is not None and sb is not None:
                        old, new, rev = pts.reshape(-1,2), nxt.reshape(-1,2), back.reshape(-1,2)
                        flow = new-old
                        fb = np.linalg.norm(old-rev, axis=1)
                        valid = (sf.reshape(-1)==1) & (sb.reshape(-1)==1) & (fb<1.4)
                        valid &= np.isfinite(flow).all(axis=1)
                        valid &= (np.abs(flow[:,1])<2.5) & (np.abs(flow[:,0])<20)
                        flow_x = flow[valid,0].tolist()
            dx, n = self.robust_median(flow_x)
            source = "sparse LK"
            if dx is None:
                dense = cv2.calcOpticalFlowFarneback(
                    self.prev_gray, gray, None, .5, 3, 21, 3, 5, 1.2, 0)
                ys, xs = np.where(mask>0)
                if len(xs):
                    step=max(1, len(xs)//3500)
                    vec=dense[ys[::step],xs[::step]]
                    valid=np.isfinite(vec).all(axis=1)
                    valid &= (np.abs(vec[:,1])<2.5)&(np.abs(vec[:,0])>.08)&(np.abs(vec[:,0])<20)
                    dx,n=self.robust_median(vec[valid,0])
                    source="dense Farneback"
            if dx is not None and n >= self.min_vectors:
                raw=abs(dx)/max(float(dt),1e-6)
                if .5 <= raw <= 1200:
                    self.samples.append(raw)
                    med=float(np.median(self.samples))
                    self.smoothed=med if self.smoothed is None else self.alpha*med+(1-self.alpha)*self.smoothed
                    self.last_valid_frame=frame_index
                    result={"speed":self.smoothed,"source":source,"features":n,"age":0}
        self.prev_gray=gray
        if result["speed"] is None and self.smoothed is not None and self.last_valid_frame is not None:
            age=frame_index-self.last_valid_frame
            if age<=self.max_hold:
                result={"speed":self.smoothed,"source":f"held ({age} frames)","features":0,"age":age}
        return result


def crossing_confirmed(track, line_x):
    if track.counted or track.hits < 4 or len(track.history) < 4:
        return False
    recent=track.history[-4:]
    xs=[p[1] for p in recent]
    return (xs[0] >= line_x+8 and xs[-1] <= line_x-8
            and xs[0]-xs[-1] >= 12 and sum(x>line_x for x in xs[:-1])>=2)


def parse_args():
    p=argparse.ArgumentParser(description="Conveyor parcel monitor — V13 final integrated candidate")
    p.add_argument("--source",required=True)
    p.add_argument("--output",default="output/demo_annotated_v13.mp4")
    p.add_argument("--audit",default="output/crossing_audit_v13.csv")
    p.add_argument("--observations",default="output/observations_v13.csv")
    p.add_argument("--speed-log",default="output/speed_v13.csv")
    p.add_argument("--line-x",type=float,default=.55)
    p.add_argument("--min-area",type=int,default=3200)
    p.add_argument("--show",action="store_true")
    p.add_argument("--show-raw",action="store_true")
    return p.parse_args()


def main():
    a=parse_args()
    source=int(a.source) if a.source.isdigit() else a.source
    cap=cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {a.source}")
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps<=0: fps=30.0
    w,h=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w<=0 or h<=0:
        cap.release()
        raise SystemExit("Invalid source dimensions.")
    roi,poly=build_roi(w,h)
    detector=ParcelDetector(w,h,a.min_area)
    tracker=ParcelTracker()
    speed_estimator=BeltSpeedEstimator()
    line_x=int(np.clip(a.line_x,.05,.95)*w)
    count=candidates=frame_no=0
    recent=deque()
    audit_rows=[]
    obs_rows=[]
    speed_rows=[]

    for path in (a.output,a.audit,a.observations,a.speed_log):
        os.makedirs(os.path.dirname(path) or ".",exist_ok=True)
    writer=cv2.VideoWriter(a.output,cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
    if not writer.isOpened():
        cap.release()
        raise SystemExit("Cannot create output MP4; check path/codec.")

    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            dets=detector.detect(frame,roi)
            tracks=tracker.update(dets,frame_no,fps)

            for i,d in enumerate(dets):
                x,y,bw,bh=d["bbox"]; cx,cy=d["centroid"]
                obs_rows.append({"kind":"detection","frame":frame_no,"time_s":round(frame_no/fps,3),
                    "track_id":"","item":i,"cx":cx,"cy":cy,"x":x,"y":y,"w":bw,"h":bh,
                    "hits":"","missed":"","counted":""})
            for tr in tracks:
                x,y,bw,bh=tr.bbox; cx,cy=tr.centroid
                obs_rows.append({"kind":"track","frame":frame_no,"time_s":round(frame_no/fps,3),
                    "track_id":tr.track_id,"item":"","cx":cx,"cy":cy,"x":x,"y":y,"w":bw,"h":bh,
                    "hits":tr.hits,"missed":tr.missed,"counted":tr.counted})

            active_boxes=[tr.bbox for tr in tracks if tr.missed==0 and tr.hits>=2]
            speed=speed_estimator.estimate(frame,roi,1.0/fps,frame_no,active_boxes)
            speed_rows.append({"frame":frame_no,"time_s":round(frame_no/fps,3),
                "speed_px_s":"" if speed["speed"] is None else round(float(speed["speed"]),3),
                "source":speed["source"],"features":speed["features"],
                "age_frames":"" if speed["age"] is None else speed["age"]})

            while recent and frame_no-recent[0][0] > int(.8*fps):
                recent.popleft()

            for tr in tracks:
                if crossing_confirmed(tr,line_x):
                    candidates+=1
                    x,y,bw,bh=tr.bbox; cx,cy=tr.centroid
                    duplicate=any(abs(cy-old_y)<=max(55,int(.42*max(bh,old_h)))
                                  for _,old_y,old_h in recent)
                    decision="suppressed_duplicate" if duplicate else "counted"
                    if not duplicate:
                        count+=1
                        recent.append((frame_no,cy,bh))
                    audit_rows.append({"frame":frame_no,"time_s":round(frame_no/fps,3),
                        "track_id":tr.track_id,"cx":cx,"cy":cy,"w":bw,"h":bh,
                        "hits":tr.hits,"decision":decision,"count":count,"candidates":candidates})
                    tr.counted=True

            # Overlay after crossing decisions so status colour is up to date.
            if a.show_raw:
                for d in dets:
                    x,y,bw,bh=d["bbox"]
                    cv2.rectangle(frame,(x,y),(x+bw,y+bh),(220,0,220),1)
            for tr in tracks:
                if tr.hits<4 or tr.missed>0: continue
                x,y,bw,bh=tr.bbox; cx,cy=tr.centroid
                colour=(0,220,100) if tr.counted else (255,170,0)
                cv2.rectangle(frame,(x,y),(x+bw,y+bh),colour,2)
                draw_label(frame,f"ID {tr.track_id}",(x,max(22,y-8)),.5,colour)
                cv2.circle(frame,(cx,cy),4,(0,0,255),-1)

            speed_text="BELT SPEED: unavailable" if speed["speed"] is None else f"BELT SPEED: {speed['speed']:.1f} px/s"
            draw_label(frame,f"PARCELS COUNTED: {count}",(22,40),.8,(0,255,255))
            draw_label(frame,f"CROSSING CANDIDATES: {candidates}",(22,74),.55,(255,220,80))
            draw_label(frame,speed_text,(22,108),.62,(255,220,80))
            draw_label(frame,f"SPEED: {speed['source']} | features {speed['features']}",(22,138),.42,(255,220,80))
            draw_label(frame,"V13 FINAL CANDIDATE | RIGHT-TO-LEFT",(22,h-18),.43)
            cv2.polylines(frame,[poly],True,(255,180,0),2)
            cv2.line(frame,(line_x,0),(line_x,h),(0,255,255),2)
            writer.write(frame)
            if a.show:
                cv2.imshow("Conveyor Parcel Monitor V13",frame)
                if cv2.waitKey(1)&0xFF==ord("q"): break
            frame_no+=1
    finally:
        cap.release()
        writer.release()
        if a.show: cv2.destroyAllWindows()

    def write_csv(path,rows,fields):
        with open(path,"w",newline="",encoding="utf-8") as f:
            cw=csv.DictWriter(f,fieldnames=fields)
            cw.writeheader()
            cw.writerows(rows)
    write_csv(a.audit,audit_rows,["frame","time_s","track_id","cx","cy","w","h","hits","decision","count","candidates"])
    write_csv(a.observations,obs_rows,["kind","frame","time_s","track_id","item","cx","cy","x","y","w","h","hits","missed","counted"])
    write_csv(a.speed_log,speed_rows,["frame","time_s","speed_px_s","source","features","age_frames"])
    print(f"Processed frames: {frame_no}")
    print(f"Crossing candidates: {candidates}")
    print(f"Accepted parcel count: {count}")
    print(f"Annotated video: {a.output}")
    print(f"Crossing audit: {a.audit}")
    print(f"Observations: {a.observations}")
    print(f"Speed log: {a.speed_log}")


if __name__=="__main__":
    main()
