"""Measure the black marks and the dotted edge in a fixed-camera conveyor recording."""
import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from conveyor import TokenTracker, frame_time, make_writer, open_source, touching_centers


def project(matrix, xy):
    points = np.asarray(xy, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, matrix).reshape(-1, 2)


class PaperGeometry:
    def __init__(self, cfg):
        width, height = cfg["analysis_size"]
        image = np.float32(cfg["a4_corners_px"])
        # X increases in the direction of the pull. Units in the table plane are cm.
        plane = np.float32([[29.7, 0], [0, 0], [0, 21], [29.7, 21]])
        self.to_table = cv2.getPerspectiveTransform(image, plane)
        self.to_image = np.linalg.inv(self.to_table)
        self.gate = float(project(self.to_table, [[cfg["gate_fraction"] * width, .45 * height]])[0, 0])


class TableReference:
    """Measure camera translation against fixed features on the left of the table."""
    def __init__(self):
        self.initial = None
        self.corners = None
        self.offset = np.zeros(2, np.float32)

    def update(self, gray):
        if self.initial is None:
            self.initial = gray.copy()
            h, w = gray.shape
            mask = np.zeros_like(gray)
            mask[8:h-8, 8:round(.30*w)] = 255
            self.corners = cv2.goodFeaturesToTrack(gray, 55, .008, 8, mask=mask)
            return self.offset
        if self.corners is None:
            return self.offset
        current, good, _ = cv2.calcOpticalFlowPyrLK(
            self.initial, gray, self.corners, None, winSize=(17, 17), maxLevel=2)
        if current is not None:
            delta = (current-self.corners).reshape(-1, 2)
            delta = delta[(good.ravel() > 0) & (np.linalg.norm(delta, axis=1) < 18)]
            if len(delta) >= 6:
                middle = np.median(delta, axis=0)
                agree = delta[np.linalg.norm(delta-middle, axis=1) < 1.25]
                if len(agree) >= 6:
                    self.offset = np.median(agree, axis=0)
        return self.offset


def paper_pixels(frame, gray):
    b = frame[:, :, 0].astype(np.int16)
    r = frame[:, :, 2].astype(np.int16)
    # The paper is neutral/cool. The varnished desk and fingers are warmer.
    return (gray > 122) & (b >= r - 9)


def surrounding_fraction(paper, center, radius):
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    x = np.rint(center[0] + radius * np.cos(angles)).astype(int)
    y = np.rint(center[1] + radius * np.sin(angles)).astype(int)
    valid = (x >= 0) & (x < paper.shape[1]) & (y >= 0) & (y < paper.shape[0])
    return float(paper[y[valid], x[valid]].mean()) if valid.any() else 0


def object_measurements(frame, gray, paper, cfg):
    h, w = gray.shape
    b, g, r = [c.astype(np.int16) for c in cv2.split(frame)]
    binary = np.uint8((gray < 109) & (np.abs(r-b) < 34) & (np.abs(g-b) < 28)) * 255
    top, bottom, left = round(.16*h), round(.69*h), round(cfg["object_min_x_fraction"]*w)
    binary[:top] = 0
    binary[bottom:] = 0
    binary[:, :left] = 0
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
    d = cfg["expected_circle_diameter_px"]
    flat_area = np.pi*(d/2)**2
    results = []
    for label in range(1, n):
        x, y, bw, bh, area = [int(v) for v in stats[label]]
        ratio = area / flat_area
        if not .54 <= ratio <= 2.60 or x <= left or y <= top or y+bh >= bottom or x+bw >= w-1:
            continue
        if .52*d <= bw <= 1.42*d and .54*d <= bh <= 1.50*d and ratio < 1.44:
            if not .46 < bw/bh < 1.65 or area/(bw*bh) < .49:
                continue
            centers = [centroids[label]]
        elif 1.47 <= ratio <= 2.60 and bw < 2.45*d and bh < 2.45*d:
            component = np.uint8(labels[y:y+bh, x:x+bw] == label)
            centers = [np.array([x+cx, y+cy]) for cx, cy in touching_centers(component, 2, d)]
        else:
            continue
        for point in centers:
            if surrounding_fraction(paper, point, .66*d) >= .58:
                results.append(np.asarray(point, dtype=np.float32))
    # At entry the upper member of the touching pair gets the earlier ID.
    return sorted(results, key=lambda p: (round(p[0]/6), p[1]))


class DotMotion:
    """Track small dark marks in the lower strip, independent of the big circles."""
    def __init__(self, cfg, geometry):
        self.cfg, self.geo = cfg, geometry
        self.prev = self.features = self.last_t = self.last_shift = None
        self.window = deque()
        self.dark_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))

    def find_features(self, gray, paper):
        h, w = gray.shape
        x0 = round(self.cfg["strip_min_x_fraction"]*w)
        y0, y1 = [round(f*h) for f in self.cfg["strip_y_fraction"]]
        region = gray[y0:y1, x0:]
        halo = cv2.boxFilter(paper[y0:y1, x0:].astype(np.float32), -1, (13, 13))
        contrast = cv2.morphologyEx(region, cv2.MORPH_BLACKHAT, self.dark_kernel)
        binary = np.uint8((contrast > 46) & (region < 155) & (halo > .53))
        n, labels, stats, centers = cv2.connectedComponentsWithStats(binary, 8)
        keep = ((stats[:, 4] >= 3) & (stats[:, 4] <= 105) & (stats[:, 2] <= 21)
                & (stats[:, 3] <= 14) & (stats[:, 3] >= 2))
        keep[0] = False
        xy = np.float32(centers[keep] + [x0, y0])
        # A handful of isolated desk or page-edge pixels is not a belt stripe.
        if len(xy):
            neighbors = xy[:, None, :] - xy[None, :, :]
            close = (np.abs(neighbors[:, :, 0]) < 35) & (np.abs(neighbors[:, :, 1]) < 26)
            xy = xy[close.sum(axis=1) >= 3]
        return xy

    def measure(self, gray, paper, timestamp, shift):
        xy = self.find_features(gray, paper)
        last, prev_xy, last_t, last_shift = self.prev, self.features, self.last_t, self.last_shift
        self.prev, self.features, self.last_t, self.last_shift = gray, xy, timestamp, shift.copy()
        if last is None or len(prev_xy) < 5 or len(xy) < 5 or not 0 < timestamp-last_t < .35:
            self.window.clear()
            return None, np.empty((0, 2), np.float32)
        dt = timestamp-last_t
        settings = dict(winSize=(19, 19), maxLevel=2)
        start = prev_xy.reshape(-1,1,2)
        after, ok1, _ = cv2.calcOpticalFlowPyrLK(last, gray, start, None, **settings)
        if after is None:
            self.window.clear()
            return None, np.empty((0, 2), np.float32)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, last, after, None, **settings)
        if back is None:
            self.window.clear()
            return None, np.empty((0, 2), np.float32)
        end = after[:, 0]
        valid = (ok1.ravel() == 1) & (ok2.ravel() == 1)
        valid &= np.linalg.norm(back[:, 0]-prev_xy, axis=1) < 1.25
        # Also verify that each point lands on an actual marker in the new frame.
        valid &= np.min(np.sum((end[:,None,:]-xy[None,:,:])**2, axis=2),axis=1) < 3.4**2
        begin, end = prev_xy[valid], end[valid]
        if len(end) >= 5:
            # Follow the first sheet in the leftmost marked area when two overlap.
            band = end[:,0] <= np.min(end[:,0]) + 166
            if band.sum() >= 5:
                begin, end = begin[band], end[band]
            delta = project(self.geo.to_table, end-shift) - project(self.geo.to_table, begin-last_shift)
            mid = np.median(delta, axis=0)
            residual = np.linalg.norm(delta-mid, axis=1)
            keep = residual < max(.032, 3*np.median(residual))
            if keep.sum() >= max(5, .55*len(end)):
                delta = np.median(delta[keep], axis=0)
                if np.linalg.norm(delta)/dt < 40:
                    self.window.append((timestamp, delta, dt))
                    while self.window and self.window[0][0] < timestamp-.22:
                        self.window.popleft()
                    velocity = np.sum([s[1] for s in self.window], axis=0)/sum(s[2] for s in self.window)
                    speed = float(np.linalg.norm(velocity))
                    return (0. if speed < .14 else speed), end[keep]
        self.window.clear()
        return None, np.empty((0, 2), np.float32)


def read_config(path):
    return json.loads(Path(path).read_text())


def process(args):
    cfg = read_config(args.config)
    output = Path(args.out)
    output.mkdir(exist_ok=True, parents=True)
    capture, live = open_source(str(args.source))
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not 1 < fps < 200:
        if not live:
            capture.release()
            raise ValueError("Recording has no usable frame rate")
        fps = 30.0  # Playback rate. Live measurements use the monotonic capture clock.
    geometry = PaperGeometry(cfg)
    tracker = TokenTracker(dict(token_diameter_cm=2.8, stop_threshold_cm_s=.18, max_speed_cm_s=50), geometry)
    reference = TableReference()
    motion = DotMotion(cfg, geometry)
    count = 0
    last_t = None
    writer = None
    started = time.monotonic()
    if args.video or args.show:
        from replay_overlay import draw
    try:
        with (output/'frames.csv').open('w',newline='') as ff, (output/'objects.csv').open('w',newline='') as of:
            frames, objects = csv.writer(ff), csv.writer(of)
            frames.writerow(['frame','time_s','count','belt_cm_s','belt_points','camera_dx_px','camera_dy_px'])
            objects.writerow(['frame','time_s','id','x_px','y_px','x_cm','y_cm','speed_cm_s','crossed'])
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                ts = frame_time(capture, live, fps, last_t, started)
                last_t = ts
                if cfg['clockwise_after_display_rotation']:
                    image = cv2.rotate(image,cv2.ROTATE_90_CLOCKWISE)
                if count == 0:
                    aw, ah = cfg['analysis_size']
                    h, w = image.shape[:2]
                    if abs(w / h / (aw / ah) - 1.) > .03:
                        raise ValueError("The input framing differs from this calibration. Check the rotation and frame aspect.")
                frame = cv2.resize(image, tuple(cfg['analysis_size']), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                paper = paper_pixels(frame,gray)
                shift = reference.update(gray)
                xy = object_measurements(frame,gray,paper,cfg)
                positions = list(project(geometry.to_table, np.array(xy)-shift)) if xy else []
                active = tracker.update(positions, ts)
                belt, points = motion.measure(gray,paper,ts,shift)
                frames.writerow([count, f'{ts:.4f}', tracker.total, '' if belt is None else f'{belt:.4f}',
                                 len(points), f'{shift[0]:.3f}', f'{shift[1]:.3f}'])
                for p, tr in zip(xy, active):
                    speed = '' if tr.speed is None else f'{tr.speed:.4f}'
                    objects.writerow([count, f'{ts:.4f}', tr.identifier, f'{p[0]:.3f}', f'{p[1]:.3f}',
                                      f'{tr.pos[0]:.4f}',f'{tr.pos[1]:.4f}',speed,int(tr.crossed)])
                count += 1
                if args.video or args.show:
                    display = draw(frame, cfg, geometry, ts, shift, xy, active, tracker.total, belt, points, live)
                    if args.video:
                        if writer is None:
                            writer = make_writer(output/'annotated.mp4', fps, (display.shape[1],display.shape[0]))
                        writer.write(display)
                    if args.show:
                        cv2.imshow('Conveyor counter | Q to finish', display)
                        if cv2.waitKey(1) & 255 in (ord('q'), 27):
                            break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    if count == 0:
        raise ValueError("No video frames decoded")
    print(cfg['take'],count,'frames,',tracker.total,'crossings;',round(last_t,2),'s')


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source', required=True, help='Path to the original MP4, or a webcam index such as 0')
    cli.add_argument('--config', required=True)
    cli.add_argument('--out', required=True)
    cli.add_argument('--video', action='store_true')
    cli.add_argument('--show', action='store_true', help='Show the annotated feed. Press Q to finish.')
    args=cli.parse_args()
    cv2.setNumThreads(1)
    process(args)
