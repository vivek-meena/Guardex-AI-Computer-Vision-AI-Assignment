"""Calibrate and run a fixed-camera counter for flat blue tokens on a marked belt."""
import argparse
import csv
import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def open_source(source):
    is_camera = source.isdecimal()
    capture = cv2.VideoCapture(int(source) if is_camera else source)
    if not capture.isOpened():
        raise ValueError(f"Cannot open {source}. Check the file or camera permission.")
    if is_camera:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture, is_camera


def new_config(corners, size, length, width, diameter):
    h, w = size
    return {
        "corners_normalized": (np.array(corners) / [w - 1, h - 1]).tolist(),
        "image_aspect": w / h, "length_cm": length, "width_cm": width,
        "token_diameter_cm": diameter, "gate_fraction": 0.60,
        "belt_strip_y": [0.035, 0.235], "object_lane_y": [0.26, 0.985],
        "hsv_low": [90, 70, 35], "hsv_high": [138, 255, 255],
        "analysis_width_px": 560, "stop_threshold_cm_s": 0.35,
        "max_speed_cm_s": 35.0,
    }


def calibrate(args):
    cap, _ = open_source(args.source)
    try:
        ok, source = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError("No calibration frame available.")
    h, w = source.shape[:2]
    scale = min(1.0, 1100 / w, 670 / h)
    preview = cv2.resize(source, (round(w * scale), round(h * scale)))
    ph, pw = preview.shape[:2]
    points = []
    title = "Calibration | R reset | Enter save | Esc cancel"
    labels = ["upstream / stripe side", "downstream / stripe side",
              "downstream / opposite side", "upstream / opposite side"]

    def click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, click)
    try:
        while True:
            frame = preview.copy()
            for index, point in enumerate(points):
                cv2.circle(frame, point, 5, (0, 220, 255), -1)
                cv2.putText(frame, str(index + 1), point, 0, 0.65, (0, 0, 0), 2)
            message = "Click " + labels[len(points)] if len(points) < 4 else "Check polygon, then press Enter"
            cv2.rectangle(frame, (0, 0), (pw, 30), (25, 31, 36), -1)
            cv2.putText(frame, message, (8, 21), 0, 0.53, (255, 255, 255), 1, cv2.LINE_AA)
            if len(points) >= 2:
                cv2.polylines(frame, [np.int32(points)], len(points) == 4, (0, 220, 255), 2)
            cv2.imshow(title, frame)
            key = cv2.waitKey(30) & 255
            if key == 27:
                return
            if key in (ord("r"), ord("R")):
                points.clear()
            if key in (10, 13) and len(points) == 4:
                if not cv2.isContourConvex(np.int32(points)) or cv2.contourArea(np.int32(points)) < 1400:
                    raise ValueError("Use four bounding corners in order around the belt.")
                config = new_config(points, (ph, pw), args.length_cm, args.width_cm, args.diameter_cm)
                config["image_aspect"] = w / h
                Path(args.out).write_text(json.dumps(config, indent=2) + "\n")
                print(f"Saved {args.out}")
                return
    finally:
        cv2.destroyAllWindows()


class Geometry:
    def __init__(self, config, image_shape):
        h, w = image_shape[:2]
        if abs(w / h / config["image_aspect"] - 1) > 0.025:
            raise ValueError("The frame aspect changed. Calibrate the current framing.")
        self.length = config["length_cm"]
        self.width = config["width_cm"]
        cols = int(config["analysis_width_px"])
        rows = round((cols - 1) * self.width / self.length) + 1
        self.size = (cols, rows)
        self.cm_per_px = np.array([self.length / (cols - 1), self.width / (rows - 1)])
        src = np.float32(np.array(config["corners_normalized"]) * [w - 1, h - 1])
        dst = np.float32([[0, 0], [cols - 1, 0], [cols - 1, rows - 1], [0, rows - 1]])
        self.to_plane = cv2.getPerspectiveTransform(src, dst)
        self.to_camera = np.linalg.inv(self.to_plane)
        self.gate = config["gate_fraction"] * self.length

    def original_points(self, points_cm):
        pixels = np.float32(np.array(points_cm) / self.cm_per_px).reshape(-1, 1, 2)
        result = cv2.perspectiveTransform(pixels, self.to_camera)
        return np.int32(np.round(result.reshape(-1, 2)))


def touching_centers(component, count, diameter):
    padded = np.pad(component, 2)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    # Each visible circular top should have its own interior peak of plausible radius.
    search = distance.copy()
    centers = []
    for _ in range(count):
        _, value, _, (x, y) = cv2.minMaxLoc(search)
        if value < 0.32 * diameter:
            return []
        centers.append((x - 2, y - 2))
        cv2.circle(search, (x, y), round(0.78 * diameter), 0, -1)
    return centers


def find_tokens(plane, config, geometry):
    hsv = cv2.cvtColor(plane, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.uint8(config["hsv_low"]), np.uint8(config["hsv_high"]))
    top, bottom = [round(f * mask.shape[0]) for f in config["object_lane_y"]]
    mask[:top] = 0
    mask[bottom:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    diameter = config["token_diameter_cm"] / geometry.cm_per_px[0]
    single_area = math.pi * (diameter / 2) ** 2
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    detections, ambiguous = [], 0
    for label in range(1, n):
        x, y, w, h, area = stats[label]
        ratio = area / single_area
        # Ignore cut-off tops at the edges, where a centroid would shift inward.
        if ratio < 0.52 or x < 2 or x + w > mask.shape[1] - 2 or y <= top or y + h >= bottom:
            continue
        if ratio <= 1.48:
            detections.append(centroids[label] * geometry.cm_per_px)
            continue
        count = int(round(ratio))
        if 2 <= count <= 4 and abs(count - ratio) <= 0.32:
            part = np.uint8(labels[y:y+h, x:x+w] == label)
            centers = touching_centers(part, count, diameter)
            if centers:
                detections.extend((np.array(p) + [x, y]) * geometry.cm_per_px for p in centers)
                continue
        ambiguous += 1
    return detections, ambiguous


class BeltMotion:
    def __init__(self, config, geometry):
        self.geometry = geometry
        self.config = config
        self.previous = None
        self.time = None
        self.history = deque()
        self.still_since = None

    def invalid(self):
        self.history.clear()
        self.still_since = None
        return None, 0

    def update(self, plane, timestamp):
        h, w = plane.shape[:2]
        y1, y2 = [round(f * h) for f in self.config["belt_strip_y"]]
        strip = cv2.cvtColor(plane[y1:y2, round(.035*w):round(.965*w)], cv2.COLOR_BGR2GRAY)
        previous, prev_time = self.previous, self.time
        self.previous, self.time = strip, timestamp
        if previous is None or not 0 < timestamp - prev_time <= 0.35 or np.std(strip) < 3.5:
            return self.invalid()
        dt = timestamp - prev_time
        points = cv2.goodFeaturesToTrack(previous, maxCorners=55, qualityLevel=0.025, minDistance=6)
        if points is None or len(points) < 6:
            return self.invalid()
        settings = dict(winSize=(17, 17), maxLevel=2)
        following, ok1, _ = cv2.calcOpticalFlowPyrLK(previous, strip, points, None, **settings)
        if following is None:
            return self.invalid()
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(strip, previous, following, None, **settings)
        if back is None:
            return self.invalid()
        end = following[:, 0]
        delta = end - points[:, 0]
        valid = (ok1.ravel() == 1) & (ok2.ravel() == 1)
        valid &= np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 1.0
        valid &= (end[:, 0] > 2) & (end[:, 0] < strip.shape[1]-3)
        valid &= (end[:, 1] > 2) & (end[:, 1] < strip.shape[0]-3)
        valid &= np.abs(delta[:, 1]) < 1.5 + 0.22 * np.abs(delta[:, 0])
        dx = delta[valid, 0]
        if len(dx) < 6:
            return self.invalid()
        center = np.median(dx)
        dispersion = np.median(np.abs(dx - center))
        inliers = dx[np.abs(dx - center) <= max(.6, 3 * dispersion)]
        if len(inliers) < max(6, 0.6 * len(dx)) or dispersion > 1.5:
            return self.invalid()
        velocity = float(np.median(inliers) * self.geometry.cm_per_px[0] / dt)
        if abs(velocity) > self.config["max_speed_cm_s"]:
            return self.invalid()
        # The spatial median handles outlier features. Averaging the signed distance
        # over time reduces pixel quantization when the belt moves slowly.
        self.history.append((timestamp, velocity * dt, dt))
        while self.history and self.history[0][0] < timestamp - 0.16:
            self.history.popleft()
        estimate = sum(d for _, d, _ in self.history) / sum(t for _, _, t in self.history)
        if abs(velocity) < self.config["stop_threshold_cm_s"]:
            if self.still_since is None:
                self.still_since = timestamp
            if timestamp - self.still_since >= 0.20:
                estimate = 0.0
        else:
            self.still_since = None
        return abs(estimate), len(inliers)


@dataclass
class Track:
    identifier: int
    pos: np.ndarray
    last: float
    samples: deque = field(default_factory=deque)
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    speed: float | None = None
    armed: bool = False
    counted: bool = False
    crossed: bool = False

    def observe(self, pos, timestamp, gate, deadband, stop_threshold):
        gap = timestamp - self.last
        self.crossed = False
        if gap > 0.26:
            self.armed = False
            self.samples.clear()
            self.velocity = np.zeros(2)
        self.pos, self.last = pos, timestamp
        self.samples.append((timestamp, pos))
        while self.samples and self.samples[0][0] < timestamp - 0.30:
            self.samples.popleft()
        self.speed = None
        if len(self.samples) >= 3 and timestamp - self.samples[0][0] >= 0.105:
            times = np.array([t for t, _ in self.samples])
            offsets = times - times.mean()
            positions = np.array([p for _, p in self.samples])
            self.velocity = offsets @ (positions - positions.mean(axis=0)) / (offsets @ offsets)
            self.speed = float(np.linalg.norm(self.velocity))
            if self.speed < stop_threshold:
                self.speed = 0.0
        if pos[0] < gate - deadband:
            self.armed = True
        elif self.armed and not self.counted and pos[0] > gate + deadband:
            self.counted, self.crossed = True, True


class TokenTracker:
    def __init__(self, config, geometry):
        self.tracks = {}
        self.next_id = 1
        self.total = 0
        self.gate = geometry.gate
        self.deadband = max(0.18, config["token_diameter_cm"] * 0.17)
        self.stop_threshold = config["stop_threshold_cm_s"]
        self.max_speed = config["max_speed_cm_s"]

    def update(self, observations, timestamp):
        self.tracks = {i:t for i,t in self.tracks.items() if timestamp - t.last <= 0.48}
        tracks = list(self.tracks.values())
        matches = {}
        if tracks and observations:
            dt = np.array([timestamp - t.last for t in tracks])
            predicted = np.array([t.pos + t.velocity * delta for t, delta in zip(tracks, dt)])
            costs = np.linalg.norm(predicted[:, None, :] - np.array(observations)[None, :, :], axis=2)
            gates = 0.48 + self.max_speed * dt
            allowed = costs <= gates[:, None]
            rows, cols = linear_sum_assignment(np.where(allowed, costs, 1e6))
            matches = {int(c):tracks[r] for r, c in zip(rows, cols) if allowed[r, c]}
        visible = []
        for index, pos in enumerate(observations):
            track = matches.get(index)
            if track is None:
                track = Track(self.next_id, pos, timestamp)
                self.tracks[track.identifier] = track
                self.next_id += 1
            track.observe(pos, timestamp, self.gate, self.deadband, self.stop_threshold)
            self.total += int(track.crossed)
            visible.append(track)
        return visible


def put(frame, text, pos, scale=.55, color=(245, 246, 245), thickness=1):
    cv2.putText(frame, text, tuple(map(int, pos)), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def annotate(frame, geometry, config, tracks, count, belt, n_points, ambiguous, is_camera):
    out = frame.copy()
    h, w = out.shape[:2]
    mint, amber, ink = (170, 231, 95), (59, 211, 255), (40, 38, 26)
    top, bottom = [f * geometry.width for f in config["belt_strip_y"]]
    strip = geometry.original_points([(0, top), (geometry.length, top),
                                      (geometry.length, bottom), (0, bottom)])
    cv2.polylines(out, [strip], True, (170, 158, 55), 1, cv2.LINE_AA)
    ends = geometry.original_points([(geometry.gate, 0.245 * geometry.width),
                                     (geometry.gate, 0.995 * geometry.width)])
    cv2.line(out, tuple(ends[0]), tuple(ends[1]), amber, 2, cv2.LINE_AA)
    put(out, "COUNT LINE", ends[1] + [5, -6], .40, (48, 57, 76), 2)
    for track in tracks:
        center = geometry.original_points([track.pos])[0]
        radius = max(6, round(w * 0.019))
        cv2.circle(out, tuple(center), radius, mint, 2, cv2.LINE_AA)
        value = "..." if track.speed is None else f"{track.speed:.1f}"
        label = f"#{track.identifier}  {value} cm/s"
        text_size, _ = cv2.getTextSize(label, 0, .44, 1)
        tx = max(0, min(w - text_size[0] - 7, center[0] + radius + 2))
        ty = max(18, min(h - 3, center[1] - 2))
        cv2.rectangle(out, (tx, ty - 14), (tx + text_size[0] + 5, ty + 4), ink, -1)
        put(out, label, (tx + 3, ty), .44)
    display_w = max(640, w)
    header_h = 68
    if display_w != w:
        out = cv2.resize(out, (display_w, round(h * display_w / w)))
    head = np.full((header_h, display_w, 3), (46, 39, 24), np.uint8)
    split1, split2 = int(display_w * .23), int(display_w * .59)
    status = "overlap uncertain" if ambiguous else f"{n_points} belt points"
    for left, title, value in [
        (14, "OBJECTS PASSED", str(count)),
        (split1, "BELT SPEED", "unavailable" if belt is None else f"{belt:.1f} cm/s"),
        (split2, "CAMERA" if is_camera else "FILE REPLAY", status),
    ]:
        put(head, title, (left, 21), .40, (192, 209, 193))
        put(head, value, (left, 53), .77, (249, 251, 246), 2)
    rendered = np.vstack([head, out])
    return rendered[:rendered.shape[0] // 2 * 2, :rendered.shape[1] // 2 * 2]


def frame_time(capture, is_camera, fps, last_time, started):
    if is_camera:
        return time.monotonic() - started
    pts = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
    if math.isfinite(pts) and pts >= 0 and (last_time is None or pts > last_time):
        return pts
    # Some capture backends omit timestamps. This fallback assumes a constant-rate file.
    return 0.0 if last_time is None else last_time + 1 / fps


def make_writer(path, fps, size):
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise ValueError("Cannot encode the output video. Try running without --video.")


def run(args):
    config = json.loads(Path(args.config).read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap, is_camera = open_source(args.source)
    writer = None
    fps = args.fps or cap.get(cv2.CAP_PROP_FPS)
    if not 0 < fps <= 300:
        if not is_camera:
            cap.release()
            raise ValueError("No usable file frame rate. Pass --fps for a known constant-rate source.")
        fps = 30.0  # Writer playback rate only. Live speed always uses capture timestamps.
    runtime = []
    frame_count = 0
    last_time = None
    started = time.monotonic()
    try:
        with (out_dir / "frames.csv").open("w", newline="") as ff, (out_dir / "objects.csv").open("w", newline="") as of:
            frame_log, object_log = csv.writer(ff), csv.writer(of)
            frame_log.writerow(["frame", "time_s", "passed", "belt_cm_s", "belt_points", "ambiguous"])
            object_log.writerow(["frame", "time_s", "id", "x_cm", "y_cm", "object_cm_s", "crossed"])
            while True:
                tick = time.perf_counter()
                ok, image = cap.read()
                if not ok:
                    break
                ts = frame_time(cap, is_camera, fps, last_time, started)
                last_time = ts
                if frame_count == 0:
                    image_height, image_width = image.shape[:2]
                    geometry = Geometry(config, image.shape)
                    motion, tracker = BeltMotion(config, geometry), TokenTracker(config, geometry)
                plane = cv2.warpPerspective(image, geometry.to_plane, geometry.size)
                detections, ambiguous = find_tokens(plane, config, geometry)
                tracks = tracker.update(detections, ts)
                belt, support = motion.update(plane, ts)
                frame_log.writerow([frame_count, f"{ts:.4f}", tracker.total,
                                    "" if belt is None else f"{belt:.4f}", support, ambiguous])
                for tr in tracks:
                    object_log.writerow([frame_count, f"{ts:.4f}", tr.identifier,
                                         f"{tr.pos[0]:.4f}", f"{tr.pos[1]:.4f}",
                                         "" if tr.speed is None else f"{tr.speed:.4f}", int(tr.crossed)])
                stop = False
                if args.video or args.show:
                    display = annotate(image, geometry, config, tracks, tracker.total,
                                       belt, support, ambiguous, is_camera)
                    if args.video:
                        if writer is None:
                            writer = make_writer(out_dir / "annotated.mp4", fps,
                                                 (display.shape[1], display.shape[0]))
                        writer.write(display)
                    if args.show:
                        cv2.imshow("Conveyor | Q to finish", display)
                        stop = cv2.waitKey(1) & 255 in (ord("q"), 27)
                runtime.append((time.perf_counter() - tick) * 1000)
                frame_count += 1
                if stop or (args.seconds is not None and ts >= args.seconds):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    if not frame_count:
        raise ValueError("No frames were processed.")
    summary = dict(frames=frame_count, passed=tracker.total, input_type="camera" if is_camera else "file",
                   source_fps_or_writer_fps=fps, video_written=args.video,
                   average_loop_fps=1000 / float(np.mean(runtime)),
                   p50_loop_ms=float(np.median(runtime)), p95_loop_ms=float(np.percentile(runtime, 95)),
                   input_wh=[image_width, image_height])
    summary["analysis_wh"] = list(geometry.size)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("calibrate", help="Click four fixed corners around the measured belt plane.")
    setup.add_argument("--source", required=True, help="Video file or numeric webcam index.")
    setup.add_argument("--length-cm", type=float, required=True)
    setup.add_argument("--width-cm", type=float, required=True)
    setup.add_argument("--diameter-cm", type=float, required=True)
    setup.add_argument("--out", default="rig.json")
    process = sub.add_parser("run", help="Measure, count and log.")
    process.add_argument("--source", required=True)
    process.add_argument("--config", required=True)
    process.add_argument("--out-dir", default="results")
    process.add_argument("--show", action="store_true")
    process.add_argument("--video", action="store_true", help="Also save annotated.mp4.")
    process.add_argument("--seconds", type=float, help="Stop after this many source seconds.")
    process.add_argument("--fps", type=float, help="Known file frame rate for missing metadata or playback.")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    try:
        if args.command == "calibrate":
            if min(args.length_cm, args.width_cm, args.diameter_cm) <= 0:
                parser.error("Use positive dimensions, measured in centimetres.")
            calibrate(args)
        else:
            run(args)
    except (ValueError, OSError, cv2.error) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
