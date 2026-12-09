"""Draw the measured values on a 720p copy of the original recording."""
import cv2
import numpy as np


INK = (43, 33, 25)
PANEL = (56, 44, 33)
BORDER = (84, 70, 56)
WHITE = (248, 245, 237)
MUTED = (198, 183, 159)
GREEN = (154, 234, 139)
CYAN = (234, 218, 83)
GOLD = (77, 207, 255)
FONT = cv2.FONT_HERSHEY_DUPLEX


def text(frame, value, pos, scale=.60, color=WHITE, thickness=1):
    cv2.putText(frame, str(value), pos, FONT, scale, color, thickness, cv2.LINE_AA)


def draw(frame, cfg, geometry, ts, shift, xy, tracks, total, belt, points, live=False):
    canvas = np.full((720, 1280, 3), INK, np.uint8)
    cv2.rectangle(canvas, (0, 0), (1280, 95), PANEL, -1)
    text(canvas, 'Conveyor counter', (24, 46), 1.09, WHITE, 2)
    source_label = 'LIVE CAMERA' if live else 'RECORDED CAMERA'
    text(canvas, source_label+'  /  TAKE '+cfg['take'], (25, 77), .51, MUTED)
    for x in (455, 690, 1025):
        cv2.line(canvas, (x, 18), (x, 78), BORDER, 1)
    text(canvas, 'OBJECTS PASSED', (480, 32), .57, MUTED)
    text(canvas, str(total), (480, 76), 1.24, GREEN, 2)
    text(canvas, 'BELT SPEED', (715, 32), .57, MUTED)
    if belt is None:
        text(canvas, 'Unavailable', (715, 74), .86, MUTED)
    else:
        number = f'{belt:.1f}'
        text(canvas, number, (715, 77), 1.25, CYAN, 2)
        tw = cv2.getTextSize(number, FONT, 1.25, 2)[0][0]
        text(canvas, 'cm/s', (729+tw, 75), .64, MUTED)
    text(canvas, 'ELAPSED', (1051, 32), .57, MUTED)
    text(canvas, f'{int(ts//60):02d}:{ts%60:04.1f}', (1050, 76), 1.02, WHITE, 2)

    cam = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_LINEAR)
    cam_scale = 960 / frame.shape[1]
    # Draw the line in the established table plane, correcting for camera shift.
    gate_points = np.float32([[[geometry.gate, -40], [geometry.gate, 60]]])
    projected = cv2.perspectiveTransform(gate_points, geometry.to_image)[0] + shift
    ys = [round(.145*frame.shape[0]), round(.71*frame.shape[0])]
    ends = []
    for y in ys:
        ratio = (y-projected[0,1])/(projected[1,1]-projected[0,1])
        x = projected[0,0] + ratio*(projected[1,0]-projected[0,0])
        ends.append(tuple(np.int32(np.rint([x*cam_scale,y*cam_scale]))))
    cv2.line(cam, ends[0], ends[1], (45, 54, 55), 5, cv2.LINE_AA)
    cv2.line(cam, ends[0], ends[1], GOLD, 2, cv2.LINE_AA)
    x, y = ends[0]
    cv2.arrowedLine(cam, (x+16, y), (x-24, y), (38,48,59), 5, cv2.LINE_AA, tipLength=.32)
    cv2.arrowedLine(cam, (x+16, y), (x-24, y), GOLD, 2, cv2.LINE_AA, tipLength=.32)
    for point in points:
        loc = tuple(np.int32(np.rint(cam_scale*point)))
        cv2.circle(cam, loc, 3, (56,68,44), 1, cv2.LINE_AA)
        cv2.circle(cam, loc, 2, CYAN, -1, cv2.LINE_AA)
    for raw, tr in zip(xy, tracks):
        c = tuple(np.int32(np.rint(raw*cam_scale)))
        radius = round(.48*cfg['expected_circle_diameter_px']*cam_scale)
        clr = GOLD if tr.crossed else GREEN
        cv2.circle(cam, c, radius, (38,48,39), 4, cv2.LINE_AA)
        cv2.circle(cam, c, radius, clr, 2, cv2.LINE_AA)
        name = str(tr.identifier)
        tw, th = cv2.getTextSize(name, FONT, .69, 1)[0]
        pos = (c[0]-tw//2, c[1]+th//2)
        text(cam, name, pos, .69, (25,29,21), 4)
        text(cam, name, pos, .69, WHITE, 1)
    canvas[105:645, 16:976] = cam

    cv2.rectangle(canvas, (992, 105), (1263, 644), PANEL, -1)
    text(canvas, 'Object speeds', (1010, 146), .82, WHITE, 2)
    text(canvas, 'ID', (1012, 192), .54, MUTED)
    text(canvas, 'cm/s', (1173, 192), .54, MUTED)
    cv2.line(canvas, (1010, 204), (1243, 204), BORDER, 1)
    for i, tr in enumerate(sorted(tracks,key=lambda t:t.identifier)):
        y = 244 + i*48
        if y > 555:
            break
        cv2.circle(canvas, (1019, y-6), 5, GREEN, -1, cv2.LINE_AA)
        text(canvas, f'{tr.identifier:02d}', (1038, y), .70)
        text(canvas, '--' if tr.speed is None else f'{tr.speed:.1f}', (1164, y), .72)
    if not tracks:
        text(canvas, 'Waiting for objects', (1012, 246), .55, MUTED)
    cv2.line(canvas, (1010, 561), (1243, 561), BORDER, 1)
    text(canvas, 'BELT MEASUREMENT', (1012, 590), .5, MUTED)
    support = f'{len(points)} tracked marks' if len(points) else 'Seeking belt marks'
    text(canvas, support, (1012, 622), .56, CYAN if len(points) else MUTED)

    cv2.line(canvas, (16, 660), (1263, 660), BORDER, 1)
    cv2.arrowedLine(canvas, (54, 689), (28, 689), GOLD, 2, cv2.LINE_AA, tipLength=.32)
    text(canvas, 'Counting direction', (68, 695), .59)
    cv2.circle(canvas, (350, 688), 5, CYAN, -1, cv2.LINE_AA)
    text(canvas, 'Paper marks used for belt speed', (367, 695), .59)
    text(canvas, 'A4 scale  /  29.7 x 21 cm', (923, 695), .55, MUTED)
    return canvas
