"""Render paired videos and a CSV from suv_demo.py outputs, without a GPU."""
import csv
import json
from pathlib import Path
import sys

import cv2
import imageio.v2 as io
import numpy as np

RED, BLUE, MINT = (255, 100, 84), (72, 172, 255), (79, 234, 173)
WHITE, DIM = (238, 244, 249), (165, 184, 204)
PAIRS = {'lead_brake': 'lead_cruise', 'cutin': 'side_cruise', 'cutout': 'lead_cruise'}


def panel(folder, rows, k):
    r = rows[k]
    npc = r['npc']
    frame = np.full((720, 720, 3), [16, 26, 37], np.uint8)
    def label(x, y, s, color=WHITE, size=.55):
        cv2.putText(frame, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
    label(18, 32, folder.name.upper() + '   /   ' + folder.parent.name.upper(), WHITE, .68)
    label(565, 32, 't = %.2f s' % r['t'])
    rgb = io.imread(folder / (str(r['frame']) + '.png'))
    h, w = rgb.shape[:2]
    frame[50:350, 10:710] = cv2.resize(rgb[h//4:3*h//4, w//6:5*w//6], (700, 300))
    label(16, 380, 'SUV  %.2f m/s    %s' % (npc['speed'], npc['mode']), RED)
    label(390, 380, 'EGO  %.2f m/s' % r['ego_speed'], BLUE)
    label(16, 409, 'Road offset  %+.2f m left' % r['ego_left'])
    label(390, 409, 'First step  %.2f m/s' % r['desired_speed'], MINT)
    for m in range(-10, 61, 10):
        x = 135 + 9*m
        cv2.line(frame, (x,445), (x,642), (42,59,75))
        label(x-10, 665, str(m), DIM, .42)
    cv2.line(frame, (24,544), (690,544), (62,78,94))
    inv = np.linalg.inv(r['pose'])
    def point(x, y):
        return int(round(135+x*9)), int(round(544-y*11))
    def local(p):
        return point(*(inv @ np.array(p))[:2, 3])
    for key, color in [('pose', BLUE), ('rendered_pose', RED)]:
        path = np.int32([local(a[key]) for a in rows[:k+1]])
        cv2.polylines(frame, [path], False, color, 2, cv2.LINE_AA)
        cv2.circle(frame, tuple(path[-1]), 7, color, -1, cv2.LINE_AA)
    plan = [point(0,0)] + [point(*a) for a in r['vehicle_plan']]
    cv2.polylines(frame, [np.int32(plan)], False, MINT, 2, cv2.LINE_AA)
    for p in plan[1:]:
        cv2.circle(frame, p, 4, MINT, -1, cv2.LINE_AA)
    label(25, 700, 'SUV history', RED)
    label(170, 700, 'Ego history', BLUE)
    label(310, 700, '6-point plan', MINT)
    label(510, 700, 'Forward (m) >', DIM)
    return frame


def export(root):
    with (root / 'compare.csv').open('w', newline='') as f:
        csvout = csv.writer(f)
        csvout.writerow(['mode', 'action', 'baseline', 't', 'delta_plan_forward_3s_m',
                         'delta_plan_left_3s_m', 'delta_desired_mps', 'delta_speed_mps',
                         'delta_ego_s_m', 'delta_ego_left_m'])
        for mode in ['log', 'policy']:
            for path in sorted((root / mode).glob('*/rollout.json')):
                folder = path.parent
                rows = json.loads(path.read_text())
                base = folder.parent / PAIRS.get(folder.name, 'unused')
                paired = folder.name in PAIRS and (base / 'rollout.json').is_file()
                if paired:
                    ref = json.loads((base / 'rollout.json').read_text())
                    assert [r['t'] for r in rows] == [r['t'] for r in ref]
                video = root / f'{mode}_{folder.name}.mp4'
                with io.get_writer(str(video), fps=2, codec='libx264', quality=8) as writer:
                    for k, row in enumerate(rows):
                        image = panel(folder, rows, k)
                        if paired:
                            image = np.hstack([panel(base, ref, k), image])
                            delta = np.array(row['vehicle_plan']) - ref[k]['vehicle_plan']
                            vals = [row[a]-ref[k][a] for a in ('desired_speed', 'ego_speed', 'ego_s', 'ego_left')]
                            csvout.writerow([mode, folder.name, base.name, *np.round([row['t'], *delta[-1], *vals], 5)])
                            if k < 2 and np.abs(delta).max() > .01:
                                print('Different starting predictions:', mode, folder.name, k)
                        if k == len(rows)-1:
                            io.imwrite(video.with_suffix('.jpg'), image, quality=94)
                        writer.append_data(image)
                cap = cv2.VideoCapture(str(video))
                assert sum(1 for _ in iter(lambda: cap.read()[0], False)) == len(rows)
                cap.release()
                print(video.name, 'decoded', len(rows), flush=True)


if __name__ == '__main__':
    export(Path(sys.argv[1]))
