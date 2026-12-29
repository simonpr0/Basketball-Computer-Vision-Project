import pandas as pd
import os 
import numpy as np

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

iou_threshold = 0.3
max_age = 30
track_classes = ['Player', 'Ref']

high_conf = 0.6
new_track_conf = 0.7

color_weight = 0.01

def iou(box_a, box_b):      # intesection over union
    # each box is (x1, y1, x2, y2)
    x1a, y1a, x2a, y2a = box_a
    x1b, y1b, x2b, y2b = box_b
    
    left_edge_x = max(x1a, x1b)
    right_edge_x = min(x2a, x2b)

    top_edge_y = max(y1a, y1b)
    bottom_edge_y = min(y2a, y2b)

    height_overlap = max(0, (bottom_edge_y - top_edge_y))
    width_overlap = max(0, (right_edge_x - left_edge_x))

    overlap_area =  width_overlap * height_overlap

    width_a = x2a - x1a
    height_a = y2a - y1a
    area_a = width_a * height_a

    width_b = x2b - x1b
    height_b = y2b - y1b
    area_b = width_b * height_b

    union = area_a + area_b - overlap_area
    overlap_ratio = overlap_area / union

    return overlap_ratio

def match_detections(tracks, detections):
    candidates = []
    for t_pos, track in enumerate(tracks):
        for d_pos, detection in enumerate(detections):
            if detection['class'] != track['class']:
                continue
            detection_box = detection['box']
            track_box = track['pred']
            score = (iou(detection_box, track_box))
            if score >= iou_threshold:
                distance = np.linalg.norm(detection['color'] - track['color'])
                score = score - color_weight * distance
                candidates.append((score, t_pos, d_pos))    # candidates

    candidates.sort(reverse=True)

    used_tracks = set()
    used_dets = set()
    matches = []

    for score, t_pos, d_pos in candidates:
        if t_pos not in used_tracks and d_pos not in used_dets:
            matches.append((t_pos, d_pos))
            used_tracks.add(t_pos)
            used_dets.add(d_pos)
    
    unmatched_tracks = set(range(len(tracks))) - used_tracks
    unmatched_dets = set(range(len(detections))) - used_dets
    
    return matches, unmatched_tracks, unmatched_dets

def center_box(box):        # helper function for finding center of a box
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def update_track(track, box, frame_idx, color):
    old_cx, old_cy = center_box(track['box'])       # use helper for old box
    new_cx, new_cy = center_box(box)                # for new box

    gap  = frame_idx - track['last_seen']       # number of frames that has passed

    old_vx, old_vy = track['velocity']      # unpack old velocities
    new_vx = (new_cx - old_cx) / gap        # speed of x
    new_vy = (new_cy - old_cy) / gap        # speed of y

    vx = 0.8 * old_vx + 0.2 * new_vx    # blended velocity
    vy = 0.8 * old_vy + 0.2 * new_vy

    track['velocity'] = (vx, vy)
    track['box'] = box
    track['last_seen'] = frame_idx

    track['color'] = 0.95 * track['color'] + 0.05 * color

def test_matching():
    tracks = [
    {'id': 0, 'class': 'Player', 'box': (0, 0, 10, 10),   'last_seen': 0},
    {'id': 1, 'class': 'Player', 'box': (50, 50, 60, 60), 'last_seen': 0},
]
    detections = [
        {'class': 'Player', 'box': (51, 50, 61, 60)},     # should match track 1
        {'class': 'Player', 'box': (1, 0, 11, 10)},       # should match track 0
        {'class': 'Player', 'box': (200, 200, 210, 210)}, # far away: unmatched
    ]
    print(match_detections(tracks, detections))

def main():
    df = pd.read_parquet(os.path.join(root, 'cache', 'detections_color.parquet'))
    df = df[df['class'].isin(track_classes)]
    tracks = []
    next_id = 0
    rows = []

    for frame_idx, frame_df in df.groupby('frame'):
        classes = frame_df['class'].tolist()            # get class
        boxes = frame_df[['x1', 'y1', 'x2', 'y2']].values.tolist()  # get box
        k = frame_df[['L', 'A', 'B']].values.tolist()       # get colors

        detections = [{'class': c, 'box': b, 'conf': conf, 'color': np.array(color)} 
                      for c, b, conf, color in 
                      zip(classes, boxes, frame_df['conf'].tolist(), k)]      # combine detections into list of dicts
        
        high_detections = [d for d in detections if d['conf'] >= high_conf]
        low_detections = [d for d in detections if d['conf'] < high_conf]

        for track in tracks:
            gap = frame_idx - track['last_seen']

            vx, vy = track['velocity']
            x1, y1, x2, y2 = track['box']
            track['pred'] = (x1 + vx * gap, y1 + vy * gap, x2 + vx * gap, y2 + vy * gap)


        matches, unmatched_tracks, unmatched_dets = match_detections(tracks, high_detections)   # match to high confidence detections
        leftover = [tracks[i] for  i in unmatched_tracks]               # get leftover frames
        matches_low, _, _ = match_detections(leftover, low_detections)      # match to low confidence detections

        for t_pos, d_pos in matches:                                # round 1 matches
            update_track(tracks[t_pos], high_detections[d_pos]['box'], frame_idx, high_detections[d_pos]['color'])
        
        for t_pos, d_pos in matches_low:
            update_track(leftover[t_pos], low_detections[d_pos]['box'], frame_idx, low_detections[d_pos]['color'])
        
        for det in unmatched_dets:
            if high_detections[det]['conf'] < new_track_conf:
                continue
            tracks.append({'id': next_id, 'class': high_detections[det]['class'], 'box': high_detections[det]['box'], 
                           'last_seen': frame_idx, 'velocity': (0, 0), 'pred': high_detections[det]['box'], 
                           'color': high_detections[det]['color']}) 
            next_id += 1

        
        tracks = [t for t in tracks if frame_idx - t['last_seen'] <= max_age]

        for track in tracks:
            if track['last_seen'] == frame_idx:
                x1, y1, x2, y2 = track['box']
                L, A, B = track['color']
                rows.append({
                    'frame': frame_idx, 'id': track['id'], 'class': track['class'],
                              'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                                'L': L, 'A': A, 'B': B
                                })
    
        if frame_idx % 500 == 0:
            print(f'frame {frame_idx}: {len(tracks)} tracks')

    tracks_df = pd.DataFrame(rows)
    tracks_df.to_parquet(os.path.join(root, 'cache', 'tracks.parquet'))

    frames_per_id = tracks_df.groupby('id').size()
    print(f'total IDs: {next_id}')
    print(f'stable IDs: {(frames_per_id > 60).sum()}')

if __name__ == '__main__':
    # test_matching()
    main()