import os
import pandas as pd
import cv2 as cv
import numpy as np
from sklearn.cluster import KMeans

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_parquet(os.path.join(root, 'cache', 'detections.parquet'))

df = df[df['class'].isin(['Player', 'Ref'])]

by_frame = dict(list(df.groupby('frame')))

video_path = os.path.join(root, 'basketball_game.mp4')
cap = cv.VideoCapture(video_path)   # get the video into cv

if not cap.isOpened():
    raise FileNotFoundError(f"Couldn't open video: {video_path}")

t = 0
rows = []

def learn_floor_colors(video_path, by_frame):
    cap = cv.VideoCapture(video_path)
    rng = np.random.default_rng(0)
    samples = []
    t = 0

    while cap.grab():
        if t % 60 == 0 and t in by_frame:         # one frame per second
            _, frame = cap.retrieve()
            mask = np.zeros(frame.shape[:2], dtype=bool)

            for r in by_frame[t].itertuples():    # strips beside the feet
                w, h = r.x2 - r.x1, r.y2 - r.y1
                mask[int(r.y1 + 0.85 * h):int(r.y2),
                     max(0, int(r.x1 - 0.5 * w)):int(r.x2 + 0.5 * w)] = True
                
            for r in by_frame[t].itertuples():    # but not the people
                mask[max(0, int(r.y1)):int(r.y2), max(0, int(r.x1)):int(r.x2)] = False

            pixels = cv.cvtColor(frame, cv.COLOR_BGR2LAB)[mask]

            if len(pixels) > 0:
                n = min(1000, len(pixels))
                samples.append(pixels[rng.choice(len(pixels), n, replace=False)])
        t += 1
    cap.release()

    samples = np.vstack(samples).astype(float)
    km = KMeans(n_clusters=4, n_init=5, random_state=0).fit(samples)
    share = np.bincount(km.labels_) / len(samples)

    return km.cluster_centers_[share >= 0.10]     # skip rare colors like lines

def remove_floor(pixels, floor_colors):
    diff = (pixels[:, None] - floor_colors[None]) * np.array([0.3, 1, 1])
    distance = np.sqrt((diff ** 2).sum(axis=2)).min(axis=1)
    jersey = pixels[distance > 25]

    return jersey if len(jersey) >= 0.1 * len(pixels) else pixels

floor_colors = learn_floor_colors(video_path, by_frame)


while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    if t in by_frame:           
        for row in by_frame[t].itertuples():        # go frame by frame
            x1, y1, x2, y2 = int(row.x1), int(row.y1), int(row.x2), int(row.y2)     # get x position in int
            width = x2 - x1
            height = y2 - y1

            left = int(x1 + 0.25 * width)
            right = int(x1 + 0.75 * width)
            top = int(y1 + 0.2 * height)
            bottom = int(y1 + 0.55 * height)

            crop = frame[top:bottom, left:right]
            
            if crop.size == 0:
                continue

            pixels = cv.cvtColor(crop, cv.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
            L, A, B = np.median(remove_floor(pixels, floor_colors), axis=0)
            rows.append({'idx': row.Index, 'L': L, 'A': A, 'B': B})
        
    t += 1


cap.release()

colors = pd.DataFrame(rows).set_index('idx')
df = df.join(colors)
df.to_parquet(os.path.join(root, 'cache', 'detections_color.parquet'))

print(df.shape)
print(df[['L', 'A', 'B']].describe())

