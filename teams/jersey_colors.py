import os
import pandas as pd
import cv2 as cv
import numpy as np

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

            lab = cv.cvtColor(crop, cv.COLOR_BGR2LAB)
            L, A, B = np.median(lab.reshape(-1, 3), axis=0)
            rows.append({'idx': row.Index, 'L': L, 'A': A, 'B': B})
        
    t += 1

cap.release()

colors = pd.DataFrame(rows).set_index('idx')
df = df.join(colors)
df.to_parquet(os.path.join(root, 'cache', 'detections_color.parquet'))

print(df.shape)
print(df[['L', 'A', 'B']].describe())

