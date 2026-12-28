import os
import pandas as pd
import cv2 as cv

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tracks_df = pd.read_parquet(os.path.join(root, 'cache', 'tracks.parquet'))

by_frame = dict(list(tracks_df.groupby('frame')))

video_path = os.path.join(root, 'basketball_game.mp4')
cap = cv.VideoCapture(video_path)   # get the video into cv

if not cap.isOpened():
    raise FileNotFoundError(f"Couldn't open video: {video_path}")

fps = cap.get(cv.CAP_PROP_FPS)      # get video fps
video_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))   # get video height
video_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))     # get video width

fourcc = cv.VideoWriter_fourcc(*'mp4v')     # write out path
outPath = os.path.join(root, 'output_tracks.mp4')

out = cv.VideoWriter(outPath, fourcc, fps, (video_width, video_height))

t = 0
colors = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (0, 128, 255), (255, 0, 128), (128, 255, 0), (255, 255, 255),
    ]

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    if t in by_frame:
        for row in by_frame[t].itertuples():        # go frame by frame
            x1, y1, x2, y2 = int(row.x1), int(row.y1), int(row.x2), int(row.y2)     # get x position in int
            color = colors[row.id % len(colors)]
            cv.rectangle(frame, (x1, y1), (x2, y2), color, 2)     # rectangle around player
            cv.putText(frame, str(row.id), (x1, y1 - 5), cv.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv.LINE_AA)      # player id above their box

    out.write(frame)
    cv.imshow('side by side', frame)

    t += 1
    if cv.waitKey(1) == ord('q'):      # press q to break
        break
    
cap.release()
out.release()
cv.destroyAllWindows() 