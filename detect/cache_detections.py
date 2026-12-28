import pandas as pd
import os 
from ultralytics import YOLO

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    model = YOLO(os.path.join(root, 'runs', 'train', 'weights', 'best.pt'))

    results = model.predict(os.path.join(root, 'basketball_game.mp4'),
                            stream=True, verbose=False)

    rows = []
    for frame_idx, result in enumerate(results):    # loop over frames
        for box in result.boxes:                    # loop over detections
            x1, y1, x2, y2 = box.xyxy[0].tolist()   # 4 corners as numbers
            rows.append({                           # appending to make table of locations 
                        'frame': frame_idx, 
                        'class': model.names[int(box.cls[0])], 
                        'conf': float(box.conf[0]), 
                        'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2
                        })
        if frame_idx % 500 == 0:
            print(f'frame: {frame_idx}')

    os.makedirs(os.path.join(root, 'cache'), exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(root, 'cache', 'detections.parquet'))

    print(df.shape)
    print(df['class'].value_counts())

if __name__ == '__main__':
    main()
