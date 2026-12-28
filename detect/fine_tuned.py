import os
from ultralytics import YOLO

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = YOLO(os.path.join(root, 'runs', 'train', 'weights', 'best.pt'))

results = model.predict(os.path.join(root, 'basketball_game.mp4'),
                        save=True, stream=True, verbose=False,
                        project=os.path.join(root, 'runs'), name='fine_tuned')

ball_frames = 0
for i, result in enumerate(results):
    names = [model.names[int(c)] for c in result.boxes.cls]
    if 'Ball' in names:
        ball_frames += 1
    if i % 100 == 0:
        print(f'frame {i}')

print(f'Ball found in {ball_frames} of {i + 1} frames ({ball_frames / (i + 1):.0%})')
