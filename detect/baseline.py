import os
from ultralytics import YOLO

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = YOLO(os.path.join(root, 'yolo26s.pt'))

results = model.predict(os.path.join(root, 'basketball_game.mp4'),
                        save=True, stream=True, verbose=False,
                        project=os.path.join(root, 'runs'), name='baseline')

for i, result in enumerate(results):
    if i % 100 == 0:
        print(f'frame {i}')