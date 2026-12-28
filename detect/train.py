import os
from ultralytics import YOLO

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # file path

def main():
    model = YOLO(os.path.join(root, 'yolo26s.pt'))      # model YOLO26s
    data_path = os.path.join(root, 'datasets', 'nba', 'data.yaml')  # path to data

    model.train(data=data_path, epochs=50, imgsz=640, device='mps', project=os.path.join(root, 'runs'), name='train')   # train with parameters to match


if __name__ == '__main__':
    main()