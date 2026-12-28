import pandas as pd
import os 

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_parquet(os.path.join(root, 'cache', 'detections.parquet'))

for frame_idx, frame_df in df.groupby('frame'):
    boxes = frame_df[['x1', 'y1', 'x2', 'y2']].values.tolist()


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

if __name__ == '__main__':
    print(iou((0, 0, 10, 10), (0, 0, 10, 10)))      # expected 1.0    same box
    print(iou((0, 0, 10, 10), (20, 0, 30, 10)))     # expected 0.0    side by side, not touching
    print(iou((0, 0, 10, 10), (5, 0, 15, 10)))      # expected 0.333  half overlap
    print(iou((0, 0, 10, 10), (20, 20, 30, 30)))    # expected 0.0    apart diagonally