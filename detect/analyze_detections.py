import pandas as pd
import os

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_parquet(os.path.join(root, 'cache', 'detections.parquet'))

players_per_frame = df[df['class'] == 'Player'].groupby('frame').size().value_counts().sort_index()
balls_per_frame = df[df['class'] == 'Ball'].groupby('frame').size().value_counts().sort_index()

ball_conf = df[df['class'] == 'Ball']['conf'].describe()    # get balls confidence

def best_balls_per_frame(df):
    balls = df[df['class'] == 'Ball']                           # all the bawls
    best_balls = balls.loc[balls.groupby('frame')['conf'].idxmax()]     # we only like the best bawls
    return best_balls

print(f'players per frame: {players_per_frame}')
print(f'balls per frame: {balls_per_frame}')
print(f'ball confidence: {ball_conf}')

best = best_balls_per_frame(df)
print(f'Best balls kept: {len(best)}')
