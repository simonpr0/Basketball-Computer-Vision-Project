import os
import pandas as pd
from sklearn.cluster import KMeans

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    tracks_df = pd.read_parquet(os.path.join(root, 'cache', 'tracks.parquet'))  # read parquet file
    players = tracks_df[tracks_df['class'] == 'Player'].copy()      # get rows where class = player

    km = KMeans(n_clusters=2, n_init=10, random_state=0)        # k_means to find the average color
    players['team'] = km.fit_predict(players[['L', 'A', 'B']])      # fit and add to the players
    print(km.cluster_centers_)

    players.to_parquet(os.path.join(root, 'cache', 'players_teams.parquet'))    # save to parquet file

    counts = players.groupby(['frame', 'team']).size().unstack(fill_value=0)     # get counts for comparison
    print(counts.value_counts().head(10))


if __name__ == '__main__':
    main()