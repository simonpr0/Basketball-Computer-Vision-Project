import cv2 as cv
import numpy as np
import os
from renders import draw_court, draw_frame
from fake_game import home_players, move_players

def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    video_path = os.path.join(root, 'basketball_game.mp4')
    cap = cv.VideoCapture(video_path)   # get the video into cv

    if not cap.isOpened():
        raise FileNotFoundError(f"Couldn't open video: {video_path}")

    fps = cap.get(cv.CAP_PROP_FPS)      # get video fps
    video_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))   # get video height
    video_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))     # get video width

    court = draw_court()       # draw court once
    radar_h = video_height      # set radar to = video_height
    radar_w = int(court.shape[1] * radar_h / court.shape[0])    

    fourcc = cv.VideoWriter_fourcc(*'mp4v')     # write out path
    outPath = os.path.join(root, 'output_basketball_game.mp4')

    out = cv.VideoWriter(outPath, fourcc, fps, (video_width + radar_w, video_height))
    
    t = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        players = move_players(home_players, t)
        holder = (t // 90) % 5
        p = players[holder]         # player who has it
        ball = (p['x'] + 0.4, p['y'] - 0.3)     # ball carried to the side of player

        radar = draw_frame(court, players, ball)        # draw with players and ball
        radar = cv.resize(radar, (radar_w, radar_h))    # resize so videos are the same

        combined = np.hstack([frame, radar])        # combine frame and real basketball video
        out.write(combined)
        cv.imshow('side by side', combined)

        t += 1
        if cv.waitKey(1) == ord('q'):      # press q to break
            break
    
    cap.release()
    out.release()
    cv.destroyAllWindows()  

if __name__ == '__main__':
    main()