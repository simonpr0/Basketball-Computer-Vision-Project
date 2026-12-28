import math
import cv2 as cv
from renders import draw_court, draw_frame

blue = (200, 60, 30)
red = (40, 40, 200)

home_players = [
    {'x': 20.0, 'y': 7.6,  'color': blue, 'role': 'G'},
        {'x': 22.0, 'y': 2.5,  'color': blue, 'role': 'G'},
        {'x': 24.0, 'y': 12.5, 'color': blue, 'role': 'F'},
        {'x': 25.5, 'y': 1.5,  'color': blue, 'role': 'F'},
        {'x': 26.0, 'y': 9.0,  'color': blue, 'role': 'C'},
    {'x': 21.0, 'y': 7.6,  'color': red, 'role': 'G'},
        {'x': 23.0, 'y': 3.0,  'color': red, 'role': 'G'},
        {'x': 25.0, 'y': 11.8, 'color': red, 'role': 'F'},
        {'x': 26.3, 'y': 2.2,  'color': red, 'role': 'F'},
        {'x': 26.8, 'y': 8.4,  'color': red, 'role': 'C'},   
        ]


def move_players(home_players, t):
    moved = []
    
    for i, player in enumerate(home_players):
        amplitude = 1.2     # how far the player wanders
        speed = 0.05        # speed player moves
        phase = i           # different for each player

        dx = amplitude * math.sin(t * speed + phase)    # continuous motion
        dy = amplitude * math.cos(t * speed + phase)

        new_player = dict(player)
        new_player['x'] = player['x'] + dx      # moving the player 
        new_player['y'] = player['y'] + dy
        moved.append(new_player)

    return moved

def main(): 
    court = draw_court()    # make the court once
    for t in range(600):    # loop 600 frames ~ 20 seconds
        players = move_players(home_players, t)     # call the move_players function

        holder = (t // 90) % 5      # which offences player has it
        p = players[holder]         # player who has it
        ball = (p['x'] + 0.4, p['y'] - 0.3)     # ball carried to the side of player

        frame = draw_frame(court, players, ball)       # draw the court with the players and ball in the loop
        cv.imshow('radar', frame)
        if cv.waitKey(33) == ord('q'):      # 33 fps, press q to break
            break
    cv.destroyAllWindows()


if __name__ == '__main__':
    main()