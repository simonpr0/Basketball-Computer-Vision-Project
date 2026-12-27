import cv2 as cv
import numpy as np
import math

scale = 30  # pixels to meters
margin = 1.5    # space around the court
court_len = 28.65   # meters
court_width = 15.24
paint_width = 4.88
paint_len = 5.79

def m_to_px(x, y): 
    return (int((margin + x) * scale), int((margin + y) * scale))

def draw_court():
    width = int((court_len + 2 * margin) * scale)     # converting to pixels
    height  = int((court_width + 2 * margin) * scale)

    canvas = np.full((height, width, 3), (110, 160, 210), dtype=np.uint8)    # create blank canvas

    # Rectangle: image, top_left, bottom_right, color (BGR), thickness (-1 fills it)
    cv.rectangle(canvas, m_to_px(0, 0), m_to_px(court_len, court_width), (255, 255, 255), 2, cv.LINE_AA)

    # half court line
    cv.line(canvas, m_to_px(court_len / 2, 0), m_to_px(court_len / 2, court_width), (255, 255, 255), 4)
    # center circle
    cv.circle(canvas, m_to_px(court_len / 2, court_width / 2), int(1.83 * scale), (255, 255, 255), 4)

    # paint
    cv.rectangle(canvas, m_to_px(0, court_width / 2 - paint_width / 2), m_to_px(paint_len, court_width / 2 + paint_width / 2), (255, 255, 255), 4) # left
    cv.rectangle(canvas, m_to_px(court_len, court_width / 2 - paint_width / 2), m_to_px(court_len - paint_len, court_width / 2 + paint_width / 2), (255, 255, 255), 4) # right
    # free throw circles
    cv.circle(canvas, m_to_px(paint_len, court_width / 2), int(1.83 * scale), (255, 255, 255), 4)   # left
    cv.circle(canvas, m_to_px(court_len - paint_len, court_width / 2), int(1.83 * scale), (255, 255, 255), 4)   # right
    # basket
    cv.circle(canvas, m_to_px(1.6, court_width / 2), int(.23 * scale), (0, 100, 255), 2)    # left
    cv.circle(canvas, m_to_px(court_len - 1.6, court_width / 2), int(.23 * scale), (0, 100, 255), 2)    # right
    #backboard
    cv.line(canvas, m_to_px(1.22, court_width / 2 - .915), m_to_px(1.22, court_width / 2 + .915), (255, 255, 255), 4)   # left 
    cv.line(canvas, m_to_px(court_len - 1.22, court_width / 2 - .915), m_to_px(court_len - 1.22, court_width / 2 + .915), (255, 255, 255), 4)   # right

    # 3 point line
    dy = court_width / 2 - 0.91
    three_radius = 7.24
    angle = math.degrees(math.asin(dy / three_radius))
    meet_x = 1.6 + three_radius * math.cos(math.radians(angle))

    cv.line(canvas, m_to_px(0, 0.91), m_to_px(meet_x, 0.91), (255, 255, 255), 4)    # top left straight line
    cv.line(canvas, m_to_px(0, court_width - 0.91), m_to_px(meet_x, court_width - 0.91), (255, 255, 255), 4)    # bottom left stragiht line
    cv.line(canvas, m_to_px(court_len - meet_x, 0.91), m_to_px(court_len, 0.91), (255, 255, 255), 4)    # top right straight line
    cv.line(canvas, m_to_px(court_len - meet_x, court_width - 0.91), m_to_px(court_len, court_width - 0.91), (255, 255, 255), 4)    # bottom right straight line
    cv.ellipse(canvas, m_to_px(1.6, court_width / 2), (int(three_radius * scale), int(three_radius * scale)), 0, -angle, angle, (255, 255, 255), 4, cv.LINE_AA)   # left 3p half circle
    cv.ellipse(canvas, m_to_px(court_len - 1.6, court_width / 2), (int(three_radius * scale), int(three_radius * scale)), 0, 180-angle, 180+angle, (255, 255, 255), 4, cv.LINE_AA) # right 3p half circle

    return canvas

def draw_frame(court, players, ball):
    frame = court.copy()

    player_radius = int(0.45 * scale)
    font = cv.FONT_HERSHEY_COMPLEX
    font_scale = 0.5
    thickness = 1
    
    for player in players:
        center = m_to_px(player['x'], player['y'])
        cv.circle(frame, center, player_radius, player['color'], -1, cv.LINE_AA)  # player dot
        cv.circle(frame, center, player_radius, (255, 255, 255), 2)   # white outline for player dot

        center_x, center_y = center  # center of the player circle

        letter = player['role']
        (text_width, text_height), baseline = cv.getTextSize(letter, font, font_scale, thickness)   # getting text size

        text_x = center_x - text_width // 2
        text_y = center_y + text_height // 2

        cv.putText(frame, letter, (text_x, text_y), font, font_scale, (255, 255, 255), thickness, cv.LINE_AA)   # printing letter
    
    cv.circle(frame, m_to_px(ball[0], ball[1]), int(0.25 * scale), (0, 140, 255), -1, cv.LINE_AA)   # ball

    return frame


if __name__ == '__main__':
    court = draw_court()

    blue = (200, 60, 30)     # BGR
    red = (40, 40, 200)

    players = [
        # offense (blue), attacking the right basket
        {'x': 20.0, 'y': 7.6,  'color': blue, 'role': 'G'},
        {'x': 22.0, 'y': 2.5,  'color': blue, 'role': 'G'},
        {'x': 24.0, 'y': 12.5, 'color': blue, 'role': 'F'},
        {'x': 25.5, 'y': 1.5,  'color': blue, 'role': 'F'},
        {'x': 26.0, 'y': 9.0,  'color': blue, 'role': 'C'},
        # defense (red), each about 1 m closer to the basket
        {'x': 21.0, 'y': 7.6,  'color': red, 'role': 'G'},
        {'x': 23.0, 'y': 3.0,  'color': red, 'role': 'G'},
        {'x': 25.0, 'y': 11.8, 'color': red, 'role': 'F'},
        {'x': 26.3, 'y': 2.2,  'color': red, 'role': 'F'},
        {'x': 26.8, 'y': 8.4,  'color': red, 'role': 'C'},
    ]
    ball = (20.3, 7.2)

    frame = draw_frame(court, players, ball)

    cv.imshow('radar', frame)
    cv.waitKey(0)
    cv.destroyAllWindows()