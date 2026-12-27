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



if __name__ == '__main__':
    court = draw_court()
    cv.imshow('court', court)
    cv.waitKey(0)
    cv.destroyAllWindows()