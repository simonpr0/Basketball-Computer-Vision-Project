import cv2 as cv
import numpy as np

scale = 30  # pixels to meters
margin = 1.5    # space around the court
court_len = 28.65   # meters
court_width = 15.24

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

    return canvas



if __name__ == '__main__':
    court = draw_court()
    cv.imshow('court', court)
    cv.waitKey(0)
    cv.destroyAllWindows()