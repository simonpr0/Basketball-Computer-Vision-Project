# Basketball Computer Vision

Turns basketball game video into a live top-down 2D radar of the court: one dot per player in team color, a role letter on each, and the ball.

Built from scratch: libraries and public datasets are used, but the pipeline code is written by hand.

## Pipeline

detect → track → teams → court → roles → render

| Folder | Stage |
|---|---|
| `detect/` | Player, referee, ball and hoop detection |
| `track/` | Multi-object tracker (IoU, Hungarian matching, Kalman filter) |
| `teams/` | Team assignment from jersey color |
| `court/` | Court keypoints and homography (pixels → meters) |
| `roles/` | Guard / forward / center inference |
| `render/` | 2D court radar drawing |
| `demos/` | OpenCV learning demos |

## Setup

```bash
python -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

Videos and model weights are not committed. Put a game clip in the project folder as `basketball_game.mp4`.

Problems encountered:

After training the YOLO model, it would detect two or more basketballs in a single frame for around half of all frames. Obviously there can't be more than one ball in play, so a lot of cleaning needs to be done to ensure accurate detection of the game ball.

The model is bad at keeping player identification when they overlap. The assigned player ids switch and get lost when the players are jumbled together.
