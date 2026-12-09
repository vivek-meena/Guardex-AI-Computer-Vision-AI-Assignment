# Physical conveyor demo

A fixed-camera counter for the two recordings of black, hand-drawn circles on A4 paper. The total increases as a tracked circle passes the gold line from right to left. The right panel lists each visible object's speed. Small marks along the lower edge give an independent estimate of the paper speed. Both speeds use centimetres per second.

## Run a recording

Use Python 3.11–3.13. Put the original MP4 in the same directory as this README, or pass its full path. Install the dependencies and run the configuration that matches the recording.

```sh
python -m pip install -r requirements.txt
python paper_replay.py --source 1000093839.mp4 --config config/take_3839.json --out result3839 --video
python paper_replay.py --source 1000093840.mp4 --config config/take_3840.json --out result3840 --video
```

Each output directory contains the annotated MP4, one row per frame in `frames.csv`, and per-object speeds and crossing events in `objects.csv`. Add `--show` for a preview. The raw videos are separate inputs. The 3840 configuration rotates the portrait recording so both takes show the direction of travel to the left.

## What to check

| Recording | Final count | Belt speed available | What to look for |
| --- | --- | --- | --- |
| 3839 | 6 | 1,041 of 1,042 frames | The touching pair crosses around 5.7 s. The fifth circle crosses around 14.7 s. A circle on the second sheet crosses around 26.8 s. The speed settles to zero at the end. |
| 3840 | 6 | 469 of 533 frames | The touching pair crosses at about 3.1 s. The second sheet covers the tracked edge from about 15.6 s to the end. The sixth circle still crosses at about 16.6 s. |

The first frame initializes the motion estimate. An empty speed entry means the current evidence was insufficient. Zero means that measured motion is below the stop threshold.

## How measurements work

The configuration maps the A4 rectangle to a 29.7 by 21 cm plane and fixes the counting line to the table. Occluded paper corners were estimated from corresponding marks in other frames. The code compensates for small camera translations using stationary features to the left. Dark regions surrounded by paper give the object centres. The two touching circles produce separate distance-transform peaks. Matching successive centres preserves IDs and the direction check counts each track once. For the paper, optical flow follows the small marks near its lower edge. Correspondences must agree in both directions and land on a visible mark in the next frame.

The speeds are estimates based on the A4 dimensions and the video timestamps. These recordings do not include an independent speed sensor. Circles drawn on the same sheet normally travel at the same speed. The second sheet provides a separate moving object, and in take 3840 it also covers the lower belt marks.

## Camera input

The same processing loop accepts a numeric webcam index and can display a live preview, for example `--source 0 --show`. The supplied configurations are specific to the recorded camera views. For another fixed camera, measure the paper on the same plane, update the four A4 corner coordinates in the working 768 by 432 landscape image (top left, top right, bottom right, bottom left), and adjust the dot strip, object region and circle diameter. Arrange the counting direction to the left. The two included runs were checked using the recorded files.
# Guardex-AI-Computer-Vision-AI-Assignment
