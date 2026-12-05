# Finger-counting calculator

Add numbers by holding up fingers in front of a webcam. The interface shows the hand contour, estimated palm center, detected finger count and running sum.

## Run locally

Use Python 3.12 or later and a webcam.

~~~sh
python -m pip install numpy opencv-python
python calculator_degete.py
~~~

Keep the green rectangle empty for the first 30 frames while the program learns the background. Place one hand inside it, spread your fingers and press Space to add the displayed count. Showing three fingers and then two produces 3 + 2 = 5.

| Key | Action |
|---|---|
| Space | Add the current count |
| U | Undo the last addition |
| R | Clear the sum |
| B | Relearn the background with the rectangle empty |
| Q or Esc | Quit |

## How it works

The program subtracts a learned grayscale background and applies morphological opening and closing to isolate the hand. A distance transform estimates the palm center and radius. Convexity defects identify the gaps between extended fingers. When there are no qualifying gaps, the distance from the palm to the farthest upper contour point distinguishes one finger from a fist.

A majority vote over the last 15 valid frames stabilizes the count. The mask window shows how lighting and movement affect segmentation. Recalibrate with B if the camera moves.
