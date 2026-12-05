"""
Calculator cu degete - OpenCV
==============================
Numara degetele ridicate ale unei maini (0-5) intr-o zona a camerei
si aduna valorile intr-o suma.

Instalare:   pip install opencv-python numpy
Rulare:      python calculator_degete.py

Taste:
  b      - recaptureaza fundalul (scoate mana din chenar inainte!)
  SPACE  - adauga numarul curent de degete la suma
  u      - anuleaza ultimul termen
  r      - reseteaza suma
  q/ESC  - iesire

Cum functioneaza (pipeline):
  1. Invata fundalul din chenar (medie ponderata pe ~30 de cadre).
  2. Diferenta cadru curent - fundal => masca binara a mainii.
  3. Cel mai mare contur = mana.
  4. Transformata de distanta => centrul palmei si raza ei (scara mainii).
  5. Infasuratoarea convexa + "convexity defects" => vaile dintre degete.
     O vale valida: unghi < 90 grade si suficient de adanca fata de raza palmei.
  6. degete = vai + 1. Pentru 0 vs 1 (zero vai) ne uitam daca exista un varf
     departe de centrul palmei.
  7. Stabilizare: valoarea cea mai frecventa din ultimele N cadre.
"""

import math
from collections import Counter, deque

import cv2
import numpy as np

# ---------------- Parametri reglabili ----------------
ROI = (350, 60, 620, 360)      # chenarul (x0, y0, x1, y1) in care tii mana
BG_FRAMES = 30                 # cadre pentru invatarea fundalului
DIFF_THRESHOLD = 25            # prag pentru diferenta fata de fundal
MIN_HAND_AREA = 3000           # contururi mai mici sunt ignorate (zgomot)
MAX_HAND_FRACTION = 0.9        # peste 90% din chenar => fundal invechit, nu mana
DEFECT_DEPTH_RATIO = 0.5       # adancimea minima a vaii, relativ la raza palmei
ONE_FINGER_RATIO = 1.9         # varf > 1.9 * raza palmei => un deget ridicat
SMOOTH_FRAMES = 15             # cadre pentru stabilizare


def hand_mask(gray_roi, background):
    """Masca binara a mainii prin scaderea fundalului."""
    diff = cv2.absdiff(background.astype("uint8"), gray_roi)
    _, mask = cv2.threshold(diff, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def count_fingers(mask):
    """
    Primeste masca binara si intoarce (degete, info) sau (None, None)
    daca nu e nicio mana. `info` contine date utile pentru desenare.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    hand = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(hand)
    if area < MIN_HAND_AREA:
        return None, None
    # Aproape tot chenarul e "mana" => fundalul nu mai corespunde (lumina s-a
    # schimbat, camera s-a miscat). Apasa 'b' pentru a-l reinvata.
    if area > MAX_HAND_FRACTION * mask.shape[0] * mask.shape[1]:
        return None, None

    # Centrul palmei = punctul cel mai departe de margine (transformata de distanta)
    solid = np.zeros_like(mask)
    cv2.drawContours(solid, [hand], -1, 255, cv2.FILLED)
    # Marginea chenarului conteaza ca fundal; fara niciun pixel 0,
    # distanceTransform intoarce ~3.4e38 si cv2.circle crapa.
    solid[0, :] = solid[-1, :] = 0
    solid[:, 0] = solid[:, -1] = 0
    dist = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    _, radius, _, center = cv2.minMaxLoc(dist)
    cx, cy = center

    # Vaile dintre degete
    valleys = []
    hull_idx = cv2.convexHull(hand, returnPoints=False)
    if hull_idx is not None and len(hull_idx) > 3:
        try:
            defects = cv2.convexityDefects(hand, hull_idx)
        except cv2.error:  # contur auto-intersectat, se intampla rar
            defects = None
        if defects is not None:
            for s, e, f, d in defects.reshape(-1, 4):
                start, end, far = hand[s][0], hand[e][0], hand[f][0]
                a = np.linalg.norm(end - start)
                b = np.linalg.norm(far - start)
                c = np.linalg.norm(end - far)
                if b * c == 0:
                    continue
                angle = math.acos(np.clip((b**2 + c**2 - a**2) / (2 * b * c), -1, 1))
                depth = d / 256.0
                # vale ingusta, adanca si nu sub incheietura
                if (angle < math.pi / 2 and depth > DEFECT_DEPTH_RATIO * radius
                        and far[1] < cy + radius):
                    valleys.append((tuple(start), tuple(end), tuple(far)))

    if valleys:
        fingers = min(len(valleys) + 1, 5)
    else:
        # 0 sau 1: exista un varf mult deasupra/langa palma?
        pts = hand[:, 0, :]
        upper = pts[pts[:, 1] < cy + 0.3 * radius]
        far_dist = np.max(np.hypot(upper[:, 0] - cx, upper[:, 1] - cy)) if len(upper) else 0
        fingers = 1 if far_dist > ONE_FINGER_RATIO * radius else 0

    info = {"contour": hand, "center": (cx, cy), "radius": radius, "valleys": valleys}
    return fingers, info


def draw_text(img, text, org, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Nu pot deschide camera.")

    x0, y0, x1, y1 = ROI
    background, bg_count = None, 0
    history = deque(maxlen=SMOOTH_FRAMES)
    terms = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # efect de oglinda, mai natural
        roi = frame[y0:y1, x0:x1]
        gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (7, 7), 0)

        stable = None
        if bg_count < BG_FRAMES:
            # Faza 1: invatam fundalul
            if background is None:
                background = gray.astype("float")
            cv2.accumulateWeighted(gray, background, 0.5)
            bg_count += 1
            draw_text(frame, f"Invat fundalul... {bg_count}/{BG_FRAMES} (tine mana afara)",
                      (10, 30), 0.6, (0, 255, 255))
        else:
            # Faza 2: detectie
            mask = hand_mask(gray, background)
            fingers, info = count_fingers(mask)
            if fingers is not None:
                history.append(fingers)
                cnt = info["contour"] + (x0, y0)
                cv2.drawContours(frame, [cnt], -1, (0, 255, 0), 2)
                cv2.drawContours(frame, [cv2.convexHull(cnt)], -1, (255, 0, 0), 1)
                c = (info["center"][0] + x0, info["center"][1] + y0)
                cv2.circle(frame, c, int(info["radius"]), (0, 200, 255), 1)
                for _, _, far in info["valleys"]:
                    cv2.circle(frame, (far[0] + x0, far[1] + y0), 6, (0, 0, 255), -1)
            else:
                history.clear()

            if history:
                stable = Counter(history).most_common(1)[0][0]
            cv2.imshow("Masca", mask)

        # Interfata
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
        if stable is not None:
            draw_text(frame, f"Degete: {stable}", (x0, y1 + 35), 1.0, (0, 255, 0))
        expr = " + ".join(map(str, terms)) if terms else "0"
        draw_text(frame, f"{expr} = {sum(terms)}", (10, frame.shape[0] - 50), 0.9, (0, 255, 255))
        draw_text(frame, "SPACE=adauga  u=undo  r=reset  b=fundal  q=iesire",
                  (10, frame.shape[0] - 15), 0.5)
        cv2.imshow("Calculator cu degete", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" ") and stable is not None:
            terms.append(stable)
        elif key == ord("u") and terms:
            terms.pop()
        elif key == ord("r"):
            terms.clear()
        elif key == ord("b"):
            background, bg_count = None, 0
            history.clear()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
