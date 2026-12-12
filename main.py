import cv2
import numpy as np
import matplotlib.pyplot as plt

# Settings for the synthetic test image
IMAGE_PATH = "Table2.png"
TARGET_GROUP = "Stripe"  # "Solid", "Stripe" or "Black Ball"
MAX_CUT_ANGLE = 75.0
CLEARANCE = 2.0  # additional safety margin in pixels

# Load image and calculate image channels
image = cv2.imread(IMAGE_PATH)
if image is None:
    raise FileNotFoundError(f"Cannot load {IMAGE_PATH}")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
hue, saturation, value = cv2.split(hsv)
white_mask = cv2.inRange(hsv, (0, 0, 150), (179, 60, 255))
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blurred, 50, 150)
height, width = gray.shape

# Detect and classify balls
circles = cv2.HoughCircles(
    blurred, cv2.HOUGH_GRADIENT, dp=1, minDist=45,
    param1=60, param2=15, minRadius=18, maxRadius=30
)
balls = []
detected = image_rgb.copy()
counts = dict.fromkeys(["Solid", "Stripe", "Cue Ball", "Black Ball"], 0)
if circles is not None:
    for x, y, r in np.round(circles[0]).astype(int):
        if not (140 < x < 1530 and 130 < y < 800):
            continue
        ball_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(ball_mask, (x, y), r, 255, -1)
        total_pixels = cv2.countNonZero(ball_mask)
        white_ratio = 100 * cv2.countNonZero(
            cv2.bitwise_and(white_mask, ball_mask)) / total_pixels
        dark_ratio = 100 * np.count_nonzero(
            (value < 70) & (ball_mask > 0)) / total_pixels
        if white_ratio >= 80:
            ball_type = "Cue Ball"
        elif dark_ratio >= 70:
            ball_type = "Black Ball"
        elif white_ratio >= 25:
            ball_type = "Stripe"
        else:
            ball_type = "Solid"
        counts[ball_type] += 1
        balls.append({"center": np.array([x, y], dtype=float),
                      "radius": int(r), "type": ball_type})
        cv2.circle(detected, (x, y), r, (0, 255, 0), 2)
        cv2.circle(detected, (x, y), 3, (255, 0, 0), -1)
        cv2.putText(detected, ball_type, (x+r+5, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        print(f"Ball {len(balls)}: {ball_type}, ({x}, {y}), "
              f"r={r}, white={white_ratio:.1f}%, dark={dark_ratio:.1f}%")

# Detect larger circles near the six expected pocket regions
pocket_blur = cv2.GaussianBlur(gray, (9, 9), 0)
pocket_circles = cv2.HoughCircles(
    pocket_blur, cv2.HOUGH_GRADIENT, dp=1, minDist=100,
    param1=60, param2=18, minRadius=30, maxRadius=55
)
# Relative search anchors, not fixed pocket coordinates
anchors = [(0.06, 0.09), (0.50, 0.09), (0.94, 0.09),
           (0.06, 0.90), (0.50, 0.90), (0.94, 0.90)]
pockets = []
if pocket_circles is not None:
    candidates = np.round(pocket_circles[0]).astype(int)
    for i, (ax, ay) in enumerate(anchors, 1):
        nearby = [c for c in candidates
                  if abs(c[0]/width-ax) < 0.08
                  and abs(c[1]/height-ay) < 0.08]
        if not nearby:
            continue
        x, y, r = min(nearby, key=lambda c: np.hypot(
            c[0]/width-ax, c[1]/height-ay))
        pockets.append({"center": np.array([x, y], dtype=float),
                        "radius": int(r), "id": i})


def point_to_segment(point, start, end):
    """Return the minimum distance from a point to a line segment."""
    direction = end - start
    length_squared = np.dot(direction, direction)
    if length_squared == 0:
        return np.linalg.norm(point - start)
    t = np.clip(np.dot(point-start, direction)/length_squared, 0, 1)
    closest = start + t * direction
    return np.linalg.norm(point - closest)


def path_is_clear(start, end, moving_radius, obstacles):
    """Check whether a moving ball clears all stationary balls."""
    for obstacle in obstacles:
        distance = point_to_segment(obstacle["center"], start, end)
        if distance < moving_radius + obstacle["radius"] + CLEARANCE:
            return False
    return True


# Evaluate every target-ball / pocket combination
shots = []
cue_balls = [b for b in balls if b["type"] == "Cue Ball"]
targets = [b for b in balls if b["type"] == TARGET_GROUP]
if TARGET_GROUP not in ("Solid", "Stripe", "Black Ball"):
    raise ValueError("Invalid TARGET_GROUP")
if len(cue_balls) == 1 and len(pockets) == 6:
    cue = cue_balls[0]
    C = cue["center"]
    rc = cue["radius"]
    # Approximate table bounds inferred from the pocket centers
    left, top = np.min([p["center"] for p in pockets], axis=0)
    right, bottom = np.max([p["center"] for p in pockets], axis=0)
    for target in targets:
        B = target["center"]
        rb = target["radius"]
        obstacles = [b for b in balls if b is not cue and b is not target]
        for pocket in pockets:
            P = pocket["center"]
            object_distance = np.linalg.norm(P-B)
            if object_distance < 1e-9:
                continue
            u = (P-B)/object_distance
            G = B - (rc+rb)*u
            if not (left+rc <= G[0] <= right-rc and
                    top+rc <= G[1] <= bottom-rc):
                continue
            cue_distance = np.linalg.norm(G-C)
            if cue_distance < 1e-9:
                continue
            v = (G-C)/cue_distance
            cut_angle = np.degrees(np.arccos(np.clip(np.dot(v,u), -1, 1)))
            if cut_angle > MAX_CUT_ANGLE:
                continue
            if not path_is_clear(C, G, rc, obstacles):
                continue
            if not path_is_clear(B, P, rb, obstacles):
                continue
            angle = np.degrees(np.arctan2(-v[1], v[0])) % 360
            # Lower score favors shorter paths and smaller cut angles
            score = (cue_distance + object_distance)/np.hypot(width,height)
            score += cut_angle/90
            shots.append({"target": target, "pocket": pocket, "ghost": G,
                          "angle": angle, "cut": cut_angle, "score": score})

best = min(shots, key=lambda s: s["score"]) if shots else None
print("\nBALL CLASSIFICATION", counts)
print("Detected balls:", len(balls))
print("Detected pockets:", len(pockets))
for p in pockets:
    print(f"Pocket {p['id']}: {p['center']}, r={p['radius']}")
print("Feasible direct shots:", len(shots))

# Visualize the suggested shot
shot_image = image_rgb.copy()
for p in pockets:
    x, y = np.round(p["center"]).astype(int)
    cv2.circle(shot_image, (x,y), p["radius"], (0,255,255), 3)
    cv2.putText(shot_image, f"P{p['id']}", (x+10,y+50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
if best is not None:
    C = cue_balls[0]["center"]
    B = best["target"]["center"]
    P = best["pocket"]["center"]
    G = best["ghost"]
    def pixel(p):
        return tuple(np.round(p).astype(int))
    cv2.arrowedLine(shot_image, pixel(C), pixel(G), (255,255,255), 3, tipLength=0.07)
    cv2.arrowedLine(shot_image, pixel(B), pixel(P), (255,220,0), 3, tipLength=0.07)
    cv2.circle(shot_image, pixel(G), cue_balls[0]["radius"], (0,255,255), 2)
    cv2.circle(shot_image, pixel(B), best["target"]["radius"]+5, (0,255,0), 3)
    print(f"Best shot: {TARGET_GROUP} at {B}, pocket {best['pocket']['id']}")
    print(f"Ghost ball: {G}, aim angle: {best['angle']:.1f} deg")
    print(f"Cut angle: {best['cut']:.1f} deg, score: {best['score']:.3f}")
    shot_title = (f"Best {TARGET_GROUP} shot | P{best['pocket']['id']} | "
                  f"Aim: {best['angle']:.1f} deg | Cut: {best['cut']:.1f} deg")
else:
    shot_title = "No feasible shot (check balls, pockets or target group)"
    print(shot_title)

# Display original processing stages and results
fig, ax = plt.subplots(3, 2, figsize=(16, 12))
for a, img, title, cmap in zip(ax.flat,
    [image_rgb, gray, blurred, edges, detected, shot_image],
    ["Original", "Grayscale", "Gaussian Blur", "Canny Edges",
     f"Classified balls: {len(balls)}", "Suggested shot"],
    [None, "gray", "gray", "gray", None, None]):
    a.imshow(img, cmap=cmap)
    a.set_title(title)
    a.axis("off")
fig.tight_layout()
fig2, ax2 = plt.subplots(2, 2, figsize=(14, 9))
for a, img, title, cmap, vmax in zip(ax2.flat,
    [hue,saturation,value,white_mask], ["Hue","Saturation","Value","White Mask"],
    ["hsv","gray","gray","gray"], [179,255,255,255]):
    a.imshow(img, cmap=cmap, vmin=0, vmax=vmax)
    a.set_title(title)
    a.axis("off")
fig2.tight_layout()
plt.figure(figsize=(15, 9))
plt.imshow(shot_image)
plt.title(shot_title)
plt.axis("off")
plt.tight_layout()
plt.show()
