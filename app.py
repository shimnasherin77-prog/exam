import cv2
import numpy as np
import os

output_folder = "output"
os.makedirs(output_folder, exist_ok=True)

img = cv2.imread("image.png")
img = cv2.resize(img, (700, 900))

original = img.copy()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

blur = cv2.GaussianBlur(gray, (5, 5), 0)

edges = cv2.Canny(blur, 50, 150)

contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

doc = None

for c in sorted(contours, key=cv2.contourArea, reverse=True):
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)

    if len(approx) == 4:
        doc = approx
        break

boxed = original.copy()

if doc is not None:
    cv2.drawContours(boxed, [doc], -1, (0, 255, 0), 3)

    pts = doc.reshape(4, 2)

    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    (tl, tr, br, bl) = rect

    width = int(max(np.linalg.norm(br-bl), np.linalg.norm(tr-tl)))
    height = int(max(np.linalg.norm(tr-br), np.linalg.norm(tl-bl)))

    dst = np.array([[0,0],[width,0],[width,height],[0,height]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(original, M, (width, height))

    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    scan = cv2.adaptiveThreshold(
        warped_gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )

    cv2.imwrite(os.path.join(output_folder, "original.jpg"), original)
    cv2.imwrite(os.path.join(output_folder, "bounding_box.jpg"), boxed)
    cv2.imwrite(os.path.join(output_folder, "edges.jpg"), edges)
    cv2.imwrite(os.path.join(output_folder, "scanned.jpg"), scan)

    print("All outputs saved in 'output' folder ")

else:
    print("Document not detected")