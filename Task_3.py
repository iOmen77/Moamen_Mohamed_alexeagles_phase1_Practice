import cv2 as cv
import numpy as np
import glob


ideal = cv.imread("samples/ideal.jpg", cv.IMREAD_GRAYSCALE)
_, ideal_bin = cv.threshold(ideal, 0, 255, cv.THRESH_BINARY+cv.THRESH_OTSU)

contours, _ = cv.findContours(ideal_bin, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
c = max(contours, key=cv.contourArea)
M = cv.moments(c)
cx = int(M["m10"] / M["m00"])
cy = int(M["m01"] / M["m00"])

WORN_THRESHOLD = 50
BROKEN_THRESHOLD = 250

for path in sorted(glob.glob("samples/sample*.jpg")):
    sample = cv.imread(path, cv.IMREAD_GRAYSCALE)
    _, sample_bin = cv.threshold(sample, 0, 255, cv.THRESH_BINARY+cv.THRESH_OTSU)

    diff = cv.bitwise_and(ideal_bin, cv.bitwise_not(sample_bin))
    contours, _ = cv.findContours(diff, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if sample_bin[cy, cx] == 0:   
        status = "Normal"
    else:
        status = "Missing inner Openning"

    worn_count, broken_count = 0, 0
    for c in contours:
        
         area = cv.contourArea(c)
         if area < WORN_THRESHOLD:
            continue
        
         M = cv.moments(c)
         x = int(M["m10"] / M["m00"])
         y = int(M["m01"] / M["m00"])
         dist = np.hypot(x - cx, y - cy)
         if dist < 0.2 * max(sample.shape):  
            continue
        
         if area > BROKEN_THRESHOLD:
            broken_count += 1
         else:
            worn_count += 1
 
        

    print(f"{path}: Broken = {broken_count}, Worn = {worn_count}, Status = {status}")

cv.waitKey(0)
cv.destroyAllWindows()
