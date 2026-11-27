# EXP-12--PROJECT-Face-Detection-with-Haar-Cascades# Face Detection using Haar Cascades with OpenCV and Matplotlib

## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) Load and Display Images

- Step 1: Import necessary packages: `numpy`, `cv2`, `matplotlib.pyplot`  
- Step 2: Load grayscale images using `cv2.imread()` with flag `0`  
- Step 3: Display images using `plt.imshow()` with `cmap='gray'`

### II) Load Haar Cascade Classifiers

- Step 1: Load face and eye cascade XML files 
### III) Perform Face Detection in Images

- Step 1: Define a function `detect_face()` that copies the input image  
- Step 2: Use `face_cascade.detectMultiScale()` to detect faces  
- Step 3: Draw white rectangles around detected faces with thickness 10  
- Step 4: Return the processed image with rectangles  

### IV) Perform Eye Detection in Images

- Step 1: Define a function `detect_eyes()` that copies the input image  
- Step 2: Use `eye_cascade.detectMultiScale()` to detect eyes  
- Step 3: Draw white rectangles around detected eyes with thickness 10  
- Step 4: Return the processed image with rectangles  

### V) Display Detection Results on Images

- Step 1: Call `detect_face()` or `detect_eyes()` on loaded images  
- Step 2: Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted  

### VI) Perform Face Detection on Real-Time Webcam Video

- Step 1: Capture video from webcam using `cv2.VideoCapture(0)`  
- Step 2: Loop to continuously read frames from webcam  
- Step 3: Apply `detect_face()` function on each frame  
- Step 4: Display the video frame with rectangles around detected faces  
- Step 5: Exit loop and close windows when ESC key (key code 27) is pressed  
- Step 6: Release video capture and destroy all OpenCV windows  
### Program 

### Load and Display Images

```py
import cv2

import matplotlib.pyplot as plt

img = cv2.imread('face4.jpg')

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

roi = img[100:300, 100:300]

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)

plt.imshow(img)

plt.title("Original Image")

plt.axis('off')

plt.subplot(1,2,2)

plt.imshow(roi)

plt.title("Extracted ROI")

plt.axis('off')

plt.show()
```
![](image.png)

### Perform Face Detection in Images

```py
import cv2

import matplotlib.pyplot as plt

img = cv2.imread('face4.jpg')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

face_cascade = cv2.CascadeClassifier( cv2.data.haarcascades + 'haarcascade_frontalface_default.xml' )

faces = face_cascade.detectMultiScale( gray, scaleFactor=1.1, minNeighbors=5 )

for (x, y, w, h) in faces: cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.imshow(img)

plt.title("Face Detection")

plt.axis('off')

plt.show()
```
![alt text](image-1.png)

### Perform Eye Detection in Images

```py
import cv2

import matplotlib.pyplot as plt

img = cv2.imread('face5.jpg')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

face_cascade = cv2.CascadeClassifier( cv2.data.haarcascades + 'haarcascade_frontalface_default.xml' )

eye_cascade = cv2.CascadeClassifier( cv2.data.haarcascades + 'haarcascade_eye.xml' )

faces = face_cascade.detectMultiScale( gray, scaleFactor=1.1, minNeighbors=6, minSize=(80, 80) )

for (x, y, w, h) in faces:

   face_gray = gray[y:y+h, x:x+w]
   face_color = img[y:y+h, x:x+w]

   upper_face = face_gray[0:int(h*0.6), :]

   eyes = eye_cascade.detectMultiScale(
    upper_face,
    scaleFactor=1.1,
    minNeighbors=8,
    minSize=(20, 15)
)

for (ex, ey, ew, eh) in eyes:
    cv2.rectangle(
        img,
        (x+ex, y+ey),
        (x+ex+ew, y+ey+eh),
        (0, 255, 0),
        2
    )
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(8, 8)) 
plt.imshow(img)
plt.title("Eye Detection") 
plt.axis('off')
plt.show()


```
![alt text](image-2.png)

### Perform Face Detection on Real-Time Webcam Video

```py

import cv2
import matplotlib.pyplot as plt

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Open webcam
cap = cv2.VideoCapture(0)

plt.ion()
fig, ax = plt.subplots()
import time
start_time = time.time()

try:
    while True:
        if time.time() - start_time >= 5:
           print("30 seconds completed")
           break
        ret, frame = cap.read()

        if not ret:
            print("Camera not detected")
            break

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        # Draw rectangles
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, "Face Detected", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Display webcam output
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ax.clear()
        ax.imshow(frame)
        ax.set_title("Real-Time Face Detection")
        ax.axis('off')

        plt.pause(0.01)

except KeyboardInterrupt:
    print("Webcam stopped")

finally:
    cap.release()
    plt.close()
```
![alt text](image-3.png)

## RESULT :
 Thus, Face Detection using Haar Cascades with OpenCV and Matplotlib is verified.