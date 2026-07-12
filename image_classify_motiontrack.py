# pip install ultralytics

from ultralytics import YOLO

model = YOLO('yolov8n.pt')

import cv2

video_path = './dataset/vi.mp4'

cap= cv2.VideoCapture(video_path)
ret = True
while ret:
    ret,frame = cap.read()
    frame= cv2.resize(frame,(300,300))
    results = model.track(frame,persist=True) # persist means remember the objects op frames as we need to use it in vide to show
    frame_ =results[0].plot() #as we are calling first frame
    
    cv2.imshow('frame',frame_)
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break