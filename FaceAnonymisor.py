import numpy as np
import cv2
import mediapipe as mp
import argparse
import os


if __name__ == "__main__":
    print("hel;")
    output_dir ="./output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    args = argparse.ArgumentParser()
    args.add_argument("--mode",default='webcam')
    # args.add_argument("--filePath",default=r'C:\Users\praty\Documents\Third Year\ML\media\IMG_20231108_174728_712.jpg')
    args = args.parse_args()

    # MediaPipe is a cross-platform framework for building ML-based perception pipelines.
    # Think of it as a toolkit to help developers easily integrate complex ML models (like face detection, hand tracking, pose estimation) into apps, with minimal code and real-time speed.

    mp_face_detection = mp.solutions.face_detection

    def face_anony(frame,face_detection,H,W):
            img_rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            out = face_detection.process(img_rgb)
            
            print(out.detections) # we get bounding box kind of thing and many other keypoints,score too
            if out.detections is not None:
                for detection in out.detections:
                    location_data  =detection.location_data
                    bbox = location_data.relative_bounding_box
                    
                    x1,y1,w,h=bbox.xmin,bbox.ymin,bbox.width,bbox.height
                    x1 = int(x1*W)
                    y1 = int(y1*H)
                    w = int(w*W)
                    h = int(h*H)
                    
                    frame = cv2.rectangle(frame,(x1,y1),(x1+w,y1+h),(0,255,0),10)
                    
                    frame[y1:y1+h,x1:x1+w,:] =cv2.blur(frame[y1:y1+h,x1:x1+w,:],(50,50))
            return frame
        

    # model_detection can be 0 or 1 : 0 means ki we detect faces which are 2 meters close to camera 1 for full range
    # confidence 
    with mp_face_detection.FaceDetection(model_selection=0,min_detection_confidence=0.5) as face_detection:
        if args.mode in ["image"]:
            frame = cv2.imread(args.filePath)
            H,W,_ = frame.shape
            frame = face_anony(frame,face_detection,H,W)
            cv2.imwrite(os.path.join(output_dir,"output.png"),frame)
        elif args.mode in ["webcam"]:
            cap = cv2.VideoCapture(0)
            ret,frame = cap.read()
            while ret:
                H,W,_ = frame.shape
                frame = face_anony(frame,face_detection,H,W)
                cv2.imshow("frame",frame)
                ret,frame = cap.read()
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            cap.release()
            cv2.destroyAllWindows()
