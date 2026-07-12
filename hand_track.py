import os
import cv2
import mediapipe as mp
import matplotlib.pyplot as plt
import pickle 
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# create a dataset 

DATA_DIR = './dataset/handdata'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

number_of_classes = 3 # 3 handsigns
dataset_size = 100

cap = cv2.VideoCapture(0)
for j in range(number_of_classes):
    if not os.path.exists(os.path.join(DATA_DIR, str(j))):
        os.makedirs(os.path.join(DATA_DIR, str(j)))

    print('Collecting data for class {}'.format(j))

    done = False
    while True:
        ret, frame = cap.read()
        cv2.putText(frame, 'Ready? Press "Q" ! :)', (100, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3,
                    cv2.LINE_AA)
        cv2.imshow('frame', frame)
        if cv2.waitKey(25) == ord('q'):
            break

    counter = 0
    while counter < dataset_size:
        ret, frame = cap.read()
        cv2.imshow('frame', frame)
        cv2.waitKey(25)
        cv2.imwrite(os.path.join(DATA_DIR, str(j), '{}.jpg'.format(counter)), frame)

        counter += 1

cap.release()
cv2.destroyAllWindows()

'''
Approach1 : take whole image
Approach2 : take part of image cropping hands only
Approach3: converting posture location of hand into information array
'''

# data preprocessing

# creating landmarks to draw on images

'''
mp_hands: Access to the hand detection and tracking solution.

mp_drawing: Tools for drawing landmarks (e.g., fingertips) and connections (e.g., joints) on images.

mp_drawing_styles: Contains predefined styles for drawing (colors, thickness, etc.).

This line initializes the Hand Detection model with the following parameters:

static_image_mode=True:

Treats each input image as a separate, independent frame (i.e., not assuming a video stream).

Useful when you're analyzing still images, not live video.

min_detection_confidence=0.3:

Sets the threshold for detecting a hand.

The model must be at least 30% confident a hand is present before it reports one.

Lowering this can detect more hands, but may increase false positives.
'''

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

DATA_DIR = './dataset/handdata'
data=[]
labels=[]

for dir in os.listdir(DATA_DIR):
    for img_path in os.listdir(os.path.join(DATA_DIR,dir)):
        data_aux=[]
        img= cv2.imread(os.path.join(DATA_DIR,dir,img_path))
        img_rgb = cv2.cvtColor(img,cv2.COLOR_BGR2RGB) #mediapipe always needs rgb 
        
        results = hands.process(img_rgb)
        if results.multi_hand_landmarks:
            '''
            img_rgb:

The image where the hand landmarks will be drawn.

This is typically the same image that was passed to the hand detector, but converted to RGB format.

hand_landmarks:

This contains the 3D coordinates of the 21 hand landmarks detected by the model.

Each point corresponds to a part of the hand (e.g., wrist, fingertips, knuckles).

mp_hands.HAND_CONNECTIONS:

A predefined list of landmark pairs that should be connected to form the hand's skeleton.

It draws lines between landmarks (like from the wrist to the base of the thumb, or along each finger).

get_default_hand_landmarks_style():

Returns a style (color, thickness, etc.) for drawing the individual points (landmarks).

get_default_hand_connections_style():

Returns a style for drawing the connections between landmarks (bones).
            '''
            for hand_landmarks in results.multi_hand_landmarks:
                # mp_drawing.draw_landmarks(
                #     img_rgb,  # image to draw
                #     hand_landmarks,  # model output
                #     mp_hands.HAND_CONNECTIONS,  # hand connections
                #     mp_drawing_styles.get_default_hand_landmarks_style(),
                #     mp_drawing_styles.get_default_hand_connections_style())
                
                # create arrays of these landmarks 
                
                for i in range(len(hand_landmarks.landmark)):
                    x= hand_landmarks.landmark[i].x
                    y= hand_landmarks.landmark[i].y
                    data_aux.append(x)
                    data_aux.append(y)
                    
            data.append(data_aux) # for each image we have x and y 
            labels.append(dir) # for each image we have classes 0,1,2
            
            
        # plt.figure()
        # plt.imshow(img_rgb)
        
# plt.show()

f= open('data.pickle','wb')
pickle.dump({'data':data,'labels':labels},f)
f.close()

from collections import Counter
print(Counter(labels))

# train

'''
load the data 
'''

data_dict= pickle.load((open('./data.pickle','rb')))
# print(data_dict.keys())
# print(data_dict)

'''
Feature numpy.asarray() numpy.array()
Copies data?    ❌ No copy if input is already an array  ✅ Always copies data (unless copy=False)
Preferred for   Avoiding unnecessary copies (more efficient)    Ensuring a new array is created
Modifies original data? Yes, if original is a NumPy array (shared memory)
'''

data = np.asarray(data_dict['data'])
labels= np.asarray(data_dict['labels'])

# So without shuffling, your training and test sets could end up very unbalanced or biased.
x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

model = RandomForestClassifier()

model.fit(x_train, y_train)

y_predict = model.predict(x_test)

score = accuracy_score(y_predict, y_test)

print('{}% of samples were classified correctly !'.format(score * 100))

f = open('model.p', 'wb')
pickle.dump({'model': model}, f)
f.close()

# 100.0% of samples were classified correctly !


# test
import numpy as np

model_dict = pickle.load(open(r'C:\Users\praty\Documents\Third Year\ML\CV\model.p', 'rb'))
model = model_dict['model']

cap = cv2.VideoCapture(0)

correct_preds = 0
total_preds = 0


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.5)

labels_dict = {0: 'Rock', 1: 'Paper', 2: 'Scizzor'}

while True:

    data_aux = []
    x_ = []
    y_ = []

    ret, frame = cap.read()

    H, W, _ = frame.shape

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(frame_rgb)
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,  # image to draw
                hand_landmarks,  # model output
                mp_hands.HAND_CONNECTIONS,  # hand connections
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style())

        for hand_landmarks in results.multi_hand_landmarks:
            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y

                x_.append(x)
                y_.append(y)

            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y
                data_aux.append(x)
                data_aux.append(y)

        x1 = int(min(x_) * W) - 10
        y1 = int(min(y_) * H) - 10

        x2 = int(max(x_) * W) - 10
        y2 = int(max(y_) * H) - 10
        print("Feature length:", len(data_aux))
        prediction = model.predict([np.asarray(data_aux)])
        print(prediction)

        predicted_character = labels_dict[int(prediction[0])]
        
        # === Add: Check keyboard for ground-truth label input ===
        key = cv2.waitKey(1)
        true_label = None

        if key == ord('0'):
            true_label = 'Rock'
        elif key == ord('1'):
            true_label = 'Paper'
        elif key == ord('2'):
            true_label = 'Scizzor'

        if true_label is not None:
            total_preds += 1
            if predicted_character == true_label:
                correct_preds += 1
            print(f"Real-time Accuracy: {100 * correct_preds / total_preds:.2f}%")

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
        cv2.putText(frame, predicted_character, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3,cv2.LINE_AA)
        cv2.putText(frame, f'Accuracy: {100 * correct_preds / (total_preds or 1):.2f}%', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)


    cv2.imshow('frame', frame)
    cv2.waitKey(1)