import cv2
import mediapipe as mp

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
video_path = "./data/newhand.mp4"

with mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5) as hands:
    
    cap = cv2.VideoCapture(video_path)

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue
        
    
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        
        results = hands.process(image)
        desired_hand_num = 0
        

        keypoint_3d = results.multi_hand_world_landmarks[desired_hand_num]

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_world_landmarks:
            
                wrist_position = hand_landmarks.landmark[0]
                wrist_2d = results.multi_hand_landmarks[0]   
        
                wrist_x, wrist_y,wrist_z = wrist_position.x, wrist_position.y,wrist_position.z
                #wrist_X, wrist_Y = int(wrist_2d.x * image.shape[1]), int(wrist_2d.y * image.shape[0])
                #cv2.circle(image, (wrist_X, wrist_Y), 5, (0, 0, 255), -1)
                
                print(f"Wrist Position: ({wrist_x}, {wrist_y},{wrist_z})")

        
        
        cv2.imshow('MediaPipe Hands', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if cv2.waitKey(5) & 0xFF == 27:
            break

    cap.release()