import cv2
import mediapipe as mp

#BUAT MEDIAPIPENYA APALAH ITU LUPA
mp_face_detection = mp.solutions.face_detection

#BUAT NYALAIN WEBCAMNYA
cap = cv2.VideoCapture(0)

#SETTINGAN WEBCAMNYA KAYAK JARAK DEKET JAUH WEBCAMNYA
with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:

    while cap.isOpened():
        _, img = cap.read()

        height, width, _ = img.shape

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        results = face_detection.process(img_rgb)

        if results.detections:
            for detection in results.detections:

                bbox = detection.location_data.relative_bounding_box

                x = int(bbox.xmin * width)
                y = int(bbox.ymin * height)
                w = int(bbox.width * width)
                h = int(bbox.height * height)

                #RECTANGLE DI MUKA
                cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 255), 2)
                
                #CROSSHAIRNYA JING
                center_x = x + (w // 2)
                center_y = y + (h // 2)
                
                #GARIS VERTIKAL CROSSHAIR
                cv2.line(img, (center_x, 0), (center_x, height), (0, 255, 0), 1)
                
                #GARIS HORIZONTAL CROSSHAIR
                cv2.line(img, (0, center_y), (width, center_y), (0, 255, 0), 1)

        cv2.imshow('Im gon kms cam', img)

        w_key = cv2.waitKey(30) & 0xff
        if w_key == 27:
            break

cap.release()
cv2.destroyAllWindows()