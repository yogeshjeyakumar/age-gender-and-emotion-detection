import cv2
from deepface import DeepFace

cap = cv2.VideoCapture(0)

frame_count = 0
text = "Starting..."

while True:

    ret, frame = cap.read()

    if not ret:
        break

    if frame_count % 80 == 0:

        try:
            result = DeepFace.analyze(
                frame,
                actions=['age','gender','emotion'],
                enforce_detection=False
            )

            age = result[0]['age']
            gender = result[0]['dominant_gender']
            emotion = result[0]['dominant_emotion']

            text = f"Age: {age} | Gender: {gender} | Emotion: {emotion}"

        except:
            text = "Analyzing..."

    cv2.putText(
        frame,
        text,
        (20,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("AI Face Analysis", frame)

    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()