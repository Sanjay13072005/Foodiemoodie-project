import cv2
import pandas as pd
from fer import FER
import random
import threading
import time
from flask import Flask, render_template, request, jsonify, send_from_directory

app = Flask(__name__)

# Load the food recommendations from the CSV file
food_recommendations = pd.read_csv('food.csv')

# Slot machine symbols
reels = [
    {"name": "Apple", "image": "apple.png"},
    {"name": "Coin", "image": "coin.png"},
    {"name": "Cookie", "image": "cookie.png"},
    {"name": "Diamond", "image": "diamond.png"},
    {"name": "Toy", "image": "toy.png"}
]

# Initialize the emotion detector
emotion_detector = FER(mtcnn=True)

# Variables for camera control
camera_running = False
emotion_result = {'emotion': '', 'food': ''}
lock = threading.Lock()  # Thread lock for synchronization

# Function to get food recommendation based on the dominant emotion
def recommend_food(emotion):
    recommendation = food_recommendations[food_recommendations['emotion'] == emotion]
    if not recommendation.empty:
        return recommendation['food_name'].values[0]
    return "No recommendation"

# Function to detect emotion and recommend food
def detect_emotion_and_recommend():
    global camera_running, emotion_result

    # Ensure the camera is not accessed simultaneously
    if camera_running:
        return

    try:
        camera_running = True
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        if not cap.isOpened():
            print("Error: Could not open camera.")
            camera_running = False
            return

        start_time = time.time()
        detection_duration = 10  # Duration to detect emotions (in seconds)

        smoothing_window_size = 5
        emotion_history = []

        while time.time() - start_time < detection_duration:
            ret, frame = cap.read()
            if not ret:
                break  # Exit if frame is not captured

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            emotions = emotion_detector.detect_emotions(rgb_frame)

            if emotions:
                for emotion in emotions:
                    (x, y, w, h) = emotion['box']
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                    dominant_emotion = max(emotion['emotions'], key=emotion['emotions'].get)
                    emotion_confidence = emotion['emotions'][dominant_emotion]

                    # Print the detected emotion and its confidence
                    print(f"Detected Emotion: {dominant_emotion}, Confidence: {emotion_confidence:.2f}")

                    # Only add the emotion if confidence is high enough
                    if emotion_confidence > 0.5:
                        emotion_history.append(dominant_emotion)

                    # Maintain a fixed size for the emotion history for smoothing
                    if len(emotion_history) > smoothing_window_size:
                        emotion_history.pop(0)

                    # Determine the final emotion based on the most common in the window
                    if len(emotion_history) == smoothing_window_size:
                        final_emotion = max(set(emotion_history), key=emotion_history.count)
                        final_food = recommend_food(final_emotion)

                        # Update global emotion_result with thread lock
                        with lock:
                            emotion_result['emotion'] = final_emotion
                            emotion_result['food'] = final_food

                        # Display the final detected emotion and food recommendation
                        emotion_text = f"Emotion: {final_emotion}"
                        food_text = f"Food Recommendation: {final_food}"
                        cv2.putText(frame, emotion_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                        cv2.putText(frame, food_text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            cv2.imshow('Emotion Detection', frame)

            # Press 'q' to quit the detection loop
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    finally:
        camera_running = False  # Ensure this flag is reset

# Route to serve the homepage
@app.route('/')
def home():
    return render_template('index.html')

# Route to handle emotion detection
@app.route('/capture_emotion', methods=['POST'])
def capture_emotion():
    global emotion_result

    # Run the emotion detection asynchronously
    threading.Thread(target=detect_emotion_and_recommend).start()

    # Return the current emotion_result (may be updated by the thread)
    with lock:
        return jsonify(emotion_result)

# Route for the slot machine spin
@app.route('/spin')
def spin():
    reel_results = [random.choice(reels) for _ in range(3)]
    if reel_results[0]['name'] == reel_results[1]['name'] == reel_results[2]['name']:
        result = "win"
    elif reel_results[0]['name'] == reel_results[1]['name'] or reel_results[1]['name'] == reel_results[2]['name'] or reel_results[0]['name'] == reel_results[2]['name']:
        result = "partial"
    else:
        result = "lose"

    # Customize the result messages
    if result == "win":
        message = "The food is full free"
    elif result == "partial":
        message = "Discounted by 25%"
    else:
        message = "Better luck next time"

    return jsonify({
        "reels": reel_results,
        "result": result,
        "message": message
    })

# Route to serve slot machine webpage
@app.route('/slot_machine')
def slot_machine():
    return render_template('slot_machine.html')

# Route to serve images from the static folder
@app.route('/static/casino_images/<path:filename>')
def serve_image(filename):
    return send_from_directory('static/casino_images', filename)

if __name__ == '__main__':
    app.run(debug=True)
