import cv2
import os
import numpy as np
import tensorflow as tf
import glob

# -------------------- MODULE 1: Data Preparation --------------------

# Open the video file
video_path = "C:/Users/sweth/Downloads/Nithusha project files/test_video.mp4"
cap = cv2.VideoCapture(video_path)

# Check if the video file is opened successfully
if not cap.isOpened():
    print(f"❌ Error: Unable to open video file {video_path}")
    exit()

print(f"📂 Successfully opened video file: {video_path}")

# Create directory for extracted frames
frames_dir = "frames"
if not os.path.exists(frames_dir):
    os.makedirs(frames_dir)

# Extract frames from video
frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_path = os.path.join(frames_dir, f"frame_{frame_count:04d}.jpg")
    cv2.imwrite(frame_path, frame)
    frame_count += 1

cap.release()
print(f"📸 Extracted {frame_count} frames and saved in {frames_dir}")

# Load dataset images
dataset_dir = "shanghaitech_with_people_density_map/ShanghaiTech"
image_files = glob.glob(os.path.join(dataset_dir, "**", "*.jpg"), recursive=True)  # Search recursively

if not image_files:
    print(f"❌ Error: No valid images found in '{dataset_dir}'. Check file paths and extensions.")
    exit()

print(f"📂 Loaded {len(image_files)} images from dataset.")

# Preprocess images
def load_and_preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"⚠️ Warning: Could not read {image_path}. Skipping...")
        return None
    img = cv2.resize(img, (224, 224))  # Resize to model input size
    img = img.astype(np.float32) / 255.0  # Normalize pixel values
    return img

X_train = np.array([img for img in (load_and_preprocess_image(img) for img in image_files) if img is not None])

# Check if training data is available
if len(X_train) == 0:
    print("❌ No training data found. Exiting script.")
    exit()

print(f"✅ Training data prepared with {X_train.shape[0]} images.")

# -------------------- MODULE 2: Model Definition & Training --------------------

# Define a simple ANN model for crowd density estimation
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(1)  # Output layer for density estimation
])

# Compile model
model.compile(optimizer='adam', loss='mse')

# Train the model (assuming dummy labels for now)
y_train = np.random.rand(len(X_train), 1)  # Replace with actual density labels
model.fit(X_train, y_train, epochs=10, batch_size=16)

print("✅ Model training completed successfully")

# -------------------- MODULE 3: Evaluation & Deployment --------------------

# Save trained model
model.save("crowd_density_model.keras")

# Load trained model
model = tf.keras.models.load_model("crowd_density_model.keras", compile=False)
model.compile(optimizer='adam', loss=tf.keras.losses.MeanSquaredError())

# Function to preprocess video frames for prediction
def preprocess_frame(frame):
    frame = cv2.resize(frame, (224, 224))  # Resize to model input size
    frame = frame.astype(np.float32) / 255.0  # Normalize pixel values
    frame = np.expand_dims(frame, axis=0)  # Add batch dimension
    return frame

# Function to process video and visualize crowd density
def process_video(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"❌ Error: Unable to open video file {video_path}")
        return

    print("🔍 Processing video for crowd density estimation...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        processed_frame = preprocess_frame(frame)
        density_prediction = model.predict(processed_frame)[0][0]  # Get predicted density value

        # Display the prediction on the video frame
        cv2.putText(frame, f"Estimated Density: {density_prediction:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Crowd Density Estimation", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):  # Press 'q' to exit
            break

    cap.release()
    cv2.destroyAllWindows()

# Run real-time prediction on a sample video
video_path = "C:/Users/sweth/Downloads/Nithusha project files/test_video.mp4"
process_video(video_path)

