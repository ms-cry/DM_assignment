from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import joblib

# -------------------------------
# Step 1: Train the Model
# -------------------------------

# Use MNIST dataset with 28x28 pixels (higher resolution)
from sklearn.datasets import fetch_openml

X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)

# Convert to numpy arrays and normalize
X = np.array(X, dtype='float32') / 255.0
y = np.array(y, dtype='int32')

# Use only first 5000 samples for faster training
X = X[:5000]
y = y[:5000]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = SVC()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", round(accuracy * 100, 2), "%")

# Save the trained model
model_path = "digit_model.pkl"
joblib.dump(model, model_path)
print(f"Model saved to {model_path}")


# -------------------------------
# Step 2: Take User Image Input
# -------------------------------

# Example: image path = "digit.png"
image_path = input("Enter image path of handwritten digit: ")

# Open image and convert to grayscale
img = Image.open(image_path).convert('L')

# Resize to 28x28 (MNIST image size)
img = img.resize((28, 28))

# Convert to numpy array and normalize to 0-1 range
img_array = np.array(img) / 255.0

# Flatten image to match model input shape
img_flat = img_array.flatten().reshape(1, -1)

# -------------------------------
# Step 3: Predict User Digit
# -------------------------------

prediction = model.predict(img_flat)

print("\nPredicted Digit is:", prediction[0])

# Show resized image
plt.imshow(img_array, cmap='gray')
plt.title(f"Predicted Digit: {prediction[0]}")
plt.axis('off')
plt.show()