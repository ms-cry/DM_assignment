from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import joblib

# -------------------------------
# Step 1: Train the Model
# -------------------------------

# Load MNIST dataset (28x28 images = 784 features)
print("Loading MNIST dataset...")
digits = fetch_openml('mnist_784', version=1, as_frame=False)

X = digits.data.astype(np.float32)
y = digits.target.astype(np.int32)

# Normalize pixel values to 0-1 range
X = X / 255.0

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training model...")
model = GaussianNB()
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

# Open image
img = Image.open(image_path).convert('L')   # Convert to grayscale

# Resize image to 28x28 (MNIST resolution)
img = img.resize((28, 28))

# Convert image to numpy array
img_array = np.array(img)

# Normalize to 0-1 range (invert colors if needed)
img_array = 255 - img_array  # Invert if white background
img_array = img_array / 255.0

# Flatten image to match model input shape
img_flat = img_array.flatten().reshape(1, -1)

# -------------------------------
# Step 3: Predict User Digit
# -------------------------------

prediction = model.predict(img_flat)

print("\nPredicted Digit is:", prediction[0])

# Show processed image
plt.imshow(img_array, cmap='gray')
plt.title(f"Predicted Digit: {prediction[0]}")
plt.axis('off')
plt.show()