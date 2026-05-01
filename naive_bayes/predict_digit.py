# Handwritten Digit Recognition - Load Saved Model
# Run this file to predict digits using the saved model

import joblib
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# Load the saved model
model_path = "digit_model.pkl"
model = joblib.load(model_path)
print("Model loaded successfully!")

# -------------------------------
# Take User Image Input
# -------------------------------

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
# Predict User Digit
# -------------------------------

prediction = model.predict(img_flat)

print("\nPredicted Digit is:", prediction[0])

# Show processed image
plt.imshow(img_array, cmap='gray')
plt.title(f"Predicted Digit: {prediction[0]}")
plt.axis('off')
plt.show()