import numpy as np

# DATA SETUP
# Features: [Size (m2), Number of Rooms, Distance to Center (km)]
X_train = np.array([
    [30, 1, 2.0],  # Small studio, close to center
    [45, 2, 4.5],  # 2-room flat, average distance
    [50, 2, 8.0],  # 2-room flat, far form center
    [65, 3, 3.0],  # 3-room, closer
    [85, 4, 6.0],  # Large flat, bit further
    [100, 5, 10.0] # Very large, suburbs
])

# Prices in thousands (e.g., 300 = 300,000 EUR/USD/PLN)
y_train = np.array([200, 280, 260, 450, 500, 480])

def predict_price(size, rooms, distance):
    # Train the Linear Regression model using Least Squares method
    # This finds the best coefficients (weights) for our features
    coefficients, residuals, rank, s = np.linalg.lstsq(X_train, y_train, rcond=None)
    
    # Print learned coefficients for debugging/info
    print(f"Model learned weights: Size={coefficients[0]:.2f}, Rooms={coefficients[1]:.2f}, Dist={coefficients[2]:.2f}")
    
    # Prepare the new data point
    new_apartment = np.array([size, rooms, distance])
    
    # Calculate prediction (dot product of features and coefficients)
    predicted_price = new_apartment @ coefficients
    return predicted_price

# --- MAIN EXECUTION ---
# Example: We want to check price for a 55m2 flat, 2 rooms, 5km from center
my_flat_size = 55
my_flat_rooms = 2
my_flat_dist = 5.0

price = predict_price(my_flat_size, my_flat_rooms, my_flat_dist)

print(f"\n--- PREDICTION ---")
print(f"Apartment parameters:")
print(f" - Size: {my_flat_size} m2")
print(f" - Rooms: {my_flat_rooms}")
print(f" - Distance: {my_flat_dist} km")
print(f"Estimated Price: {price:.2f} (thousands)")
