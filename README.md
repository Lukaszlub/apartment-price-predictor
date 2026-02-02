# Apartment Price Predictor

Final project for the Building AI course.

## Summary

This project is a Python-based AI tool that estimates the market price of an apartment. It analyzes three key features: size (in square meters), number of rooms, and distance from the city center (in km). By using Linear Regression, the model identifies the relationship between these attributes and the final price.

## Background

Valuing real estate is a common problem for buyers, sellers, and agents. Prices often seem arbitrary, but they usually follow specific patterns.
* How much value does an extra room add?
* How much does the price drop for every kilometer away from the city center?

This project aims to solve the problem of price uncertainty by providing a mathematical estimation. It demonstrates the fundamental concept of **Linear Regression**, which is widely used in financial forecasting and real estate analysis.

## How is it used?

The project is a script written in Python. To use it, you define the parameters of the apartment you are interested in within the code.

The user inputs:
1.  **Size:** The area of the apartment in square meters (e.g., 55).
2.  **Rooms:** The total number of rooms (e.g., 2).
3.  **Distance:** Distance to the city center in kilometers (e.g., 5.0).

The script then processes these inputs using learned weights and outputs a predicted price in thousands of currency units.

```python
# Example usage:
# Predict price for a 55m2 flat, 2 rooms, 5km from center
price = predict_price(55, 2, 5.0)
print(f"Estimated Price: {price}")
