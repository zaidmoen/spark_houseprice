import csv
import random
import os

def generate_synthetic_data(file_path: str, num_records: int = 1000):
    """
    Generates a synthetic dataset for house prices and saves it to a CSV file.
    
    The target variable 'price' is loosely based on a linear combination
    of the features with some added noise.
    """
    headers = ['sqft', 'bedrooms', 'bathrooms', 'age', 'price']
    
    with open(file_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        
        for _ in range(num_records):
            sqft = random.randint(800, 5000)
            bedrooms = random.randint(1, 6)
            # Bathrooms usually correlate somewhat with bedrooms
            bathrooms = max(1.0, bedrooms * 0.5 + random.choice([0, 0.5, 1.0]))
            age = random.randint(0, 100)
            
            # Base price calculation (synthetic formula)
            base_price = (sqft * 150) + (bedrooms * 20000) + (bathrooms * 15000) - (age * 1000)
            
            # Add some random noise
            noise = random.randint(-50000, 50000)
            price = max(50000, base_price + noise) # Ensure price doesn't go below 50k
            
            writer.writerow([sqft, bedrooms, bathrooms, age, round(price, 2)])
            
    print(f"Successfully generated {num_records} records in '{file_path}'")

if __name__ == "__main__":
    generate_synthetic_data("house_prices_large.csv", 1000)
