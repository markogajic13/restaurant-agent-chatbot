import os
import requests
from bs4 import BeautifulSoup

# URL of the restaurant page
url = 'https://podroom-grill.com/ponuda/'

# Send an HTTP request to the page
response = requests.get(url)

# Parse the page content
soup = BeautifulSoup(response.text, 'html.parser')

# Find the menu or relevant information using HTML tags and classes
menu_items = soup.find_all('div', class_='question')

# Get the directory of the current script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Construct the full path to the output file
output_file = os.path.join(script_dir, 'restaurant_menu.txt')

# Open the text file in the same directory as the script with UTF-8 encoding
with open(output_file, 'w', encoding='utf-8') as file:
    for item in menu_items:
        # Extract the food category text and convert to uppercase
        food_category = item.find('div', class_='title').get_text(strip=True).upper()
        file.write(f'{food_category}\n')  # Write the food category once

        # Find all food names, descriptions, and prices within the current category
        food_names = item.find_all('h4')
        descriptions = item.find_all('p')
        prices = item.find_all('td', class_='price')

        for food_name, description, price in zip(food_names, descriptions, prices):
            # Write each food name
            file.write(f'{food_name.get_text(strip=True)}\n')

            # Only write the description if it's present
            desc_text = description.get_text(strip=True)
            if desc_text:
                file.write(f'{desc_text}\n')

            # Write the price
            file.write(f'Price: {price.get_text(strip=True)}\n\n')

print('Menu has been saved to restaurant_menu.txt')
