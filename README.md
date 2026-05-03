README.txt  
-----------

Project Title:
VG Women's Fashion - Clothing Review & Recommendation Web App

Description:
This web application, which is Flask-based, allows users to browse women's clothing products, write reviews, and get machine learning-based recommendations automatically. Based on a customer's review and rating, the system forecasts whether or not they would suggest the product. Before submitting, the user has the option to change the prediction.

Features:
- Home page with a clean modern layout inspired by THE ICONIC
- Category-based clothing display
- Individual pages featuring a carousel of images for clothing items.
- Review the submission form using the override option and ML prediction.
- Dynamic display of the review list.
- Live search with keyword highlights.
- Stylish purple-themed UI with Bootstrap

Folder Structure (4081660):
- app.py                 : Main Flask application
- data/                  : Contains both the original dataset and processed CSV files
- model/                 : Pre-trained FastText model, Logistic Regression classifier, TF-IDF vectorizer
- static/                : Static files like images
- templates/             : HTML files (index, item, review, reviews)
- utils/vectorizer.py    : ML prediction logic
- requirements.txt       : List of necessary packages and versions

How to Run:
1. Open terminal in project root folder(4081660).
2. Create virtual environment (if not already):
   python -m venv venv

3. Activate virtual environment:
   - Windows:
     venv\Scripts\activate
   - Mac/Linux:
     source venv/bin/activate

4. Install dependencies:
   pip install -r requirements.txt

5. Run the app:
   python app.py

6. Visit the app in your browser:
   http://127.0.0.1:5000

Machine Learning Model:
- Makes use of Gensim's FastText embeddings.
- Logistic Regression classifier trained on review text and ratings
- TF-IDF vectorizer for text feature extraction
- Prediction shown before review submission and can be overridden by the user

Acknowledgements:
- RMIT COSC2820 / COSC2815 Assignment 3 - Milestone 2
- Bootstrap Icons and CSS used for UI design
- FastText model trained separately and provided in the model/ folder

Author:
Geethika Kurmana  
Student ID: s4081660

Date:
June 2025

Website video link (WEBM file): https://rmiteduau-my.sharepoint.com/:v:/g/personal/s4081660_student_rmit_edu_au/Ed4O8f5V39xLgr2xreGxqVIB_BeHmvhDasrUSrcd3MyZBw?e=YjlaOP

OneDrive: https://rmiteduau-my.sharepoint.com/:u:/g/personal/s4081660_student_rmit_edu_au/EYevQWVOoSxNvsyMwF_fUqMBxTtYpFlDQeqMDZFf2NQ1aA?e=FoiHCc
