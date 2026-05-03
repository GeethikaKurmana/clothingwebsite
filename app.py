# Importing necessary libraries and important libraries from flask.
from flask import Flask, render_template, request, redirect, url_for, jsonify
import pandas as pd
import os
from utils.vectorizer import predict_Review_label  # ML prediction function

# to initialize the flask app
app = Flask(__name__)

# Loading the dataset.
Raw_Data_Path = 'data/assignment3_II.csv'
Browse_Path = 'data/browse_df_by_title.csv'

# Loading the main dataset and a subset which is browsable.
raw_DF = pd.read_csv(Raw_Data_Path)
browse_DF = pd.read_csv(Browse_Path) 

# performing data cleaning by cleaning and normalizing column names and data types
raw_DF.columns = raw_DF.columns.str.strip().str.lower()
raw_DF['clothing id'] = raw_DF['clothing id'].astype(str)
raw_DF['rating'] = pd.to_numeric(raw_DF['rating'], errors='coerce')
raw_DF['clothes title'] = raw_DF['clothes title'].astype(str).str.strip()
raw_DF['class name'] = raw_DF['class name'].fillna('Others')

# To store submitted reviews temporarily.
submitted_reviews = []

#--------------------------------------------Homepage route------------------------------------------------
@app.route('/')
def index():
    # To get search keyword from URL
    keyword = request.args.get('search', '').lower()
    categories = sorted(browse_DF['class name'].dropna().unique())  # this is to load all categories
    filtered = browse_DF.copy()

    # this is to filter by keyword if given
    match_msg = ''
    if keyword:
        keyword_Base = keyword.rstrip('es')
        filtered = filtered[filtered['clothes title'].str.lower().str.contains(keyword_Base)]
        match_msg = f"{len(filtered)} items found for '{keyword}'"

    # Render homepage with filtered items and category list
    return render_template("index.html", items=filtered.to_dict(orient='records'),
                           categories=categories, match_msg=match_msg, active_category=None)

# -----------------------------------route to filtering category wise-----------------------------------------------------
@app.route('/category/<category>')
def category(category):
    # Filtering items based on selected category
    Filtered = browse_DF[browse_DF['class name'].str.lower() == category.lower()]
    categories = sorted(browse_DF['class name'].dropna().unique())
    return render_template("index.html", items=Filtered.to_dict(orient='records'),
                           categories=categories,
                           match_msg=f"{len(Filtered)} items found in {category}",
                           active_category=category)

#------------------------------------ route to clothing item detail page -------------------------------------------------
@app.route('/item/<clothing_id>')
def item_detail(clothing_id):
    # this Fetches all data for the selected clothing item
    item_Data = raw_DF[raw_DF['clothing id'] == clothing_id]
    if item_Data.empty:
        return "Item not found", 404

    # To take basic info from the first row
    first_row = item_Data.iloc[0]
    title = first_row['clothes title']

    # Creating a dictionary of item info
    item_dict = {
        'clothing id': clothing_id,
        'clothes title': title,
        'class name': first_row['class name'],
        'clothes description': first_row.get('clothes description', '')
    }

    # All reviews are gathered for the same title (from CSV and submitted).
    matching_Items = raw_DF[raw_DF['clothes title'] == title]
    extra_reviews = [r for r in submitted_reviews if r.get('clothes_title') == title]
    extra_df = pd.DataFrame(extra_reviews) if extra_reviews else pd.DataFrame(columns=['title', 'desc', 'rating', 'label', 'item_id'])

    # Merging the CSV and user reviews for display
    All_reviews = pd.concat([
        extra_df.rename(columns={'desc': 'review text', 'label': 'recommended ind'}),
        matching_Items,
    ], ignore_index=True)

    # to Calculate the average rating for the item
    avg_Rating = pd.to_numeric(All_reviews['rating'], errors='coerce').mean()

    # Load all available images for the item
    prefix = title.lower().replace(' ', '_')
    image_dir = os.path.join("static", "images")
    image_files = []
    for i in range(1, 4):  # Look for _1, _2, _3 images because few clothing items have either 1 or 2 or 3 images with different angle pictures
        fname = f"{prefix}_{i}.jpg"
        if os.path.exists(os.path.join(image_dir, fname)):
            image_files.append(fname)
    if not image_files:
        image_files = ['default.jpg']  # Fallback image when the picture is not found or loaded 

    # Render item detail page with reviews and images
    return render_template("item.html", item=item_dict, images=image_files,
                           item_reviews=All_reviews.to_dict(orient='records'),
                           avg_rating=avg_Rating)

# --------------------------------Review submission page-----------------------------------------------------------
@app.route('/review/<clothing_id>', methods=['GET', 'POST'])
def review(clothing_id):
    Item_data = raw_DF[raw_DF['clothing id'] == clothing_id]
    if Item_data.empty:
        return "Item not found", 404

    item = Item_data.iloc[0].to_dict()

    if request.method == 'POST':
        # On review submission
        title = request.form['title']
        desc = request.form['review']
        rating = request.form['rating']
        combined = f"{title} {desc} rating {rating} star"

        # using ML model to predict recommendation
        predicted_label = predict_Review_label(combined)

        # Allowing the user to override the predicted result if desired
        user_Label = request.form.get('user_label')
        final_label = int(user_Label) if user_Label is not None else predicted_label

        # Saving the review to in-memory list
        submitted_reviews.append({
            'item_id': clothing_id,
            'clothes_title': item['clothes title'],
            'title': title,
            'desc': desc,
            'rating': rating,
            'label': final_label
        })

        # this is to Redirect back to the item detail page
        return redirect(url_for('item_detail', clothing_id=clothing_id))

    # showing default prediction on GET before form is submitted.
    combined_Text = f"{item['clothes title']} {item.get('clothes description', '')} rating unknown"
    predicted_label = predict_Review_label(combined_Text)

    # Render the review submission form
    return render_template("review.html", item=item, predicted_label=predicted_label)

#----------------------------All user-submitted reviews page----------------------------------------------------
@app.route('/reviews')
def reviews():
    return render_template("reviews.html", reviews=submitted_reviews)

#--------------------------------------AJAX route to predict recommendation live from frontend----------------------------------
@app.route('/predict', methods=['POST'])
def predict():
    content = request.get_json()
    text = content.get('text', '')
    label = predict_Review_label(text)
    return jsonify({'label': label})  # this returns predicted label as JSON format

# ------------------------------ to Start the app -------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
