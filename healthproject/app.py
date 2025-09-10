import streamlit as st
import torch
import clip
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt

# Load CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# Load nutrition dataset
@st.cache_data
def load_data():
    file_path = "nutrients_csvfile.csv"  # keep CSV in the same folder
    df = pd.read_csv(file_path)
    return df

nutrition_db = load_data()
candidate_labels = nutrition_db["Food"].dropna().astype(str).tolist()

# Prediction function
def predict_ingredients(image, candidate_labels):
    image = preprocess(image).unsqueeze(0).to(device)
    text = clip.tokenize(candidate_labels).to(device)

    with torch.no_grad():
        image_features = model.encode_image(image)
        text_features = model.encode_text(text)
        logits_per_image, _ = model(image, text)
        probs = logits_per_image.softmax(dim=-1).cpu().numpy()

    ranked = sorted(zip(candidate_labels, probs[0]), key=lambda x: -x[1])
    return ranked[:5]

# Nutrition lookup
def get_nutrition(ingredients):
    result = []
    for ing in ingredients:
        row = nutrition_db[nutrition_db["Food"].str.lower() == ing.lower()]
        if not row.empty:
            result.append(row.to_dict(orient="records")[0])
    return result

# Recipe suggestion
recipes = {
    "Chicken Rice Bowl": ["chicken", "rice", "broccoli"],
    "Apple Omelette": ["egg", "apple"],
    "Milk Rice Pudding": ["rice", "milk"]
}

def suggest_recipes(ingredients):
    scores = {}
    for recipe, items in recipes.items():
        score = len(set(ingredients) & set(items)) / len(items)
        scores[recipe] = score
    return sorted(scores.items(), key=lambda x: -x[1])

# --- Streamlit App ---
st.title("🥗 AI Food Nutrition & Recipe Assistant")
st.write("Upload a food image, and the app will detect ingredients, show nutrition info, and suggest recipes!")

uploaded_file = st.file_uploader("📂 Upload a food image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Food Image", use_container_width=True)

    # Predictions
    predicted = predict_ingredients(img, candidate_labels)
    st.subheader("🥗 Predicted Ingredients (Top 5)")
    for ing, prob in predicted:
        st.write(f"- **{ing}** ({prob:.2%})")

    # Nutrition Info
    nutrition = get_nutrition([x[0] for x in predicted])
    if nutrition:
        df_nutrition = pd.DataFrame(nutrition)
        st.subheader("🍎 Nutrition Info (per ingredient)")
        st.dataframe(df_nutrition)

        # Healthiness Check
        df_nutrition['Calories'] = pd.to_numeric(df_nutrition['Calories'], errors='coerce').fillna(0)
        df_nutrition['Fat'] = pd.to_numeric(df_nutrition['Fat'], errors='coerce').fillna(0)
        df_nutrition['Protein'] = pd.to_numeric(df_nutrition['Protein'], errors='coerce').fillna(0)
        df_nutrition['Carbs'] = pd.to_numeric(df_nutrition['Carbs'], errors='coerce').fillna(0)

        total_cal = df_nutrition["Calories"].sum()
        total_fat = df_nutrition["Fat"].sum()
        total_protein = df_nutrition["Protein"].sum()
        total_carbs = df_nutrition["Carbs"].sum()

        st.subheader("❤️ Healthiness Check")
        st.write(f"**Calories:** {total_cal:.0f} kcal")
        st.write(f"**Protein:** {total_protein:.1f} g, **Carbs:** {total_carbs:.1f} g, **Fat:** {total_fat:.1f} g")

        if total_cal < 1600 and total_fat < 70 and total_protein >= 50:
            st.success("✅ This looks like a Healthy meal!")
        else:
            st.warning("⚠️ This meal may not be Healthy overall.")

        # Pie Chart
        macros = [total_protein*4, total_carbs*4, total_fat*9]
        labels = ["Protein", "Carbs", "Fat"]
        fig, ax = plt.subplots()
        ax.pie(macros, labels=labels, autopct='%1.1f%%', startangle=90)
        ax.set_title("Macronutrient Breakdown (Calories)")
        st.pyplot(fig)

    # Recipe Suggestions
    recipes_ranked = suggest_recipes([x[0] for x in predicted])
    st.subheader("📖 Suggested Recipes")
    for recipe, score in recipes_ranked:
        st.write(f"- {recipe} (Match: {score*100:.1f}%)")
