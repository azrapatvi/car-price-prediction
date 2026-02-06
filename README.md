# 🚗 Car Price Prediction using Machine Learning

This project predicts the **selling price of a used car** using machine learning.  
The dataset is already structured, and the main focus of this project is **feature preprocessing, model training, and deployment using Streamlit**.

---

## 📌 Dataset Features

The dataset contains the following columns:

- brand
- model
- vehicle_age
- km_driven
- seller_type
- fuel_type
- transmission_type
- mileage
- engine
- max_power
- seats

Example row:
```
Maruti | Alto | 4 | 25000 | Individual | Petrol | Manual | 20 | 796 | 46 | 5
```
---

## 🧠 Work Done in Jupyter Notebook (`.ipynb`)

### 1️⃣ Data Loading & Validation
- Loaded the structured dataset
- Verified column names, data types, and value ranges
- Ensured numerical features were ready for modeling

---

### 2️⃣ Feature Separation
- Identified numerical and categorical features
- Prepared features required for price prediction

---

### 3️⃣ Encoding Strategy (IMPORTANT)
- Applied **Label Encoding ONLY on:**
  - `brand`
  - `model`
- Stored encoders using `pickle` for reuse during prediction
- Handled unseen brands/models safely by assigning fallback values

> ⚠️ Other categorical features (`fuel_type`, `seller_type`, `transmission_type`)  
> are **handled inside the preprocessing pipeline**, not manually label encoded.

---

### 4️⃣ Preprocessing Pipeline
- Built a preprocessing pipeline using **Scikit-learn**
- Pipeline handles:
  - Scaling of numerical features
  - Transformation of remaining categorical features
- Saved pipeline as `preprocessor.pkl`

---

### 5️⃣ Model Training & Evaluation
- Trained a regression model to predict car prices
- Evaluated performance using:
  - R² Score
  - MAE
  - MSE
- Saved trained model as `model.pkl`

---

## 🖥️ Streamlit Application (`main.py`)

- Built an interactive web app using **Streamlit**
- Users input car details through a form
- Workflow during prediction:
  1. Brand & model encoded using saved encoders
  2. Data passed through preprocessing pipeline
  3. Model predicts car price
- Output displayed in **Indian Rupee (₹) format**

---

## 🛠️ Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Streamlit
- Pickle

---

## 📁 Project Structure
