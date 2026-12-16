
# 🛍️ Shopper Spectrum
### Customer Segmentation and Product Recommendations in E-Commerce

Shopper Spectrum is a machine learning-based e-commerce analytics application that helps businesses understand customer purchasing behaviour and discover relevant product recommendations.

The project combines **RFM Analysis, K-Means Clustering, and Item-Based Collaborative Filtering** into an interactive Streamlit application.

## ✨ Features

### 1. Customer Segmentation
- Uses Recency, Frequency and Monetary (RFM) analysis.
- Applies log transformation and feature standardization.
- Uses K-Means clustering to classify customers into four segments:
  - High-Value
  - Regular
  - Occasional
  - At-Risk
- Predicts customer segments based on user-provided RFM values.

### 2. Product Recommendation
- Implements item-based collaborative filtering.
- Uses customer-product purchase patterns.
- Calculates product similarity using cosine similarity.
- Recommends the top 5 similar products.
- Handles invalid product names and empty inputs.

## 🛠️ Tech Stack

- Python
- Pandas and NumPy
- Scikit-learn
- SciPy
- Matplotlib and Seaborn
- Streamlit
- Joblib


## 📁 Repository Structure

```text
Shopper-Spectrum/
│
├── .streamlit/
│   └── config.toml
│
├── models/
│   ├── kmeans_model.pkl
│   ├── rfm_scaler.pkl
│   ├── cluster_labels.json
│   ├── product_similarity.npy
│   └── product_names.json
│
├── app.py
├── requirements.txt
└── README.md
```

## 📦 Supporting Files

The `models/` directory contains the pre-trained models and supporting files required by the application:

| File | Purpose |
|---|---|
| `kmeans_model.pkl` | Trained K-Means clustering model |
| `rfm_scaler.pkl` | Standardizes customer RFM features |
| `cluster_labels.json` | Maps cluster IDs to customer segments |
| `product_similarity.npy` | Stores the precomputed product similarity matrix |
| `product_names.json` | Stores product names for recommendations |

The `.streamlit/` directory contains the Streamlit application configuration.

The original dataset, cleaned datasets, RFM analysis outputs and project visualizations are maintained separately in Google Drive.

**Access the complete project files and datasets:**

[Google Drive – Shopper Spectrum](https://drive.google.com/drive/folders/1xKyFPQWCP1ebDThOlm0m-VuFl4zQ2Tbg?usp=sharing)


Make sure the files are downloaded and placed in the model directory expected by `app.py` before running the application.

## ⚙️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Shopper-Spectrum.git
cd Shopper-Spectrum
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add supporting model files

Download the required model files from the Google Drive link above and place them in the directory expected by the application.

### 4. Launch the application

```bash
streamlit run app.py
```

The application will open in your browser at:

`http://localhost:8501`

## 📊 Project Highlights

- 391,150 cleaned transaction records.
- 4,334 unique customers analysed.
- Four customer segments identified.
- Top 20% of customers contributed approximately 74.6% of total revenue.
- Product recommendations generated using cosine similarity.
- Interactive application for customer segmentation and product discovery.

## 👩‍💻 Author

**Rachana F Patil**

Computer Science and Engineering

[GitHub](https://github.com/YOUR_USERNAME)

---

*Shopper Spectrum — Turning e-commerce data into actionable customer insights.*
