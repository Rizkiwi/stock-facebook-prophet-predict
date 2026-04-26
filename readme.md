# 📊 Sales Forecasting & Analytics Dashboard

A modern **interactive sales dashboard & forecasting tool** built with **Streamlit**, **Plotly**, and **Facebook Prophet**.
Project ini memungkinkan analisis data penjualan sekaligus prediksi masa depan secara visual dan intuitif.

---

## 🚀 Features

### 📈 Dashboard Analytics

* KPI utama:

  * Total Sales
  * Total Orders
  * Total Profit
  * Profit Margin
* Visualisasi interaktif:

  * Monthly Sales Trend
  * Sales by Category (Pie Chart)
  * Sales & Profit by Region
  * Profit by Sub-Category
  * Sales Heatmap (Year × Month)
  * Top 10 Products

---

### 🔮 Forecasting (Machine Learning)

* Prediksi penjualan menggunakan **Facebook Prophet**
* Support forecasting berdasarkan:

  * Overall
  * Category
  * Region
  * Segment
* Confidence Interval (95%)
* Visualisasi:

  * Actual vs Predicted
  * Trend & Seasonality
* 🚨 Smart Alert:

  * Notifikasi jika prediksi turun signifikan

---

## 🧠 Tech Stack

* **Python**
* **Streamlit** → UI dashboard
* **Plotly** → visualisasi interaktif
* **Pandas & NumPy** → data processing
* **Facebook Prophet** → forecasting model

---

## 📂 Dataset

Project ini menggunakan dataset retail **Superstore** yang berisi data transaksi penjualan.

📊 **Sumber Dataset (Kaggle):**
👉 https://www.kaggle.com/datasets/vivek468/superstore-dataset-final

### 📌 Kolom Utama:

* `Order Date`
* `Sales`
* `Profit`
* `Category`
* `Region`
* `Segment`
* `Product Name`

### 📥 Cara Penggunaan:

* Gunakan file default:

  * `Sample_-_Superstore.csv`
* Atau upload dataset CSV sendiri melalui sidebar aplikasi

⚠️ Pastikan dataset memiliki struktur kolom yang sesuai agar aplikasi dapat berjalan dengan baik.

## ⚙️ Installation & Setup

### 1. Clone Repository

```bash
git clone https://github.com/Rizkiwi/stock-facebook-prophet-predict.git
cd stock-facebook-prophet-predict
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Mac/Linux:**

```bash
source venv/bin/activate
```

---

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 5. Run App

```bash
streamlit run app.py
```

---

## 🖥️ Preview

### Dashboard

* Insight penjualan real-time
* Filtering data interaktif

### Forecasting

* Prediksi penjualan masa depan
* Analisis tren & seasonality

---

## 🎯 Use Case

Project ini cocok untuk:

* 📊 Data Analyst (portofolio)
* 📈 Business Intelligence
* 🛒 Retail analytics
* 🔮 Demand forecasting

---

## 📌 Highlights

* UI modern (blue-white theme)
* Fully interactive
* End-to-end pipeline:

  * Data → Analysis → Forecast → Insight
* Siap jadi **portfolio project Data Analyst / Data Scientist**

---

## 👨‍💻 Author

**Rizki Widianto**

---

## ⭐ Notes

* Jangan commit folder `venv/` ke repository
* Gunakan `.gitignore` untuk menjaga repo tetap clean
* Dataset bisa diganti sesuai kebutuhan

---

## 📬 Future Improvements

* Model comparison (ARIMA, LSTM)
* Export hasil forecast ke CSV
* Deployment ke Streamlit Cloud / HuggingFace Spaces
* Auto anomaly detection

---

💡 *Feel free to fork & improve this project!*
