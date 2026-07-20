# Real Estate Price Predictor

End-to-end ML product: **Linear Regression trained from scratch with Batch Gradient
Descent** on the California Housing Prices dataset, served through a Streamlit web app.

## Files

| File | Purpose |
|---|---|
| `real_estate_price_predictor.ipynb` | Colab notebook — load data, clean/engineer features, train the from-scratch GD model, evaluate, save `model.pkl` |
| `app.py` | Streamlit frontend — loads `model.pkl`, takes district inputs, predicts median house value, shows a location map |
| `requirements.txt` | Python dependencies for the app |
| `model.pkl` | **You generate this** by running the notebook (not included here) |

## Step 1 — Train the model in Colab

1. Upload `real_estate_price_predictor.ipynb` to [Google Colab](https://colab.research.google.com).
2. Run all cells top to bottom (Runtime → Run all).
   - The dataset (California Housing Prices, ~20,640 rows) loads automatically from a public CSV mirror — no Kaggle account needed.
   - A commented-out cell shows how to pull the same dataset from Kaggle (`camnugent/california-housing-prices`) if you'd prefer that route.
3. The notebook handles missing values (`total_bedrooms` has ~207 NaNs), engineers three ratio features (`rooms_per_household`, `bedrooms_per_room`, `population_per_household`), one-hot encodes `ocean_proximity`, then trains the from-scratch gradient descent model.
4. The last cells save `model.pkl` and trigger a browser download. Save it into this project folder, next to `app.py`.

## Step 2 — Run the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`).

## Step 3 — Deploy for free (Streamlit Community Cloud)

1. Push these files to a new GitHub repo:
   ```
   app.py
   requirements.txt
   model.pkl
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
3. **New app** → pick your repo/branch → main file path `app.py` → **Deploy**.
4. You'll get a public URL like `https://your-app-name.streamlit.app`. Pushes to the repo auto-redeploy.

### Alternative deployment options
- **Hugging Face Spaces** (Streamlit SDK) — also free.
- **Render / Railway** — start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

## Model details

- Features: `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income`, engineered ratios (`rooms_per_household`, `bedrooms_per_room`, `population_per_household`), one-hot `ocean_proximity`
- Target: `median_house_value` (USD, district-level median)
- Preprocessing: median imputation for missing `total_bedrooms` (fit on train split only), standardization (zero mean, unit variance)
- Model: Linear Regression via Batch Gradient Descent implemented from scratch in NumPy (sklearn used only as a sanity-check comparison in the notebook, not for the shipped model)
- Typical performance on the held-out test set: R² ≈ 0.63–0.66. Linear regression has a real ceiling here — price is driven by strongly nonlinear location effects (coastal clustering, city proximity) that a straight line can't fully capture.

## Ideas to extend this later
- Add polynomial/interaction terms (e.g. `latitude × longitude` clusters) or switch to a tree-based model to see how much the nonlinear location signal is worth
- Bucket latitude/longitude into named regions (SF Bay Area, LA, etc.) as an additional categorical feature
- Add regularization (Ridge/Lasso) and compare against the plain model
- Log-transform `median_house_value` before training (right-skewed target) and compare error metrics
