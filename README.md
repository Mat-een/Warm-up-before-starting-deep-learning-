# Tehran House Price Prediction

A practice machine learning project that predicts house prices in Tehran from basic property features, using linear regression.

## Dataset

`housePrice.csv` contains 3,479 listings with 8 columns.

| Column | Description |
|---|---|
| `Area` | Area in square meters |
| `Room` | Number of rooms |
| `Parking` | Has parking |
| `Warehouse` | Has a storage room |
| `Elevator` | Has an elevator |
| `Address` | Neighborhood |
| `Price` | Price in Toman (target) |
| `Price(USD)` | Price in US dollars (excluded from features, as it is derived from the target) |

## Workflow

1. **Cleaning:** convert `Area` to numeric and drop rows with missing values (23 rows have no `Address`).
2. **Exploration:** pie charts for the amenities and box plots for area and price.
3. **Outlier removal:** IQR method on `Area` and `Price`.
4. **Encoding:** one-hot encoding for `Address`.
5. **Modeling:** 80/20 train/test split and linear regression.
6. **Evaluation:** R² and mean absolute error on the test set.

## Results

| Metric | Test set |
|---|---|
| R² | 0.833 |
| MAE (Toman) | about 751 million |

With 5-fold cross-validation, the mean R² is about 0.845.

## How to run

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook house_price__ML_.ipynb
```

Place `housePrice.csv` in the same folder as the notebook.

## Limitations and next steps

- Features such as building age and floor are not included.
- Prices are skewed, so predicting `log(Price)` is worth trying.
- Compare with tree-based models such as Random Forest and Gradient Boosting.
