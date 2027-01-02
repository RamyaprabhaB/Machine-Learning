# Insurance Charges Prediction

Predicts medical insurance charges from a person's details using linear regression.

## Dataset

[insurance.csv](https://raw.githubusercontent.com/AkarshVyas/Machine-Learning-Part-1/main/insurance.csv): 1,338 rows and 7 columns, with no missing values.

| Column | Description |
|---|---|
| `age` | Age in years |
| `sex` | Male or female |
| `bmi` | Body mass index |
| `children` | Number of children |
| `smoker` | Yes or no |
| `region` | US region (northeast, northwest, southeast, southwest) |
| `charges` | Insurance charges (target) |

## Workflow

1. **EDA:** summary statistics, histograms, count plots, box plots and a correlation heatmap
2. **Cleaning:** removed duplicate rows and encoded `sex` and `smoker` as 0/1
3. **Feature engineering:** one-hot encoded `region` and added BMI categories
4. **Scaling:** standardised `age`, `bmi` and `children`
5. **Modelling:** linear regression with an 80/20 train-test split (`random_state=42`)

**Features used:** `age`, `is_female`, `bmi`, `children`, `is_smoker`, `region_southeast`, `bmi_category_Obese`

## Result

| Metric (test set) | Value |
|---|---|
| Adjusted R² | 0.799 |

## Tech stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## How to run

Open the `.ipynb` file in Google Colab or Jupyter and run all cells in order. The dataset loads from the URL above, so no download is needed.

## Limitations and next steps

- The scaler is fitted on the full data before the train-test split. It should be fitted on the training set only.
- Converting the data to integers truncates `bmi` and `charges`, which happens before the BMI categories are created.
- Only one model and one split are evaluated. Adding MAE, RMSE, cross-validation and a comparison with tree-based models would give a stronger picture.
