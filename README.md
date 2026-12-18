# Predicting Egypt's Fertilizer Trade Value from FAOSTAT Product Data

Course project for AI-2 Projects 2026, Department of Artificial Intelligence, Mansoura University.

## Research question

Given the product, the direction of trade, the calendar year and the tonnage, how closely can the recorded trade value of Egypt's fertilizer trade be reproduced? The study fits a Linear Regression and a Decision Tree to 700 product-year records, holds out the last three years, and reports both against a baseline that always predicts the training mean.

## Dataset

`data/egy_faostat_fertilizers_by_product.csv`, from the **Fertilizers by Product** domain of FAOSTAT:

https://www.fao.org/faostat/en/#data/RFB

- Published by the Food and Agriculture Organization of the United Nations, licence CC BY 4.0, free to use with attribution.
- 1,616 rows and 15 columns, one row per product, year and element.
- 22 fertilizer products, 2002 to 2024, six elements: production, agricultural use, import quantity, import value, export quantity and export value.
- Quantities in tonnes, values in thousand US dollars.
- No missing values and no duplicate rows.

The CSV is included here so the script runs as it stands. If you reuse the data, cite FAO as the source under the same CC BY 4.0 terms.

## Method

The six elements are pivoted into columns, so each product and year becomes one row. A row enters the model only when a quantity and a value exist for the same direction of trade: import quantity is paired with import value, export quantity with export value, and the two blocks are stacked. That leaves 700 rows, 372 import and 328 export.

Four predictors: `Year`, `Item`, `Trade_Type` and `Quantity`. Target: `Trade_Value`, in thousand US dollars.

The split follows the calendar, not chance. Rows from 2002 to 2021 train the models (602 rows); rows from 2022 to 2024 test them (98 rows). Nothing is shuffled, so no test year appears in training.

Two estimators, both inside a scikit-learn Pipeline with the preprocessing fitted on the training rows only:

- Linear Regression, default settings.
- Decision Tree, `max_depth=5`, `random_state=42`.

Predictions from both are clipped at zero with `np.maximum(pred, 0)`. A third reference point is the training-mean baseline. Accuracy is measured with MAE, RMSE and R² on the 98 test rows, and the better of the two learned models by MAE is saved with joblib.

## Result

| Model | MAE (thousand USD) | RMSE (thousand USD) | R² |
| --- | --- | --- | --- |
| Decision Tree (max_depth = 5) | 40,203.77 | 114,668.69 | 0.8862 |
| Linear Regression | 62,624.82 | 203,873.31 | 0.6402 |
| Training-mean baseline | 116,788.61 | 347,841.05 | -0.0473 |

The Decision Tree wins on all three metrics. Its median absolute error is 3,158.85, under a tenth of its mean, so the pooled figures are carried by a handful of large export rows: export rows miss by 71,674.61 on average against 8,732.94 for imports, and the five worst rows hold 46.3% of the total absolute error.

Tonnage does almost all of the work. `Quantity` takes 0.9590 of the tree's impurity-based importance, `Year` 0.0269 and the urea indicator 0.0101, with the other 22 encoded features sharing 0.0029. The tree has learned a value-per-tonne map, which is why it fits well and why the 2021 to 2023 price shock is missed.

That is also the main limit: quantity is recorded in the same year as the value, so the task is concurrent reconstruction rather than forecasting. The paper states this and the other limitations in Section 7.

## How to reproduce

1. Clone the repository.
2. Install the dependencies: `pip install pandas numpy scikit-learn matplotlib joblib`
3. Run the script from the repository root:

```
python fertilizer_trade_value.py
```

It reads `data/egy_faostat_fertilizers_by_product.csv` and prints every number in the paper: file shape, pivot and modelling row counts, split sizes, the metric table, the error breakdown by trade direction and year, the five worst rows and the feature importances. It writes `outputs/fig1_trade_series.png`, `outputs/fig2_actual_vs_predicted.png` and `outputs/best_model.joblib`.

`random_state=42` is fixed on the Decision Tree, so the figures in Table 3, Table 4 and Table 5 of the paper come back unchanged. Use `--csv` to point at another copy of the file.

## Files

- `fertilizer_trade_value.py`: the script that produces every number and both figures in the paper.
- `data/egy_faostat_fertilizers_by_product.csv`: the FAOSTAT extract the analysis runs on.
- `Egypt_Fertilizer_Trade_Value_Paper.pdf`: the paper. A Word version is in `Egypt_Fertilizer_Trade_Value_Paper.docx`.
- `Egypt_Fertilizer_Trade_Value_Presentation.pdf`: the ten-slide project presentation. A PowerPoint version is in `Egypt_Fertilizer_Trade_Value_Presentation.pptx`.
