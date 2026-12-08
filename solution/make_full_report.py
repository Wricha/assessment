from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


BASE = Path("/Users/richasingh/Downloads/assessment")


def table(document: Document, rows: list[list[str]]) -> None:
    t = document.add_table(rows=0, cols=len(rows[0]))
    t.style = "Light Shading Accent 1"
    for row in rows:
        cells = t.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value


def heading(document: Document, text: str) -> None:
    document.add_heading(text, level=1)


def main() -> None:
    train = pd.read_csv(BASE / "train-test.csv")
    validation = pd.read_csv(BASE / "validation.csv")
    metrics = json.loads((BASE / "validation_metrics.json").read_text())

    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    document.styles["Normal"].font.name = "Arial"
    document.styles["Normal"].font.size = Pt(10.5)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Freight Rate Prediction - Full Data Analysis")
    run.bold = True
    run.font.size = Pt(22)
    run.font.color.rgb = RGBColor(6, 74, 86)
    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run("Exploration, data quality, feature engineering, validation, and final outputs").italic = True

    heading(document, "1. Objective and data overview")
    document.add_paragraph(
        "The objective is to train a model on labeled freight loads, predict posted_rate for 12,000 future validation loads, complete the December chart input, and produce reproducible submission artifacts. The development data contains 48,000 labeled rows from January through October 2025. The validation data contains 12,000 rows from November and December 2025."
    )
    table(document, [
        ["Dataset", "Rows", "Date range", "Target"],
        ["Development / train", "48,000", "2025-01-01 to 2025-10-31", "posted_rate"],
        ["Final validation", "12,000", "2025-11-01 to 2025-12-31", "Hidden"],
        ["December chart inputs", "31", "2025-12-01 to 2025-12-31", "Hidden"],
    ])
    document.add_paragraph(
        "The columns describe pickup and delivery locations, coordinates, road distance, equipment, weight, date, market index, and quote signal. Equipment is consistent between development and validation: Dry Van, Reefer, and Flatbed."
    )

    heading(document, "2. Data-quality analysis")
    document.add_paragraph(
        "The data has no full-row duplicates, duplicate load IDs, unparseable dates, or invalid distance values. Distance is always positive. The primary quality issues are missing numeric values, negative weights, and unseen location categories in validation."
    )
    table(document, [
        ["Check", "Development", "Validation", "Decision"],
        ["Missing weight", "300", "165", "Impute with training median and preserve missing flag"],
        ["Missing market_index", "374", "249", "Median imputation and missing flag"],
        ["Negative weight", "292", "145", "Mark invalid, median-impute raw weight, preserve absolute weight and flag"],
        ["Invalid distance", "0", "0", "No correction required"],
        ["Duplicate load_id", "0", "0", "No correction required"],
        ["Invalid dates", "0", "0", "Parse as dates"],
    ])
    document.add_paragraph(
        "Negative weights are not physically plausible. The final pipeline does not treat them as real negative quantities: it records a negative-weight indicator, retains an absolute-weight feature, converts invalid raw weights to missing, and lets the numeric imputer replace them with the median."
    )

    heading(document, "3. Target and distance analysis")
    document.add_paragraph(
        "posted_rate is strongly variable: the minimum is approximately $57, the median is approximately $2,031, the mean is approximately $2,374, and the maximum is approximately $25,533. The mean being above the median reflects a small number of expensive loads."
    )
    document.add_paragraph(
        "RPM was calculated for analysis as posted_rate divided by distance. RPM decreases as distance increases, while short-haul loads can have high RPM but modest total rates. Approximate median RPM is 2.05 for Dry Van, 2.22 for Flatbed, and 2.31 for Reefer."
    )
    document.add_paragraph(
        "RPM is not used as a model input because it contains posted_rate and would cause target leakage. It is used only to understand outliers and rate-per-mile behavior."
    )

    heading(document, "4. Geographic and route analysis")
    document.add_paragraph(
        "Road distance is generally longer than straight-line geographic distance. Most analyzed routes have a road-to-geographic-distance ratio above 1.4. However, only a small number of extreme RPM observations overlap with high-detour routes, so geographic detour alone does not explain the high-rate cluster."
    )
    document.add_paragraph(
        "Validation introduces new pickup and delivery cities. Approximately 12% of validation rows touch an unseen city. The model therefore uses both categorical location/route features and numeric coordinates/distance. Unknown categorical values are ignored safely by OneHotEncoder(handle_unknown='ignore'), while geography allows generalization."
    )
    table(document, [
        ["Validation issue", "Finding", "Model response"],
        ["Unseen pickup cities", "8 identified", "Unknown-category handling plus coordinates"],
        ["Unseen delivery cities", "8 identified", "Unknown-category handling plus coordinates"],
        ["Unseen equipment", "None", "Equipment is one-hot encoded"],
        ["Missing December coordinates", "Chart inputs omit them", "Recover coordinates from city lookup"],
    ])

    heading(document, "5. Market and calendar analysis")
    document.add_paragraph(
        "Market conditions change over time. The market index rises through the spring, then declines toward October and remains lower in November and December. This shift means a random split can be optimistic, so the primary validation split is chronological."
    )
    table(document, [
        ["Period", "Average market_index", "Average posted_rate"],
        ["January", "0.927", "$2,256"],
        ["May", "1.301", "$2,422"],
        ["June", "1.280", "$2,497"],
        ["October", "0.958", "$2,379"],
        ["November validation", "0.919", "Hidden"],
        ["December validation", "0.935", "Hidden"],
    ])
    document.add_paragraph(
        "Weekday and day-of-month RPM patterns are small, generally around 2.15 to 2.20. Calendar features are included as supporting signals rather than treated as primary drivers."
    )

    heading(document, "6. Outlier analysis")
    document.add_paragraph(
        "RPM-based diagnostics identified 340 high-rate observations, 337 low-rate observations, and 47,323 normal observations. The low group has average RPM of approximately 0.64 and is dominated by lower total-rate loads. The high group has unusual rates, but its distance, weight, market index, quote signal, and equipment mix are broadly similar to normal rows."
    )
    document.add_paragraph(
        "This indicates that high-rate behavior is likely influenced by route-specific pricing or noise that is not fully explained by the available fields. High-rate rows were not removed from final training because doing so could systematically underpredict similar hidden validation loads."
    )

    heading(document, "7. Feature engineering and cleaning pipeline")
    document.add_paragraph(
        "The final feature pipeline uses raw numeric fields, pickup/delivery coordinates, distance, equipment, pickup, delivery, and a combined route category. It adds year, month, day, weekday, day-of-year, time trend, and annual sine/cosine seasonality."
    )
    document.add_paragraph(
        "Numeric features are median-imputed and standardized. Categorical features are most-frequent-imputed and one-hot encoded with unknown-category handling. The final model is a Ridge regression with alpha=300, selected for stable chronological MAE and robustness to correlated route/location indicators."
    )

    heading(document, "8. Validation design and results")
    document.add_paragraph(
        "The primary split trains on January through September and holds out October. This simulates the future-period prediction task. A seeded random 80/20 split is also reported as a secondary stability check."
    )
    table(document, [
        ["Split", "Train rows", "Valid rows", "MAE", "RMSE", "R²"],
        ["Chronological October", f"{metrics['time_holdout_october']['rows_train']:,}", f"{metrics['time_holdout_october']['rows_valid']:,}", f"${metrics['time_holdout_october']['mae']:,.2f}", f"${metrics['time_holdout_october']['rmse']:,.2f}", f"{metrics['time_holdout_october']['r2']:.3f}"],
        ["Random 20%", f"{metrics['random_holdout_20_percent']['rows_train']:,}", f"{metrics['random_holdout_20_percent']['rows_valid']:,}", f"${metrics['random_holdout_20_percent']['mae']:,.2f}", f"${metrics['random_holdout_20_percent']['rmse']:,.2f}", f"{metrics['random_holdout_20_percent']['r2']:.3f}"],
    ])
    document.add_paragraph(
        "The chronological MAE of approximately $138.49 is about 5.8% of the average training rate. RMSE is much higher because a small number of extreme-rate loads create large squared errors. After model selection, the final model is refit on all 48,000 labeled rows."
    )

    heading(document, "9. Final outputs and reproducibility")
    document.add_paragraph(
        "The final model predicts every validation load and writes validation_predictions.csv with exactly load_id,predicted_rate. It also fills both December chart filename variants, and the provided scorer validates all 12,000 validation predictions and all 31 December rows."
    )
    document.add_paragraph(
        "The implementation is in solution/solution.py. Dependencies are in solution/requirements.txt, run instructions are in solution/README.md, and the Loom outline is in loom_talking_points.md."
    )
    chart = BASE / "scorer_results" / "candidate_december.png"
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(chart), width=Inches(6.7))
    caption = document.add_paragraph("Figure 1. December 2025 prediction chart generated by the provided scorer.")
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.runs[0].italic = True

    heading(document, "10. Limitations")
    document.add_paragraph(
        "The hidden November and December posted rates are unavailable, so local validation cannot guarantee final Spotter performance. The chronological holdout is the most relevant local estimate. Route-specific effects, unseen locations, and extreme outliers remain the main sources of uncertainty."
    )

    output = BASE / "freight_rate_full_analysis_report.docx"
    document.save(output)
    print(output)


if __name__ == "__main__":
    main()
