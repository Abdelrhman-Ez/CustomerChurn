from __future__ import annotations

import csv
import html
import json
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "telco_original.csv"
MODEL_PATH = ROOT / "ai" / "model" / "model.joblib"
RESULTS = ROOT / "results"


def write_csv(path: Path, headers: list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)


def svg_text(x: int, y: int, value: str, size: int = 18, fill: str = "#292333") -> str:
    return (
        f'<text x="{x}" y="{y}" font-family="Tajawal, Arial, sans-serif" '
        f'font-size="{size}" fill="{fill}">{html.escape(value)}</text>'
    )


def save_target_chart(counts: pd.Series, total: int) -> None:
    width, height = 760, 420
    max_value = int(counts.max())
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        svg_text(36, 42, "توزيع الفئة المستهدفة Churn", 24),
    ]
    for index, label in enumerate(["No", "Yes"]):
        count = int(counts.get(label, 0))
        percentage = count * 100 / total
        y = 110 + index * 125
        bar_width = round(470 * count / max_value)
        color = "#8E44AD" if label == "Yes" else "#5B2C91"
        parts.extend(
            [
                svg_text(36, y + 28, label, 20),
                f'<rect x="110" y="{y}" width="{bar_width}" height="48" rx="8" fill="{color}"/>',
                svg_text(600, y + 21, f"{count:,} ({percentage:.2f}%)", 18),
            ]
        )
    parts.append("</svg>")
    (RESULTS / "target_distribution.svg").write_text("\n".join(parts), encoding="utf-8")


def save_metrics_chart(metrics: dict[str, object]) -> None:
    values = [
        ("Accuracy", float(metrics["accuracy"])),
        ("Precision", float(metrics["precision"])),
        ("Recall", float(metrics["recall"])),
        ("F1-score", float(metrics["f1"])),
        ("ROC-AUC", float(metrics["roc_auc"]) * 100),
    ]
    width, height = 820, 470
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        svg_text(32, 40, "نتائج الاختبار — النسبة المئوية", 24),
    ]
    for index, (label, value) in enumerate(values):
        y = 88 + index * 72
        bar_width = round(540 * value / 100)
        parts.extend(
            [
                svg_text(32, y + 25, label, 18),
                '<rect x="190" y="{}" width="540" height="34" rx="7" fill="#F1E8F8"/>'.format(y),
                f'<rect x="190" y="{y}" width="{bar_width}" height="34" rx="7" fill="#5B2C91"/>',
                svg_text(745, y + 25, f"{value:.1f}%", 17),
            ]
        )
    parts.append("</svg>")
    (RESULTS / "evaluation_metrics.svg").write_text("\n".join(parts), encoding="utf-8")


def save_confusion_chart(matrix: list[list[int]]) -> None:
    width, height = 620, 430
    cells = [
        ("TN · No → No", matrix[0][0], 165, 145),
        ("FP · No → Yes", matrix[0][1], 355, 145),
        ("FN · Yes → No", matrix[1][0], 165, 265),
        ("TP · Yes → Yes", matrix[1][1], 355, 265),
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        svg_text(28, 38, "Confusion Matrix · ترتيب الفئات [No, Yes]", 21),
    ]
    for label, count, x, y in cells:
        color = "#F1E8F8" if "TN" in label or "TP" in label else "#FFFFFF"
        parts.extend(
            [
                f'<rect x="{x}" y="{y}" width="170" height="95" rx="12" fill="{color}" '
                'stroke="#DDD2E8" stroke-width="2"/>',
                svg_text(x + 12, y + 32, label, 15),
                svg_text(x + 70, y + 72, str(count), 26, "#5B2C91"),
            ]
        )
    parts.append("</svg>")
    (RESULTS / "confusion_matrix.svg").write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA_PATH)
    model_payload = joblib.load(MODEL_PATH)
    metrics = model_payload["metrics"]
    total_rows, total_columns = frame.shape
    duplicates = int(frame.duplicated().sum())
    missing_total = int(frame.isna().sum().sum())
    churn_counts = frame["Churn"].value_counts().reindex(["No", "Yes"], fill_value=0)

    summary = [
        ["rows", total_rows],
        ["columns", total_columns],
        ["duplicate_rows", duplicates],
        ["missing_cells", missing_total],
        ["training_rows", metrics["n_train"]],
        ["testing_rows", metrics["n_test"]],
        ["training_features", 18],
        ["encoded_features", len(model_payload["pipe"].named_steps["pre"].get_feature_names_out())],
    ]
    write_csv(RESULTS / "dataset_summary.csv", ["item", "value"], summary)

    missing_rows = [[column, int(count)] for column, count in frame.isna().sum().items()]
    write_csv(RESULTS / "missing_values.csv", ["column", "missing_count"], missing_rows)

    target_rows = [
        [label, int(count), round(int(count) * 100 / total_rows, 2)]
        for label, count in churn_counts.items()
    ]
    write_csv(RESULTS / "target_distribution.csv", ["Churn", "count", "percent"], target_rows)

    numeric_columns = [
        column
        for column in ["SeniorCitizen", "tenure", "MonthlyCharges"]
        if column in frame.columns
    ]
    numeric = frame[numeric_columns].apply(pd.to_numeric, errors="coerce").describe().T
    numeric.to_csv(RESULTS / "numeric_summary.csv", encoding="utf-8-sig")

    contract = pd.crosstab(frame["Contract"], frame["Churn"]).reindex(
        columns=["No", "Yes"], fill_value=0
    )
    contract_rows = []
    for name, row in contract.iterrows():
        count = int(row.sum())
        yes = int(row["Yes"])
        contract_rows.append([name, int(row["No"]), yes, count, round(100 * yes / count, 2)])
    write_csv(
        RESULTS / "churn_by_contract.csv",
        ["Contract", "No", "Yes", "total", "churn_percent"],
        contract_rows,
    )

    confusion = metrics["confusion_matrix"]
    write_csv(
        RESULTS / "confusion_matrix.csv",
        ["actual", "predicted", "count"],
        [
            ["No", "No", confusion[0][0]],
            ["No", "Yes", confusion[0][1]],
            ["Yes", "No", confusion[1][0]],
            ["Yes", "Yes", confusion[1][1]],
        ],
    )
    (RESULTS / "model_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )

    save_target_chart(churn_counts, total_rows)
    save_metrics_chart(metrics)
    save_confusion_chart(confusion)

    no_count = int(churn_counts["No"])
    yes_count = int(churn_counts["Yes"])
    report = f"""# ملخص EDA ونتائج النموذج

## الملف والهدف

- الأبعاد: **{total_rows:,} صفًا × {total_columns} عمودًا**.
- الصفوف المكررة بالكامل: **{duplicates:,}**.
- الخلايا الفارغة وفق قراءة pandas: **{missing_total:,}**.
- `Churn=No`: **{no_count:,} ({no_count * 100 / total_rows:.2f}%)**.
- `Churn=Yes`: **{yes_count:,} ({yes_count * 100 / total_rows:.2f}%)**.
- توزيع الفئات غير متوازن؛ لذلك لا تكفي Accuracy منفردة للحكم على الأداء.

![توزيع الفئة](target_distribution.svg)

## تقسيم البيانات والمنهج

التقسيم الفعلي في `ai/train.py` عشوائي بنسبة 80/20 وبذرة 42: {metrics['n_train']:,} صف تدريب و{metrics['n_test']:,} صف اختبار، من دون `stratify`. يستبعد الكود `customerID` و`TotalCharges`، ويستخدم 18 خاصية. يطبق `NotebookPreprocessor` ترميزًا ثنائيًا لأربعة أعمدة وترميزًا One-Hot لأحد عشر عمودًا فئويًا؛ الناتج **{len(model_payload['pipe'].named_steps['pre'].get_feature_names_out())} خاصية**. ويُطبَّق SMOTE داخل Pipeline التدريب، لا على مجموعة الاختبار.

## مقاييس الاختبار المعاد إنتاجها

| المقياس | القيمة |
|---|---:|
| Training accuracy | {metrics['train_accuracy']:.2f}% |
| Test accuracy | {metrics['accuracy']:.2f}% |
| Precision | {metrics['precision']:.1f}% |
| Recall | {metrics['recall']:.1f}% |
| F1-score | {metrics['f1']:.1f}% |
| ROC-AUC | {metrics['roc_auc']:.3f} |

![مقاييس الاختبار](evaluation_metrics.svg)

مصفوفة الالتباس بترتيب `[No, Yes]` للصفوف والأعمدة: `[[{confusion[0][0]}, {confusion[0][1]}], [{confusion[1][0]}, {confusion[1][1]}]]`. أي إن النموذج صنف {confusion[1][1]} حالة تسرب صحيحة، وفوّت {confusion[1][0]} حالة تسرب في مجموعة الاختبار.

![مصفوفة الالتباس](confusion_matrix.svg)

## EDA إضافي

راجع `numeric_summary.csv` لوصف `SeniorCitizen`, `tenure`, و`MonthlyCharges`، و`churn_by_contract.csv` لمعدلات التسرب المحسوبة من الملف نفسه، و`missing_values.csv` لفحص النواقص حسب العمود.

## تفسير وحدود

هذه نتيجة تقسيم واحد وليست تقييمًا خارجيًا أو تحققًا متقاطعًا، ولا توجد مقارنة فعلية بنموذج ثانٍ. الارتباطات الوصفية حسب العقد لا تثبت السببية. مصدر الملف وترخيصه غير موثقين ضمن المشروع، كما أن سبب استبعاد `TotalCharges` غير موثق.
"""
    (RESULTS / "EDA_RESULTS_AR.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
