import csv
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix

from src.predict import DishPredictor


def main() -> None:
    project_root = Path(__file__).resolve().parent
    split_path = project_root / "data" / "splits" / "test.csv"
    with split_path.open("r", encoding="utf-8-sig", newline="") as file:
        test_items = list(csv.DictReader(file))

    predictor = DishPredictor()
    if predictor.is_demo_mode:
        raise RuntimeError("The production model is not available for evaluation.")

    class_to_idx = {
        class_name: index for index, class_name in predictor.idx_to_class.items()
    }
    labels = list(range(len(class_to_idx)))
    class_names = [predictor.idx_to_class[index] for index in labels]
    y_true = []
    y_pred = []
    misclassifications = []

    for count, item in enumerate(test_items, start=1):
        image_path = Path(item["path"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Test image not found: {image_path}")

        result = predictor.predict(image_path)
        if not result.get("success"):
            raise RuntimeError(
                f"Prediction failed for {image_path.name}: {result.get('error')}"
            )

        actual_index = int(item["label"])
        predicted_class = result["dish_key"]
        if actual_index not in predictor.idx_to_class:
            raise ValueError(f"Unknown test label: {actual_index}")
        if predicted_class not in class_to_idx:
            raise ValueError(f"Unknown predicted class: {predicted_class}")

        predicted_index = class_to_idx[predicted_class]
        y_true.append(actual_index)
        y_pred.append(predicted_index)
        if actual_index != predicted_index:
            misclassifications.append({
                "image_file": image_path.name,
                "actual_class": predictor.idx_to_class[actual_index],
                "predicted_class": predicted_class,
                "confidence_pct": f"{result['confidence'] * 100:.0f}%",
                "top3": "; ".join(
                    f"{entry['class']} ({entry['confidence_pct']})"
                    for entry in result["top3"]
                ),
            })

        if count % 200 == 0 or count == len(test_items):
            print(f"Evaluated {count}/{len(test_items)}")

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    class_report_path = reports_dir / "production_test_classification_report.csv"
    report_fields = ["class", "precision", "recall", "f1-score", "support"]
    with class_report_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=report_fields)
        writer.writeheader()
        for class_name in class_names:
            writer.writerow({"class": class_name, **report[class_name]})
        for summary_name in ("macro avg", "weighted avg"):
            writer.writerow({"class": summary_name, **report[summary_name]})
        writer.writerow({
            "class": "accuracy",
            "f1-score": report["accuracy"],
            "support": len(y_true),
        })

    matrix_path = reports_dir / "production_test_confusion_matrix.csv"
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    with matrix_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["actual\\predicted", *class_names])
        for class_name, row in zip(class_names, matrix):
            writer.writerow([class_name, *row.tolist()])

    errors_path = reports_dir / "production_test_misclassifications.csv"
    error_fields = [
        "image_file",
        "actual_class",
        "predicted_class",
        "confidence_pct",
        "top3",
    ]
    with errors_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=error_fields)
        writer.writeheader()
        writer.writerows(misclassifications)

    print(f"Accuracy: {report['accuracy']:.4f}")
    print(f"Macro F1: {report['macro avg']['f1-score']:.4f}")
    print(f"Misclassified: {len(misclassifications)}/{len(test_items)}")
    print(f"Class report: {class_report_path}")
    print(f"Confusion matrix: {matrix_path}")
    print(f"Misclassified samples: {errors_path}")


if __name__ == "__main__":
    main()
