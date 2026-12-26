# -*- coding: utf-8 -*-
"""
train_production_model.py - Huấn luyện pipeline MobileNetV2 + HSV cho web
Mô hình: SVM (RBF) + Random Forest + Soft Voting Ensemble
"""

import json
import time
import logging
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
import joblib
from PIL import Image, ImageOps

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from src.production_features import (
    FEATURE_CONFIG,
    FeaturePipeline,
    MobileNetV2FeatureExtractor,
    augment_training_image,
    extract_feature_groups,
    preprocess_image,
)
from src.dataset_source import resolve_training_data_dir
from src.information_theory import mean_root_information_gain

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
SPLITS_DIR = BASE_DIR / "data" / "splits"
FEATURES_DIR = BASE_DIR / "data" / "features"
REPORTS_DIR = BASE_DIR / "reports"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
SPLITS_DIR.mkdir(parents=True, exist_ok=True)
FEATURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def collect_training_items(raw_data_dir):
    """Collect all unique images, excluding exact duplicates with conflicting labels."""
    image_paths_by_class = {
        directory.name: sorted(
            path for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        for directory in sorted(raw_data_dir.iterdir())
        if directory.is_dir()
    }
    classes = [
        class_name for class_name, paths in image_paths_by_class.items() if paths
    ]
    class_to_idx = {class_name: index for index, class_name in enumerate(classes)}

    images_by_digest = {}
    for class_name in classes:
        for path in image_paths_by_class[class_name]:
            try:
                digest = hashlib.sha256(path.read_bytes()).digest()
            except OSError:
                logger.warning("Không thể đọc ảnh để kiểm tra trùng lặp: %s", path, exc_info=True)
                continue
            images_by_digest.setdefault(digest, []).append(
                (str(path), class_to_idx[class_name])
            )

    items = []
    duplicate_count = 0
    conflicting_image_count = 0
    for duplicate_group in images_by_digest.values():
        labels = {label for _, label in duplicate_group}
        if len(labels) > 1:
            conflicting_image_count += len(duplicate_group)
            logger.warning(
                "Loại ảnh trùng có nhãn mâu thuẫn: %s",
                [path for path, _ in duplicate_group],
            )
            continue
        items.append(duplicate_group[0])
        duplicate_count += len(duplicate_group) - 1

    logger.info(
        "Loại %s bản trùng cùng nhãn và %s ảnh thuộc nhóm trùng khác nhãn.",
        duplicate_count,
        conflicting_image_count,
    )
    return classes, class_to_idx, items


def audit_training_images(items, output_csv):
    """Write an image-quality audit for human review without silently dropping data."""
    records = []
    for path, label in items:
        flags = []
        width = height = None
        brightness = blur_variance = None
        try:
            with Image.open(path) as source:
                image = np.asarray(
                    ImageOps.exif_transpose(source).convert("RGB")
                )
            height, width = image.shape[:2]
            if width < 100 or height < 100:
                flags.append("too_small")
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            brightness = float(
                np.mean(cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[:, :, 2])
            )
            if blur_variance < 80.0:
                flags.append("possibly_blurry")
            if brightness < 35.0:
                flags.append("possibly_too_dark")
            elif brightness > 225.0:
                flags.append("possibly_too_bright")
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            flags.append("unreadable")
            logger.warning("Không thể kiểm tra ảnh %s: %s", path, error)

        records.append({
            "path": str(path),
            "class_name": Path(path).parent.name,
            "label": int(label),
            "width": width,
            "height": height,
            "brightness_mean": brightness,
            "laplacian_variance": blur_variance,
            "flags": ";".join(flags),
        })

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "path",
            "class_name",
            "label",
            "width",
            "height",
            "brightness_mean",
            "laplacian_variance",
            "flags",
        ])
        writer.writeheader()
        writer.writerows(records)
    logger.info("Đã ghi báo cáo kiểm tra chất lượng ảnh: %s", output_csv)
    return records


def extract_dataset_features(
    items, feature_extractor, batch_size=32, augment=False, random_state=42
):
    """Extract primary and baseline features from the same valid image set."""
    group_names = ("mobilenet", "color", "hog", "lbp", "glcm")
    feature_lists = {name: [] for name in group_names}
    labels = []
    rng = np.random.default_rng(random_state)

    for batch_start in range(0, len(items), batch_size):
        batch = items[batch_start:batch_start + batch_size]
        images = []
        batch_labels = []
        for path, label in batch:
            try:
                image = preprocess_image(path)
            except (OSError, ValueError):
                logger.warning("Bỏ qua ảnh không đọc được: %s", path, exc_info=True)
                continue
            if image is not None:
                images.append(image)
                batch_labels.append(label)
                if augment:
                    images.append(augment_training_image(image, rng))
                    batch_labels.append(label)

        if not images:
            continue

        deep_features = feature_extractor.extract_batch(np.stack(images))
        for image in images:
            baseline_features = extract_feature_groups(image)
            for name in ("color", "hog", "lbp", "glcm"):
                feature_lists[name].append(baseline_features[name])
        feature_lists["mobilenet"].extend(deep_features)
        labels.extend(batch_labels)

        batch_end = min(batch_start + batch_size, len(items))
        logger.info("Đã trích đặc trưng: %s/%s", batch_end, len(items))

    if not labels:
        raise RuntimeError("Không trích xuất được đặc trưng từ bất kỳ ảnh nào.")

    feature_groups = {
        name: np.asarray(values, dtype=np.float32)
        for name, values in feature_lists.items()
    }
    return feature_groups, np.asarray(labels, dtype=np.int64)


def select_svm_parameters(X_train, y_train, X_val, y_val):
    """Choose SVM hyperparameters on validation data, never on the test set."""
    best_score = -1.0
    best_params = None
    for c_value in (1.0, 10.0, 50.0):
        for gamma in ("scale", "auto"):
            candidate = SVC(
                C=c_value,
                kernel="rbf",
                gamma=gamma,
                class_weight="balanced",
                random_state=42,
                cache_size=1000,
            )
            candidate.fit(X_train, y_train)
            score = f1_score(
                y_val, candidate.predict(X_val), average="macro", zero_division=0
            )
            if score > best_score:
                best_score = score
                best_params = {"C": c_value, "gamma": gamma}
    logger.info(
        "SVM validation F1-macro=%.4f, tham số=%s", best_score, best_params
    )
    return best_params


def select_random_forest_parameters(X_train, y_train, X_val, y_val):
    """Choose a small Random Forest grid using the validation split."""
    best_score = -1.0
    best_params = None
    for n_estimators in (100, 200):
        for max_depth in (15, 25):
            candidate = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                criterion="entropy",
                min_samples_split=3,
                max_features="sqrt",
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
            candidate.fit(X_train, y_train)
            score = f1_score(
                y_val, candidate.predict(X_val), average="macro", zero_division=0
            )
            if score > best_score:
                best_score = score
                best_params = {
                    "n_estimators": n_estimators,
                    "max_depth": max_depth,
                }
    logger.info(
        "Random Forest validation F1-macro=%.4f, tham số=%s",
        best_score,
        best_params,
    )
    return best_params


def run_ablation_study(
    feature_groups,
    y_train,
    y_test,
    train_indices,
    test_indices,
    hybrid_svm_predictions,
    baseline_svm_predictions,
    voting_predictions,
):
    """Compare the primary and traditional feature pipelines on the same test split."""
    configurations = [
        ("HSV + PCA + SVM", ("color",)),
        ("HSV + HOG + PCA + SVM", ("color", "hog")),
    ]
    rows = []

    for name, selected_groups in configurations:
        X_train = np.hstack([
            feature_groups[group][train_indices] for group in selected_groups
        ])
        X_test = np.hstack([
            feature_groups[group][test_indices] for group in selected_groups
        ])
        pipeline = FeaturePipeline(n_components=0.95)
        X_train_pca = pipeline.fit_transform(X_train)
        X_test_pca = pipeline.transform(X_test)
        model = SVC(
            C=10.0,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            random_state=42,
            cache_size=1000,
        )
        model.fit(X_train_pca, y_train)
        predictions = model.predict(X_test_pca)
        rows.append({
            "Stage": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "F1_Macro": f1_score(y_test, predictions, average="macro"),
        })

    rows.append({
        "Stage": "MobileNetV2 + HSV + PCA + SVM",
        "Accuracy": accuracy_score(y_test, hybrid_svm_predictions),
        "F1_Macro": f1_score(y_test, hybrid_svm_predictions, average="macro"),
    })
    rows.append({
        "Stage": "HSV + HOG + LBP + GLCM + PCA + SVM (baseline)",
        "Accuracy": accuracy_score(y_test, baseline_svm_predictions),
        "F1_Macro": f1_score(y_test, baseline_svm_predictions, average="macro"),
    })
    rows.append({
        "Stage": "MobileNetV2 + HSV + PCA + SoftVoting (web)",
        "Accuracy": accuracy_score(y_test, voting_predictions),
        "F1_Macro": f1_score(y_test, voting_predictions, average="macro"),
    })
    return rows


# =============================================================================
# HUẤN LUYỆN
# =============================================================================

def main():
    print("=" * 75)
    print(" HUẤN LUYỆN PIPELINE MOBILENETV2 + HSV - MÓN ĂN MIỀN BẮC")
    print("=" * 75)

    raw_data_dir = resolve_training_data_dir()

    classes, class_to_idx, items = collect_training_items(raw_data_dir)
    audit_records = audit_training_images(
        items, REPORTS_DIR / "dataset_quality_audit.csv"
    )
    unreadable_paths = {
        record["path"]
        for record in audit_records
        if "unreadable" in record["flags"]
    }
    if unreadable_paths:
        items = [
            item for item in items if item[0] not in unreadable_paths
        ]
        remaining_labels = {label for _, label in items}
        old_classes = classes
        old_class_to_idx = class_to_idx
        classes = [
            class_name
            for class_name in old_classes
            if old_class_to_idx[class_name] in remaining_labels
        ]
        class_to_idx = {
            class_name: index for index, class_name in enumerate(classes)
        }
        old_idx_to_class = {
            index: class_name for class_name, index in old_class_to_idx.items()
        }
        items = [
            (path, class_to_idx[old_idx_to_class[label]])
            for path, label in items
        ]
    if len(classes) < 2:
        raise ValueError(
            "Cần ít nhất 2 lớp ảnh đọc được để huấn luyện, "
            f"chỉ tìm thấy {len(classes)}."
        )
    idx_to_class = {i: cls for i, cls in enumerate(classes)}

    label_map_data = {
        'class_to_idx': class_to_idx,
        'idx_to_class': {str(k): v for k, v in idx_to_class.items()},
    }
    with open(SPLITS_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map_data, f, ensure_ascii=False, indent=2)
    logger.info(f"Đã lưu label_map.json cho {len(classes)} lớp: {classes}")

    logger.info(f"Tổng số ảnh đưa vào huấn luyện: {len(items)}")

    if len({label for _, label in items}) < 2:
        raise ValueError("Dataset phải có ít nhất hai lớp chứa ảnh hợp lệ.")
    samples_per_class = np.bincount(
        [label for _, label in items], minlength=len(classes)
    )
    underrepresented_classes = [
        classes[index]
        for index, sample_count in enumerate(samples_per_class)
        if sample_count < 7
    ]
    if underrepresented_classes:
        raise ValueError(
            "Cần ít nhất 7 ảnh duy nhất mỗi lớp để chia train/validation/test "
            "theo tỷ lệ 70/15/15: "
            + ", ".join(underrepresented_classes)
        )

    item_labels = np.asarray([label for _, label in items], dtype=np.int64)
    train_items, temp_items = train_test_split(
        items,
        train_size=0.70,
        stratify=item_labels,
        random_state=42,
    )
    temp_labels = np.asarray([label for _, label in temp_items], dtype=np.int64)
    val_items, test_items = train_test_split(
        temp_items,
        test_size=0.50,
        stratify=temp_labels,
        random_state=42,
    )
    for split_name, split_items in (
        ("train", train_items),
        ("validation", val_items),
        ("test", test_items),
    ):
        split_path = SPLITS_DIR / f"{split_name}.csv"
        with split_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=["path", "label"])
            writer.writeheader()
            writer.writerows(
                {"path": path, "label": int(label)}
                for path, label in split_items
            )

    logger.info("Đang khởi tạo bộ trích đặc trưng MobileNetV2...")
    t0 = time.time()
    feature_extractor = MobileNetV2FeatureExtractor(device="cpu")
    train_groups, y_train = extract_dataset_features(
        train_items, feature_extractor, augment=True, random_state=42
    )
    val_groups, y_val = extract_dataset_features(val_items, feature_extractor)
    test_groups, y_test = extract_dataset_features(test_items, feature_extractor)
    logger.info("Trích đặc trưng xong trong %.1fs.", time.time() - t0)

    primary_groups = ("mobilenet", "color")
    baseline_groups = ("color", "hog", "lbp", "glcm")
    feature_groups = {
        name: np.concatenate(
            (train_groups[name], val_groups[name], test_groups[name]), axis=0
        )
        for name in train_groups
    }
    train_indices = np.arange(len(y_train))
    val_start = len(y_train)
    val_indices = np.arange(val_start, val_start + len(y_val))
    test_start = val_start + len(y_val)
    test_indices = np.arange(test_start, test_start + len(y_test))
    train_val_indices = np.concatenate((train_indices, val_indices))
    y_train_val = np.concatenate((y_train, y_val))

    X_train = np.hstack([
        feature_groups[name][train_indices] for name in primary_groups
    ])
    X_test = np.hstack([
        feature_groups[name][test_indices] for name in primary_groups
    ])
    X_val = np.hstack([
        feature_groups[name][val_indices] for name in primary_groups
    ])
    X_train_val = np.hstack([
        feature_groups[name][train_val_indices] for name in primary_groups
    ])
    logger.info(
        "Chia dữ liệu 70/15/15: Train=%s | Validation=%s | Test=%s",
        len(X_train),
        len(X_val),
        len(X_test),
    )

    logger.info("Fit StandardScaler + PCA trên tập train...")
    pipeline = FeaturePipeline(n_components=0.95)
    X_train_pca = pipeline.fit_transform(X_train)
    X_val_pca = pipeline.transform(X_val)
    X_test_pca = pipeline.transform(X_test)
    logger.info(f"Số chiều sau PCA: {X_train_pca.shape[1]}")

    logger.info("Chọn siêu tham số bằng tập validation...")
    svm_params = select_svm_parameters(
        X_train_pca, y_train, X_val_pca, y_val
    )
    rf_params = select_random_forest_parameters(
        X_train_pca, y_train, X_val_pca, y_val
    )

    logger.info("Huấn luyện SVM với tham số đã chọn...")
    started_at = time.time()
    svm = SVC(
        C=svm_params["C"],
        kernel="rbf",
        gamma=svm_params["gamma"],
        probability=True,
        class_weight="balanced",
        random_state=42,
        cache_size=1000,
    )
    svm.fit(X_train_pca, y_train)
    svm_train_time = time.time() - started_at
    svm_pred = svm.predict(X_test_pca)
    svm_acc = accuracy_score(y_test, svm_pred)
    svm_f1 = f1_score(y_test, svm_pred, average='macro')
    logger.info(f"SVM Accuracy: {svm_acc * 100:.2f}% | F1-macro: {svm_f1 * 100:.2f}%")

    logger.info("Đo baseline HSV + HOG + LBP + GLCM với SVM...")
    baseline_X_train = np.hstack([
        feature_groups[name][train_indices] for name in baseline_groups
    ])
    baseline_X_test = np.hstack([
        feature_groups[name][test_indices] for name in baseline_groups
    ])
    baseline_pipeline = FeaturePipeline(n_components=0.95)
    baseline_X_train_pca = baseline_pipeline.fit_transform(baseline_X_train)
    baseline_X_test_pca = baseline_pipeline.transform(baseline_X_test)
    baseline_svm = SVC(
        C=10.0,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        random_state=42,
        cache_size=1000,
    )
    baseline_svm.fit(baseline_X_train_pca, y_train)
    baseline_pred = baseline_svm.predict(baseline_X_test_pca)

    logger.info("Huấn luyện Random Forest với tham số đã chọn...")
    started_at = time.time()
    rf = RandomForestClassifier(
        n_estimators=rf_params["n_estimators"],
        max_depth=rf_params["max_depth"],
        criterion="entropy",
        min_samples_split=3,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train_pca, y_train)
    logger.info(
        "Information Gain trung bình tại nút gốc Random Forest (train): %.6f",
        mean_root_information_gain(rf, X_train_pca, y_train),
    )
    rf_train_time = time.time() - started_at
    rf_pred = rf.predict(X_test_pca)
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_f1 = f1_score(y_test, rf_pred, average='macro')
    logger.info(f"Random Forest Accuracy: {rf_acc * 100:.2f}% | F1-macro: {rf_f1 * 100:.2f}%")

    best_voting_weights = (1, 1)
    best_voting_score = -1.0
    svm_val_probabilities = svm.predict_proba(X_val_pca)
    rf_val_probabilities = rf.predict_proba(X_val_pca)
    for candidate_weights in ((1, 2),):   # cố định SVM = 1, RF = 2
        probabilities = (
            candidate_weights[0] * svm_val_probabilities
            + candidate_weights[1] * rf_val_probabilities
        ) / sum(candidate_weights)
        candidate_predictions = svm.classes_[np.argmax(probabilities, axis=1)]
        score = f1_score(
            y_val, candidate_predictions, average="macro", zero_division=0
        )
        if score > best_voting_score:
            best_voting_score = score
            best_voting_weights = candidate_weights
    logger.info(
        "SoftVoting validation F1-macro=%.4f, trọng số=%s",
        best_voting_score,
        best_voting_weights,
    )

    logger.info("Kết hợp Soft Voting Ensemble (trọng số chọn trên validation)...")
    started_at = time.time()
    voting = VotingClassifier(
        estimators=[('svm', svm), ('rf', rf)],
        voting='soft', weights=list(best_voting_weights), n_jobs=-1
    )
    voting.fit(X_train_pca, y_train)
    voting_train_time = time.time() - started_at
    vt_pred = voting.predict(X_test_pca)
    vt_acc = accuracy_score(y_test, vt_pred)
    vt_f1 = f1_score(y_test, vt_pred, average='macro')
    logger.info(f"Soft Voting Accuracy: {vt_acc * 100:.2f}% | F1-macro: {vt_f1 * 100:.2f}%")

    logger.info("Huấn luyện lại pipeline và mô hình trên Train + Validation...")
    final_pipeline = FeaturePipeline(n_components=0.95)
    X_train_val_pca = final_pipeline.fit_transform(X_train_val)

    final_svm = SVC(
        C=svm_params["C"],
        kernel="rbf",
        gamma=svm_params["gamma"],
        probability=True,
        class_weight="balanced",
        random_state=42,
        cache_size=1000,
    )
    final_svm.fit(X_train_val_pca, y_train_val)

    final_rf = RandomForestClassifier(
        n_estimators=rf_params["n_estimators"],
        max_depth=rf_params["max_depth"],
        criterion="entropy",
        min_samples_split=3,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    final_rf.fit(X_train_val_pca, y_train_val)

    final_voting = VotingClassifier(
        estimators=[("svm", final_svm), ("rf", final_rf)],
        voting="soft",
        weights=list(best_voting_weights),
        n_jobs=-1,
    )
    final_voting.fit(X_train_val_pca, y_train_val)

    logger.info("Lưu mô hình vào models/ ...")
    joblib.dump(final_pipeline, MODELS_DIR / "feature_pipeline.joblib")
    feature_extractor.save_weights(MODELS_DIR / "mobilenet_v2_features.pt")
    with (MODELS_DIR / "feature_config.json").open("w", encoding="utf-8") as file:
        json.dump(FEATURE_CONFIG, file, ensure_ascii=False, indent=2)
    joblib.dump(final_svm, MODELS_DIR / "SVM.joblib")
    joblib.dump(final_rf, MODELS_DIR / "RandomForest.joblib")
    joblib.dump(final_voting, MODELS_DIR / "SoftVoting.joblib")
    with (MODELS_DIR / "training_times.json").open("w", encoding="utf-8") as file:
        json.dump({
            "SVM": svm_train_time,
            "RandomForest": rf_train_time,
            "SoftVoting": voting_train_time,
        }, file, indent=2)
    with (MODELS_DIR / "training_config.json").open("w", encoding="utf-8") as file:
        json.dump({
            "random_state": 42,
            "augmentation": "one mild transformed variant per training image",
            "svm": svm_params,
            "random_forest": rf_params,
            "soft_voting_weights": list(best_voting_weights),
        }, file, ensure_ascii=False, indent=2)

    # Lưu features để phân tích
    np.save(FEATURES_DIR / "X_train.npy", X_train_pca)
    np.save(FEATURES_DIR / "y_train.npy", y_train)
    np.save(FEATURES_DIR / "X_test.npy", X_test_pca)
    np.save(FEATURES_DIR / "y_test.npy", y_test)

    model_predictions = {
        "SVM": svm_pred,
        "RandomForest": rf_pred,
        "SoftVoting": vt_pred,
    }
    comparison_rows = []
    for model_name, predictions in model_predictions.items():
        comparison_rows.append({
            "Model": f"MobileNetV2 + HSV / {model_name}",
            "Accuracy": accuracy_score(y_test, predictions),
            "F1_Macro": f1_score(y_test, predictions, average="macro"),
        })
    comparison_rows.append({
        "Model": "HSV + HOG + LBP + GLCM baseline / SVM",
        "Accuracy": accuracy_score(y_test, baseline_pred),
        "F1_Macro": f1_score(y_test, baseline_pred, average="macro"),
    })
    with open(REPORTS_DIR / "model_comparison.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["Model", "Accuracy", "F1_Macro"])
        writer.writeheader()
        writer.writerows(comparison_rows)

    ablation_rows = run_ablation_study(
        feature_groups,
        y_train,
        y_test,
        train_indices,
        test_indices,
        svm_pred,
        baseline_pred,
        vt_pred,
    )
    with open(REPORTS_DIR / "ablation_results.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["Stage", "Accuracy", "F1_Macro"])
        writer.writeheader()
        writer.writerows(ablation_rows)

    print("\n" + "=" * 75)
    print(f" Số lớp đã huấn luyện: {len(classes)}")
    print(f" ✅ HUẤN LUYỆN THÀNH CÔNG!")
    print(f" SVM:     {svm_acc * 100:.2f}% acc | {svm_f1 * 100:.2f}% F1")
    print(f" RF:      {rf_acc * 100:.2f}% acc | {rf_f1 * 100:.2f}% F1")
    print(f" Voting:  {vt_acc * 100:.2f}% acc | {vt_f1 * 100:.2f}% F1")
    print(f" Models:  {MODELS_DIR}")
    print(f" Test metrics: {REPORTS_DIR / 'model_comparison.csv'}")
    print(f" Ablation metrics: {REPORTS_DIR / 'ablation_results.csv'}")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
