from pathlib import Path
import argparse
import json
import shutil


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs" / "part1"
SEED = 42
CLASSES = ("urban", "vegetation", "mixed")
CLASS_NAMES = {"urban": "Urban", "vegetation": "Vegetation", "mixed": "Mixed"}
COLORS = {"urban": "#D17C24", "vegetation": "#3C8D57", "mixed": "#7565A8"}
TARGET = "land_surface_temperature_c"
FEATURES = [
    "vegetation_index",
    "impervious_surface_fraction",
    "building_density",
    "elevation_m",
    "population_density_per_km2",
]
LABELS = {
    "vegetation_index": "Vegetation index",
    "impervious_surface_fraction": "Impervious surface fraction",
    "building_density": "Building density",
    "elevation_m": "Elevation (m)",
    "population_density_per_km2": "Population density (people/km²)",
    TARGET: "Land surface temperature (°C)",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, ensure_ascii=False), encoding="utf-8")


def print_report_tables(part=None):
    tables = [
        ("1", 1, "Environmental statistics", "descriptive_statistics.csv",
         {"Unnamed: 0": "Feature", "mean": "Mean", "std": "Std", "min": "Min", "max": "Max"}),
        ("2", 2, "CNN experiment comparison", "experiment_comparison.csv",
         {"experiment": "Experiment", "learning_rate": "LR", "best_epoch": "Best epoch",
          "best_val_loss": "Val loss", "best_val_accuracy": "Val accuracy"}),
        ("3", 3, "MLP experiment comparison", "experiment_comparison.csv",
         {"experiment": "Experiment", "hidden_sizes": "Hidden layers", "best_epoch": "Best epoch",
          "best_val_mse": "Val MSE", "best_val_rmse": "Val RMSE"}),
        ("3", 4, "Temperature prediction test results", "test_model_comparison.csv",
         {"model": "Model", "MSE": "MSE", "RMSE": "RMSE", "MAE": "MAE", "R2": "R2"}),
        ("4", 5, "Environmental means by image category", "known_category_means.csv",
         {"image_category": "Class", "image_count": "N", TARGET: "Temp (C)",
          "vegetation_index": "Veg index", "impervious_surface_fraction": "Impervious",
          "building_density": "Building"}),
    ]
    for section, number, title, filename, columns in tables:
        if part is not None and section != part:
            continue
        frame = pd.read_csv(ROOT / "outputs" / f"part{section}" / filename)
        frame = frame[list(columns)].rename(columns=columns)
        if number == 1:
            names = ["Vegetation index", "Impervious fraction", "Building density",
                     "Elevation (m)", "Population (/km2)", "Temperature (C)"]
            frame["Feature"] = frame["Feature"].map(dict(zip([*FEATURES, TARGET], names)))
        if "Experiment" in frame:
            frame["Experiment"] = frame["Experiment"].str.replace("experiment_", "Exp ", regex=False)
        if number == 2:
            frame["Val accuracy"] = frame["Val accuracy"].map(lambda value: f"{value:.0%}")
        print(f"\nTable {number}. {title}")
        print(frame.to_string(index=False, float_format=lambda value: f"{value:.8f}" if number == 2 else f"{value:.4f}"))


def remove_trial_checkpoints(output_dir):
    for name in ["experiment_1.pth", "experiment_2.pth"]:
        (output_dir / "models" / name).unlink(missing_ok=True)


def configure_torch():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Part 1: Data exploration
def load_data():
    csv_path = DATA_DIR / "environmental_data.csv"
    df = pd.read_csv(csv_path)
    required = {"image_id", "image_class", TARGET, *FEATURES}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing CSV columns: {sorted(required - set(df.columns))}")
    if df[list(required)].isna().any().any():
        raise ValueError("Missing values found. Inspect the data before continuing.")
    if df["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id values found in the CSV.")
    if set(df["image_class"]) != set(CLASSES):
        raise ValueError("Unexpected image classes in the CSV.")
    for column in [*FEATURES, TARGET]:
        df[column] = pd.to_numeric(df[column], errors="raise")
    if not np.isfinite(df[[*FEATURES, TARGET]].to_numpy()).all():
        raise ValueError("Non-finite numerical values found.")

    records = []
    for image_class in CLASSES:
        for path in sorted((DATA_DIR / "satellite_images" / image_class).glob("*.png")):
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                mode = image.mode
            records.append({
                "image_id": path.stem,
                "folder_class": image_class,
                "image_path": path.relative_to(ROOT).as_posix(),
                "width": width,
                "height": height,
                "mode": mode,
            })
    if not records:
        raise ValueError("No images found in data/satellite_images/.")
    inventory = pd.DataFrame(records)
    if inventory["image_id"].duplicated().any():
        raise ValueError("Duplicate image filenames found.")
    if set(inventory["image_id"]) != set(df["image_id"]):
        raise ValueError("Image IDs do not match the environmental records.")
    paired = df.merge(inventory, on="image_id", validate="one_to_one")
    if not paired["image_class"].eq(paired["folder_class"]).all():
        raise ValueError("An image folder label differs from its CSV label.")
    return df, inventory


def save_figure(fig, filename, show, output_dir=OUTPUT_DIR):
    fig.savefig(output_dir / filename, dpi=180, bbox_inches="tight")
    if not show:
        plt.close(fig)


def explore_images(inventory, show):
    counts = inventory.groupby("folder_class").size().reindex(CLASSES)

    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for row, image_class in enumerate(CLASSES):
        candidates = inventory.loc[inventory["folder_class"].eq(image_class)]
        indices = rng.choice(candidates.index.to_numpy(), size=3, replace=False)
        for column, index in enumerate(indices):
            record = inventory.loc[index]
            with Image.open(ROOT / record["image_path"]) as image:
                axes[row, column].imshow(image)
            axes[row, column].set_title(
                f"{CLASS_NAMES[image_class]} | {record['image_id']}", fontsize=10
            )
            axes[row, column].axis("off")
    fig.suptitle("Synthetic teaching images: three examples per category", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(fig, "01_image_examples.png", show)

    return counts


def explore_numerical_data(df, show):
    columns = [*FEATURES, TARGET]
    stats = df[columns].describe().T.rename(columns={"50%": "median"})
    stats = stats[["count", "mean", "std", "min", "median", "max"]]
    stats.to_csv(OUTPUT_DIR / "descriptive_statistics.csv", float_format="%.4f")

    correlations = df[columns].corr(method="pearson")
    target_correlations = correlations.loc[FEATURES, TARGET].sort_values(ascending=False)
    target_correlations.rename("pearson_r").to_csv(
        OUTPUT_DIR / "temperature_correlations.csv", float_format="%.4f"
    )
    correlations.to_csv(OUTPUT_DIR / "correlation_matrix.csv", float_format="%.4f")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, column in zip(axes.flat, columns):
        ax.hist(df[column], bins=18, color="#527D9B", edgecolor="white")
        ax.set_title(LABELS[column], fontsize=10)
        ax.set_ylabel("Number of observations")
    fig.suptitle("Distributions of environmental measurements")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_figure(fig, "02_numeric_distributions.png", show)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, feature in zip(axes.flat, FEATURES):
        for image_class in CLASSES:
            subset = df.loc[df["image_class"].eq(image_class)]
            ax.scatter(
                subset[feature], subset[TARGET], s=15, alpha=0.65,
                color=COLORS[image_class], label=CLASS_NAMES[image_class],
            )
        ax.set_xlabel(LABELS[feature], fontsize=9)
        ax.set_ylabel("Temperature (°C)")
        ax.set_title(f"Pooled Pearson r = {target_correlations[feature]:.3f}", fontsize=10)
        ax.grid(alpha=0.15)
    axes.flat[-1].axis("off")
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS[c],
                      markeredgecolor="none", label=CLASS_NAMES[c]) for c in CLASSES]
    axes.flat[-1].legend(handles=handles, loc="center", frameon=False, fontsize=11)
    fig.suptitle("Environmental features versus temperature (synthetic data)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_figure(fig, "03_features_vs_temperature.png", show)

    short_labels = ["Vegetation", "Impervious", "Buildings", "Elevation", "Population", "Temperature"]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    heatmap = ax.imshow(correlations.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(6), short_labels, rotation=35, ha="right")
    ax.set_yticks(range(6), short_labels)
    for row in range(6):
        for column in range(6):
            value = correlations.iloc[row, column]
            ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                    color="white" if abs(value) > 0.65 else "black", fontsize=10)
    fig.colorbar(heatmap, ax=ax, label="Pearson correlation", shrink=0.8)
    ax.set_title("Correlations among numerical measurements")
    fig.tight_layout()
    save_figure(fig, "04_correlation_heatmap.png", show)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.boxplot([df.loc[df["image_class"].eq(c), TARGET].to_numpy() for c in CLASSES])
    ax.set_xticks([1, 2, 3], [CLASS_NAMES[c] for c in CLASSES])
    ax.set_ylabel("Land surface temperature (°C)")
    ax.set_title("Temperature distributions by known image category")
    ax.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    save_figure(fig, "05_temperature_by_class.png", show)


def run_part1(show=False):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df, inventory = load_data()

    counts = explore_images(inventory, show)
    explore_numerical_data(df, show)

    print("Part 1: Data exploration")
    print(f"Images: {len(inventory)} | Environmental records: {len(df)}")
    print("Classes: " + ", ".join(f"{CLASS_NAMES[c]}={counts[c]}" for c in CLASSES))
    print_report_tables("1")


# Shared train/validation/test split
def get_split_manifest():
    from sklearn.model_selection import train_test_split

    manifest_path = ROOT / "outputs" / "split_manifest.csv"
    records = pd.read_csv(DATA_DIR / "environmental_data.csv", usecols=["image_id", "image_class"])
    records = records.sort_values("image_id").reset_index(drop=True)
    if records.isna().any().any() or records["image_id"].duplicated().any():
        raise ValueError("Image IDs and labels must be present and unique.")
    if set(records["image_class"]) != set(CLASSES):
        raise ValueError("Unexpected image classes.")

    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
        if manifest["image_id"].duplicated().any():
            raise ValueError("Duplicate IDs in the saved split manifest.")
        paired = records.merge(manifest, on="image_id", how="outer", suffixes=("_csv", "_split"),
                               indicator=True, validate="one_to_one")
        if not paired["_merge"].eq("both").all():
            raise ValueError("Saved split IDs differ from the current dataset.")
        if not paired["image_class_csv"].eq(paired["image_class_split"]).all():
            raise ValueError("Saved split labels differ from the current dataset.")
    else:
        train, temporary = train_test_split(
            records, test_size=0.4, random_state=SEED, stratify=records["image_class"]
        )
        validation, test = train_test_split(
            temporary, test_size=0.5, random_state=SEED, stratify=temporary["image_class"]
        )
        manifest = pd.concat([
            train.assign(split="train"), validation.assign(split="validation"), test.assign(split="test")
        ], ignore_index=True).sort_values(["split", "image_id"]).reset_index(drop=True)

    if set(manifest["split"]) != {"train", "validation", "test"}:
        raise ValueError("Expected three named, disjoint splits.")
    manifest["label"] = manifest["image_class"].map({name: i for i, name in enumerate(CLASSES)})
    manifest["image_path"] = manifest.apply(
        lambda row: f"data/satellite_images/{row['image_class']}/{row['image_id']}.png", axis=1
    )
    if not all((ROOT / name).is_file() for name in manifest["image_path"]):
        raise ValueError("An image referenced by the manifest is missing.")
    counts = pd.crosstab(manifest["split"], manifest["image_class"]).reindex(
        index=["train", "validation", "test"], columns=CLASSES
    )
    expected = np.array([[72, 72, 72], [24, 24, 24], [24, 24, 24]])
    if len(manifest) != 360 or not np.array_equal(counts.to_numpy(), expected):
        raise ValueError("Expected a stratified 216/72/72 split of the 360 teaching images.")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if not manifest_path.exists():
        manifest.to_csv(manifest_path, index=False)

    return manifest, counts


def image_tensors(records):
    images = []
    for relative_path in records["image_path"]:
        with Image.open(ROOT / relative_path) as image:
            image = image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
            pixels = np.asarray(image, dtype=np.float32) / 255.0
        images.append(pixels.transpose(2, 0, 1).copy())
    return TensorDataset(
        torch.from_numpy(np.stack(images)),
        torch.tensor(records["label"].to_numpy(), dtype=torch.long),
    )


# Part 2: CNN classification
def build_cnn():
    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 16 * 16, 32),
        nn.ReLU(),
        nn.Linear(32, 3),
    )


def run_epoch(model, loader, criterion, device, task, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for inputs, target in loader:
            inputs, target = inputs.to(device), target.to(device)
            if training:
                optimizer.zero_grad()
            predicted = model(inputs)
            if task == "mlp" and predicted.shape != target.shape:
                raise ValueError("Regression output and target shapes must match.")
            loss = criterion(predicted, target)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(target)
            count += len(target)
            if task == "cnn":
                correct += (predicted.argmax(dim=1) == target).sum().item()
    return total_loss / count, correct / count if task == "cnn" else None


def train_trial(config, train_data, validation_data, device, output_dir, task, metadata):
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    train_loader = DataLoader(
        train_data, batch_size=config["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(SEED), num_workers=0,
    )
    val_loader = DataLoader(validation_data, batch_size=config["batch_size"], num_workers=0)
    classification = task == "cnn"
    model = (build_cnn() if classification else build_temperature_mlp(config["hidden_sizes"])).to(device)
    criterion = nn.CrossEntropyLoss() if classification else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    checkpoint_path = output_dir / "models" / f"{config['experiment']}.pth"
    best_loss, history = float("inf"), []

    for epoch in range(1, config["epochs"] + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, task, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device, task)
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError("Non-finite training or validation loss.")
        row = {"epoch": epoch}
        if classification:
            row.update(train_loss=train_loss, val_loss=val_loss,
                       train_accuracy=train_accuracy, val_accuracy=val_accuracy)
            validation = {"val_loss": val_loss, "val_accuracy": val_accuracy}
        else:
            row.update(train_mse=train_loss, val_mse=val_loss)
            validation = {"val_mse": val_loss}
        history.append(row)

        if val_loss < best_loss:
            best_loss, best_epoch, best_accuracy = val_loss, epoch, val_accuracy
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "config": config, "torch_version": str(torch.__version__),
                        **metadata, **validation}, checkpoint_path)

    history = pd.DataFrame(history)
    history.to_csv(output_dir / f"{config['experiment']}_history.csv", index=False)
    result = {**config, "best_epoch": best_epoch,
              "checkpoint": checkpoint_path.relative_to(ROOT).as_posix()}
    if classification:
        result.update(best_val_loss=best_loss, best_val_accuracy=best_accuracy)
    else:
        result.update(parameters=sum(p.numel() for p in model.parameters()),
                      best_val_mse=best_loss, best_val_rmse=float(np.sqrt(best_loss)))
    return result, history


def plot_training(comparison, histories, output_dir, show, task):
    classification = task == "cnn"
    metric = "loss" if classification else "mse"
    charts = [(metric, "01_cnn_loss_curves.png" if classification else "01_mlp_loss_curves.png")]
    if classification:
        charts.append(("accuracy", "02_cnn_accuracy_curves.png"))
    for column, filename in charts:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for ax, row in zip(axes, comparison.to_dict("records")):
            history = histories[row["experiment"]]
            ax.plot(history["epoch"], history[f"train_{column}"], label="Training")
            ax.plot(history["epoch"], history[f"val_{column}"], label="Validation")
            ax.axvline(row["best_epoch"], color="gray", linestyle="--", label="Saved epoch")
            detail = f"lr={row['learning_rate']}" if classification else f"hidden={row['hidden_sizes']}"
            ax.set_title(f"{row['experiment']} | {detail}")
            ax.set_xlabel("Epoch")
            ax.set_ylabel({"loss": "Cross-entropy loss", "mse": "MSE (C squared)", "accuracy": "Accuracy"}[column])
            if column == "accuracy":
                ax.set_ylim(0, 1.05)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.15)
        fig.tight_layout()
        save_figure(fig, filename, show, output_dir)


def evaluate_selected_cnn(selected, manifest, device, output_dir, show):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    model_path = output_dir / "models" / "best_cnn.pth"
    shutil.copy2(ROOT / selected["checkpoint"], model_path)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model = build_cnn().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_records = manifest.loc[manifest["split"].eq("test")].reset_index(drop=True)
    test_loader = DataLoader(image_tensors(test_records), batch_size=16, shuffle=False, num_workers=0)
    probabilities = []
    with torch.no_grad():
        for images, _ in test_loader:
            probabilities.append(model(images.to(device)).softmax(dim=1).cpu().numpy())
    probabilities = np.concatenate(probabilities)
    predictions = probabilities.argmax(axis=1)
    labels = test_records["label"].to_numpy()
    report = classification_report(labels, predictions, labels=[0, 1, 2],
                                    target_names=list(CLASSES), output_dict=True, zero_division=0)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1, 2])
    accuracy = float(accuracy_score(labels, predictions))
    assert matrix.sum() == len(test_records) == 72

    per_class = pd.DataFrame({name: value for name, value in report.items()
                              if isinstance(value, dict)}).T
    per_class.to_csv(output_dir / "classification_report.csv", float_format="%.6f")

    prediction_table = test_records[["image_id", "image_class", "image_path"]].copy()
    prediction_table["predicted_class"] = [CLASSES[i] for i in predictions]
    prediction_table["correct"] = labels == predictions
    for index, image_class in enumerate(CLASSES):
        prediction_table[f"probability_{image_class}"] = probabilities[:, index]
    prediction_table.to_csv(output_dir / "test_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, int(matrix.max())))
    names = [CLASS_NAMES[name] for name in CLASSES]
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), names)
    for row in range(3):
        for column in range(3):
            ax.text(column, row, str(matrix[row, column]), ha="center", va="center",
                    color="white" if matrix[row, column] > matrix.max() / 2 else "black", fontsize=16)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("Actual category")
    ax.set_title(f"Selected CNN: test accuracy {accuracy:.1%} (72 images)")
    fig.colorbar(image, ax=ax, label="Number of images", shrink=0.8)
    fig.tight_layout()
    save_figure(fig, "03_confusion_matrix.png", show, output_dir)

    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for row, image_class in enumerate(CLASSES):
        examples = prediction_table.loc[prediction_table["image_class"].eq(image_class)].head(3)
        for column, (_, record) in enumerate(examples.iterrows()):
            with Image.open(ROOT / record["image_path"]) as image:
                axes[row, column].imshow(image)
            axes[row, column].set_title(
                f"{record['image_id']}\nTrue: {CLASS_NAMES[image_class]} | "
                f"Pred: {CLASS_NAMES[record['predicted_class']]}", fontsize=9,
                color="black" if record["correct"] else "#B22222",
            )
            axes[row, column].axis("off")
    fig.suptitle("Examples from the final held-out test set")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(fig, "04_test_predictions.png", show, output_dir)

    metrics = {
        "selected_experiment": selected["experiment"],
        "selected_epoch": int(selected["best_epoch"]),
        "selection_rule": "Lowest validation cross-entropy loss across the two predefined trials",
        "test_images": len(test_records),
        "test_accuracy": accuracy,
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "misclassified_images": int((labels != predictions).sum()),
        "confusion_matrix": matrix.tolist(),
        "class_order": list(CLASSES),
    }
    write_json(output_dir / 'test_metrics.json', metrics)
    print(f"\nSelected CNN: {selected['experiment']}")
    print(f"Test accuracy: {accuracy:.2%} | Macro F1: {metrics['macro_f1']:.4f}")
    return metrics


def run_part2(show=False):
    output_dir = ROOT / "outputs" / "part2"
    (output_dir / "models").mkdir(parents=True, exist_ok=True)
    device = configure_torch()
    manifest, counts = get_split_manifest()
    train_data = image_tensors(manifest.loc[manifest["split"].eq("train")])
    validation_data = image_tensors(manifest.loc[manifest["split"].eq("validation")])

    configs = [
        {"experiment": "experiment_1", "learning_rate": 0.001, "epochs": 15, "batch_size": 16},
        {"experiment": "experiment_2", "learning_rate": 0.0003, "epochs": 15, "batch_size": 16},
    ]
    print(f"Part 2: CNN image classification | device={device}")
    results, histories = [], {}
    for config in configs:
        result, history = train_trial(
            config, train_data, validation_data, device, output_dir, "cnn",
            {"class_names": list(CLASSES), "input_shape": [3, 64, 64],
             "preprocessing": "RGB; resize 64x64; float32 / 255; channels first"},
        )
        results.append(result)
        histories[config["experiment"]] = history
    comparison = pd.DataFrame(results)
    comparison.drop(columns="checkpoint").to_csv(output_dir / "experiment_comparison.csv", index=False)
    print_report_tables("2")
    selected = min(results, key=lambda row: row["best_val_loss"])

    plot_training(comparison, histories, output_dir, show, "cnn")
    evaluate_selected_cnn(selected, manifest, device, output_dir, show)
    remove_trial_checkpoints(output_dir)


# Part 3: Temperature regression
def build_temperature_mlp(hidden_sizes):
    first, second = hidden_sizes
    return nn.Sequential(
        nn.Linear(len(FEATURES), first), nn.ReLU(),
        nn.Linear(first, second), nn.ReLU(),
        nn.Linear(second, 1),
    )


def regression_metrics(actual, predicted):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    mse = float(mean_squared_error(actual, predicted))
    return {"MSE": mse, "RMSE": float(np.sqrt(mse)),
            "MAE": float(mean_absolute_error(actual, predicted)),
            "R2": float(r2_score(actual, predicted))}


def plot_temperature_predictions(predictions, comparison, output_dir, show):
    models = [("MLP", "predicted_mlp_c"), ("Linear Regression", "predicted_linear_c")]
    limits = [predictions[["actual_temperature_c", "predicted_mlp_c", "predicted_linear_c"]].min().min() - 1,
              predictions[["actual_temperature_c", "predicted_mlp_c", "predicted_linear_c"]].max().max() + 1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, (name, column) in zip(axes, models):
        for image_class in CLASSES:
            subset = predictions.loc[predictions["image_class"].eq(image_class)]
            ax.scatter(subset["actual_temperature_c"], subset[column], s=24, alpha=0.75,
                       color=COLORS[image_class], label=CLASS_NAMES[image_class])
        ax.plot(limits, limits, "k--", linewidth=1, label="Perfect prediction")
        rmse = comparison.loc[comparison["model"].eq(name), "RMSE"].iloc[0]
        ax.set_title(f"{name} | test RMSE = {rmse:.3f} °C")
        ax.set_xlabel("Actual temperature (°C)")
        ax.set_ylabel("Predicted temperature (°C)")
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.15)
    fig.tight_layout()
    save_figure(fig, "03_actual_vs_predicted.png", show, output_dir)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (name, column) in zip(axes, models):
        for image_class in CLASSES:
            subset = predictions.loc[predictions["image_class"].eq(image_class)]
            residual = subset["actual_temperature_c"] - subset[column]
            ax.scatter(subset[column], residual, s=24, alpha=0.75, color=COLORS[image_class],
                       label=CLASS_NAMES[image_class])
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.set_title(name)
        ax.set_xlabel("Predicted temperature (°C)")
        ax.set_ylabel("Residual: actual − predicted (°C)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.15)
    fig.tight_layout()
    save_figure(fig, "04_residuals.png", show, output_dir)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for ax, metric in zip(axes, ["RMSE", "MAE", "R2"]):
        bars = ax.bar(["MLP", "Linear\nRegression"], comparison[metric], color=["#7565A8", "#527D9B"])
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_title(metric + (" (higher is better)" if metric == "R2" else " (lower is better)"))
        ax.set_ylabel("R²" if metric == "R2" else "°C")
        if metric == "R2":
            ax.set_ylim(min(0, comparison[metric].min() - 0.1), 1.08)
        else:
            ax.set_ylim(0, max(0.1, comparison[metric].max() * 1.25))
        ax.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    save_figure(fig, "05_model_comparison.png", show, output_dir)


def run_part3(show=False):
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler

    output_dir = ROOT / "outputs" / "part3"
    (output_dir / "models").mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "outputs" / "split_manifest.csv"
    if not manifest_path.is_file():
        raise ValueError("Part 3 must reuse Part 2's saved split_manifest.csv. Run Part 2 first.")
    manifest, counts = get_split_manifest()
    assert not {TARGET, "image_id", "image_class"}.intersection(FEATURES)
    environmental = pd.read_csv(DATA_DIR / "environmental_data.csv")
    paired = manifest[["image_id", "split"]].merge(environmental, on="image_id", validate="one_to_one")
    if not np.isfinite(paired[[*FEATURES, TARGET]].to_numpy()).all():
        raise ValueError("Environmental inputs and temperatures must be finite.")
    train = paired.loc[paired["split"].eq("train")].copy()
    validation = paired.loc[paired["split"].eq("validation")].copy()
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[FEATURES])
    x_validation = scaler.transform(validation[FEATURES])
    scaler_info = {
        "feature_names": list(FEATURES), "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(), "variance": scaler.var_.tolist(),
        "n_samples_seen": int(scaler.n_samples_seen_),
        "fitted_training_image_ids": train["image_id"].tolist(),
    }
    write_json(output_dir / 'models' / 'feature_scaler.json', scaler_info)

    def tensors(features, target):
        return TensorDataset(torch.tensor(features, dtype=torch.float32),
                             torch.tensor(target.to_numpy(), dtype=torch.float32).reshape(-1, 1))

    train_data = tensors(x_train, train[TARGET])
    validation_data = tensors(x_validation, validation[TARGET])
    device = configure_torch()
    configs = [
        {"experiment": "experiment_1", "hidden_sizes": [16, 8], "learning_rate": 0.01,
         "epochs": 200, "batch_size": 16},
        {"experiment": "experiment_2", "hidden_sizes": [32, 16], "learning_rate": 0.01,
         "epochs": 200, "batch_size": 16},
    ]
    plan = {"experiments": configs, "seed": SEED,
            "selection_rule": "Lowest validation MSE across the two predefined trials",
            "input_features": list(FEATURES), "target": TARGET}
    write_json(output_dir / 'experiment_plan.json', plan)
    print(f"Part 3: Environmental temperature regression | device={device}")
    results, histories = [], {}
    for config in configs:
        result, history = train_trial(
            config, train_data, validation_data, device, output_dir, "mlp",
            {"feature_names": list(FEATURES), "feature_scaler": scaler_info,
             "target": TARGET, "output_unit": "degrees Celsius", "output_activation": "none"},
        )
        results.append(result)
        histories[config["experiment"]] = history
    experiments = pd.DataFrame(results)
    experiments.drop(columns="checkpoint").to_csv(output_dir / "experiment_comparison.csv", index=False)
    selected = min(results, key=lambda row: row["best_val_mse"])

    plot_training(experiments, histories, output_dir, show, "mlp")

    baseline = LinearRegression().fit(x_train, train[TARGET].to_numpy())
    baseline_info = {
        "feature_names": list(FEATURES), "coefficients_standardized": baseline.coef_.tolist(),
        "intercept": float(baseline.intercept_), "feature_scaler": scaler_info,
        "validation_metrics": regression_metrics(validation[TARGET], baseline.predict(x_validation)),
    }
    write_json(output_dir / 'models' / 'linear_regression.json', baseline_info)
    model_path = output_dir / "models" / "best_mlp.pth"
    shutil.copy2(ROOT / selected["checkpoint"], model_path)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model = build_temperature_mlp(checkpoint["config"]["hidden_sizes"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test = paired.loc[paired["split"].eq("test")].reset_index(drop=True)
    x_test = scaler.transform(test[FEATURES])
    with torch.no_grad():
        predicted_mlp = model(torch.tensor(x_test, dtype=torch.float32, device=device)).cpu().numpy().ravel()

    # Preserve float32 prediction values when exporting to CSV.
    predicted_mlp = predicted_mlp.astype(np.float64)
    predicted_linear = baseline.predict(x_test)
    comparison = pd.DataFrame([
        {"model": "MLP", **regression_metrics(test[TARGET], predicted_mlp)},
        {"model": "Linear Regression", **regression_metrics(test[TARGET], predicted_linear)},
    ])
    comparison.to_csv(output_dir / "test_model_comparison.csv", index=False)
    predictions = test[["image_id", "image_class", *FEATURES]].copy()
    predictions["actual_temperature_c"] = test[TARGET]
    predictions["predicted_mlp_c"] = predicted_mlp
    predictions["predicted_linear_c"] = predicted_linear
    predictions["residual_mlp_c"] = test[TARGET] - predicted_mlp
    predictions["residual_linear_c"] = test[TARGET] - predicted_linear
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)

    plot_temperature_predictions(predictions, comparison, output_dir, show)
    metrics = {
        "selected_experiment": selected["experiment"], "selected_epoch": selected["best_epoch"],
        "selected_hidden_sizes": selected["hidden_sizes"], "test_records": len(test),
        "selection_rule": plan["selection_rule"], "input_features": list(FEATURES),
        "target": TARGET, "target_unit": "degrees Celsius",
        "models": comparison.to_dict("records"),
    }
    write_json(output_dir / 'test_metrics.json', metrics)

    remove_trial_checkpoints(output_dir)
    print(f"Selected MLP: {selected['experiment']}")
    print_report_tables("3")


# Part 4: Linked analysis
def category_environment_means(records, category_column):
    columns = [TARGET, "vegetation_index", "impervious_surface_fraction", "building_density"]
    grouped = records.groupby(category_column)
    means = grouped[columns].mean().reindex(CLASSES)
    means.insert(0, "image_count", grouped.size().reindex(CLASSES, fill_value=0))
    return means.rename_axis("image_category").reset_index()


def plot_cross_dataset_patterns(matched, means, temperature_summary, extremes, errors, output_dir, show):
    columns = [TARGET, "vegetation_index", "impervious_surface_fraction", "building_density"]
    indexed_means = means.set_index("image_category")
    standard_deviations = matched.groupby("image_category")[columns].std().reindex(CLASSES)
    names = [CLASS_NAMES[name] for name in CLASSES]
    colors = [COLORS[name] for name in CLASSES]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, column in zip(axes.flat, columns):
        values = indexed_means[column].to_numpy()
        std = standard_deviations[column].to_numpy()
        bars = ax.bar(names, values, yerr=std, capsize=4, color=colors)
        ax.bar_label(bars, fmt="%.2f" if column == TARGET else "%.3f", padding=4)
        ax.set_title(LABELS[column])
        ax.set_ylabel("Mean temperature (°C)" if column == TARGET else "Mean index / fraction")
        ax.set_ylim(0, max(values + std) * 1.25 if column == TARGET else 1)
        ax.grid(axis="y", alpha=0.15)
    fig.suptitle("Known image categories and environmental measurements\n"
                 "All 360 paired records; 120 per category; error bars show within-category SD")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_figure(fig, "01_category_environment_means.png", show, output_dir)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for index, image_class in enumerate(CLASSES):
        row = temperature_summary.loc[image_class]
        ax.hlines(index, row["min"], row["max"], linewidth=5, color=COLORS[image_class])
        ax.scatter(row["mean"], index, s=70, color="white", edgecolor="black", zorder=3)
        ax.text(row["min"], index + 0.18, f"min {row['min']:.2f}", ha="center", fontsize=9)
        ax.text(row["max"], index + 0.18, f"max {row['max']:.2f}", ha="center", fontsize=9)
    ax.set_yticks(range(3), names)
    ax.set_ylim(2.5, -0.5)
    ax.set_xlim(matched[TARGET].min() - 1.5, matched[TARGET].max() + 1.5)
    ax.set_xlabel("Land surface temperature (°C)")
    ax.set_title("Temperature ranges within known categories\nLines: minimum to maximum; white dots: category means")
    ax.grid(axis="x", alpha=0.15)
    fig.tight_layout()
    save_figure(fig, "02_category_temperature_ranges.png", show, output_dir)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, feature in zip(axes, ["vegetation_index", "impervious_surface_fraction"]):
        for image_class in CLASSES:
            subset = matched.loc[matched["image_category"].eq(image_class)]
            ax.scatter(subset[feature], subset[TARGET], s=15, alpha=0.55,
                       color=COLORS[image_class], label=CLASS_NAMES[image_class])
            row = indexed_means.loc[image_class]
            ax.scatter(row[feature], row[TARGET], marker="D", s=90,
                       color=COLORS[image_class], edgecolor="black", zorder=4)
        correlation = matched[[feature, TARGET]].corr().iloc[0, 1]
        ax.set_xlabel(LABELS[feature])
        ax.set_ylabel("Land surface temperature (°C)")
        ax.set_title(f"Overall Pearson r = {correlation:.3f}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.15)
    fig.suptitle("Within- and between-category variation; diamonds mark category means")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_figure(fig, "03_environment_temperature_patterns.png", show, output_dir)

    fig, axes = plt.subplots(3, 2, figsize=(8, 10))
    for row, image_class in enumerate(CLASSES):
        for column, kind in enumerate(["minimum", "maximum"]):
            record = extremes.loc[(extremes["image_category"].eq(image_class)) &
                                  extremes["extreme"].eq(kind)].iloc[0]
            with Image.open(ROOT / record["image_path"]) as image:
                axes[row, column].imshow(image)
            axes[row, column].set_title(
                f"{record['image_id']} | {kind} temperature\n"
                f"{record[TARGET]:.2f} °C | vegetation index {record['vegetation_index']:.3f}", fontsize=9
            )
            axes[row, column].axis("off")
    fig.suptitle("Image–measurement pairs: lowest and highest temperature in each category")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_figure(fig, "04_image_temperature_examples.png", show, output_dir)

    fig, ax = plt.subplots(figsize=(8, 5))
    positions = np.arange(3)
    ax.bar(positions - 0.18, errors["mlp_mae_c"], width=0.36, color="#7565A8", label="MLP")
    ax.bar(positions + 0.18, errors["linear_mae_c"], width=0.36, color="#527D9B", label="Linear Regression")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3)
    ax.set_xticks(positions, names)
    ax.set_ylim(0, max(errors["mlp_mae_c"].max(), errors["linear_mae_c"].max()) * 1.25)
    ax.set_ylabel("Test mean absolute error (°C)")
    ax.set_title("Temperature prediction errors by known image category\n"
                 "Held-out test records only: 24 per category")
    ax.legend()
    ax.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    save_figure(fig, "05_temperature_errors_by_category.png", show, output_dir)


def run_part4(show=False):
    output_dir = ROOT / "outputs" / "part4"
    output_dir.mkdir(parents=True, exist_ok=True)
    group_features = [TARGET, "vegetation_index", "impervious_surface_fraction", "building_density"]
    images = pd.DataFrame([
        {"image_id": path.stem, "image_category": image_class,
         "image_path": path.relative_to(ROOT).as_posix()}
        for image_class in CLASSES
        for path in sorted((DATA_DIR / "satellite_images" / image_class).glob("*.png"))
    ])
    environmental = pd.read_csv(DATA_DIR / "environmental_data.csv").rename(
        columns={"image_class": "csv_image_class"}
    )
    matched = images.merge(environmental, on="image_id", how="outer", validate="one_to_one", indicator=True)
    if not matched["_merge"].eq("both").all() or len(matched) != 360:
        raise ValueError("Expected 360 one-to-one image/environment matches.")
    if not matched["image_category"].eq(matched["csv_image_class"]).all():
        raise ValueError("Image folder categories and CSV categories disagree.")
    matched = matched.drop(columns="_merge")
    manifest_path = ROOT / "outputs" / "split_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    matched = matched.merge(manifest[["image_id", "split"]], on="image_id", validate="one_to_one")
    if len(matched) != 360 or matched["image_id"].nunique() != 360:
        raise ValueError("Split IDs do not cover every matched observation.")
    part2_metrics = read_json(ROOT / 'outputs' / 'part2' / 'test_metrics.json')

    means = category_environment_means(matched, "image_category")
    if not means["image_count"].eq(120).all():
        raise ValueError("Expected 120 observations per known category.")
    means.to_csv(output_dir / "known_category_means.csv", index=False)
    temperature_summary = matched.groupby("image_category")[TARGET].agg(
        ["count", "mean", "std", "median", "min", "max"]
    ).reindex(CLASSES)
    temperature_summary.to_csv(output_dir / "category_temperature_summary.csv")

    extreme_rows = []
    for image_class in CLASSES:
        ordered = matched.loc[matched["image_category"].eq(image_class)].sort_values([TARGET, "image_id"])
        for kind, index in [("minimum", 0), ("maximum", -1)]:
            extreme_rows.append({**ordered.iloc[index].to_dict(), "extreme": kind})
    extremes = pd.DataFrame(extreme_rows)

    correlations = []
    for name, subset in [("all", matched)] + [
        (name, matched.loc[matched["image_category"].eq(name)]) for name in CLASSES
    ]:
        correlations.append({"group": name, "image_count": len(subset), **{
            feature: float(subset[[feature, TARGET]].corr().iloc[0, 1]) for feature in group_features[1:]
        }})
    pd.DataFrame(correlations).to_csv(output_dir / "temperature_correlations_by_category.csv", index=False)

    cnn = pd.read_csv(ROOT / "outputs" / "part2" / "test_predictions.csv")
    regression = pd.read_csv(ROOT / "outputs" / "part3" / "test_predictions.csv")
    test_ids = set(manifest.loc[manifest["split"].eq("test"), "image_id"])
    for frame in [cnn, regression]:
        if not frame["image_id"].is_unique or set(frame["image_id"]) != test_ids or len(frame) != 72:
            raise ValueError("Both prediction files must contain the same 72 held-out IDs.")
    cnn = cnn[["image_id", "image_class", "predicted_class"]].rename(
        columns={"image_class": "cnn_recorded_class", "predicted_class": "cnn_predicted_class"}
    )
    regression = regression[["image_id", "image_class", "actual_temperature_c",
                             "predicted_mlp_c", "predicted_linear_c"]].rename(
        columns={"image_class": "regression_recorded_class"}
    )
    test = matched.loc[matched["image_id"].isin(test_ids)].merge(cnn, on="image_id", validate="one_to_one")
    test = test.merge(regression, on="image_id", validate="one_to_one")
    if not (test["image_category"].eq(test["cnn_recorded_class"]).all() and
            test["image_category"].eq(test["regression_recorded_class"]).all() and
            np.allclose(test[TARGET], test["actual_temperature_c"], rtol=0, atol=1e-12)):
        raise ValueError("Saved predictions do not match current labels or temperatures.")
    test = test.drop(columns=["cnn_recorded_class", "regression_recorded_class", "actual_temperature_c"])
    test["cnn_correct"] = test["cnn_predicted_class"].eq(test["image_category"])
    test["mlp_residual_c"] = test[TARGET] - test["predicted_mlp_c"]
    test["linear_residual_c"] = test[TARGET] - test["predicted_linear_c"]
    if not np.isclose(test["cnn_correct"].mean(), part2_metrics["test_accuracy"]):
        raise ValueError("CNN accuracy differs from the saved final evaluation.")

    known_test_means = category_environment_means(test, "image_category")
    predicted_test_means = category_environment_means(test, "cnn_predicted_class")

    grouping_effect = known_test_means.merge(predicted_test_means, on="image_category",
                                             suffixes=("_known", "_predicted"), validate="one_to_one")
    for feature in ["image_count", *group_features]:
        grouping_effect[f"difference_{feature}"] = (grouping_effect[f"{feature}_predicted"] -
                                                     grouping_effect[f"{feature}_known"])
    grouping_effect.to_csv(output_dir / "cnn_grouping_effect.csv", index=False)

    errors = []
    for image_class in CLASSES:
        subset = test.loc[test["image_category"].eq(image_class)]
        row = {"image_category": image_class, "test_count": len(subset),
               "cnn_accuracy": float(subset["cnn_correct"].mean())}
        for name, column in [("mlp", "predicted_mlp_c"), ("linear", "predicted_linear_c")]:
            difference = subset[column].to_numpy() - subset[TARGET].to_numpy()
            row.update({f"{name}_mae_c": float(np.mean(np.abs(difference))),
                        f"{name}_rmse_c": float(np.sqrt(np.mean(difference ** 2))),
                        f"{name}_bias_pred_minus_actual_c": float(np.mean(difference))})
        errors.append(row)
    errors = pd.DataFrame(errors)
    errors.to_csv(output_dir / "test_model_errors_by_category.csv", index=False)
    plot_cross_dataset_patterns(matched, means, temperature_summary, extremes, errors, output_dir, show)

    temperature_difference = float(
        temperature_summary.loc["urban", "mean"] - temperature_summary.loc["vegetation", "mean"]
    )
    grouping_change = float(
        grouping_effect[[f"difference_{name}" for name in group_features]].abs().to_numpy().max()
    )
    print("Part 4: Connecting images and environmental measurements")
    print_report_tables("4")
    print(f"\nUrban minus Vegetation mean temperature: {temperature_difference:.3f} °C")
    print(f"\nCNN grouping changes on the same test records: "
          f"{grouping_change:.6f}")


# Part 5: PCA
def plot_pca_results(scores, variance, weights, output_dir, show):
    individual = variance["explained_variance_ratio"].to_numpy() * 100
    cumulative = variance["cumulative_explained_variance_ratio"].to_numpy() * 100
    fig, ax = plt.subplots(figsize=(8.5, 5))
    bars = ax.bar(variance["component"], individual, color=["#527D9B", "#3C8D57", "#B8B8B8", "#B8B8B8", "#B8B8B8"],
                  label="Individual explained variance")
    ax.bar_label(bars, labels=[f"{value:.2f}%" for value in individual], padding=3)
    ax.plot(variance["component"], cumulative, marker="o", color="#D17C24", label="Cumulative explained variance")
    ax.set_ylim(0, 110)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance (%)")
    ax.set_title("PCA of five standardized environmental predictors\nFitted on 216 training records only")
    ax.legend(loc="center right", fontsize=8)
    ax.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    save_figure(fig, "01_explained_variance.png", show, output_dir)

    axis_labels = [f"PC{i+1} ({individual[i]:.2f}% of training variance)" for i in range(2)]

    def scatter(ax, subset, title):
        for image_class in CLASSES:
            group = subset.loc[subset["image_class"].eq(image_class)]
            ax.scatter(group["PC1"], group["PC2"], s=23, alpha=0.75,
                       color=COLORS[image_class], label=CLASS_NAMES[image_class])
        ax.axhline(0, color="gray", linewidth=0.6)
        ax.axvline(0, color="gray", linewidth=0.6)
        ax.set_xlabel(axis_labels[0])
        ax.set_ylabel(axis_labels[1])
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.15)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter(ax, scores.loc[scores["split"].eq("train")], "Training records in the first two PCA coordinates (n=216)")
    fig.tight_layout()
    save_figure(fig, "02_training_pc1_pc2.png", show, output_dir)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, split in zip(axes, ["validation", "test"]):
        scatter(ax, scores.loc[scores["split"].eq(split)],
                f"{split.capitalize()} projection (n=72; training PCA fixed)")
        ax.set_xlim(scores["PC1"].min() - 0.3, scores["PC1"].max() + 0.3)
        ax.set_ylim(scores["PC2"].min() - 0.3, scores["PC2"].max() + 0.3)
    fig.tight_layout()
    save_figure(fig, "03_validation_test_projections.png", show, output_dir)

    matrix = weights[["PC1", "PC2"]].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 5))
    heatmap = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks([0, 1], ["PC1", "PC2"])
    ax.set_yticks(range(5), ["Vegetation index", "Impervious surface", "Building density", "Elevation", "Population density"])
    for row in range(5):
        for column in range(2):
            value = matrix[row, column]
            ax.text(column, row, f"{value:+.3f}", ha="center", va="center",
                    color="white" if abs(value) > 0.65 else "black", fontsize=11)
    ax.set_title("PC1 and PC2: coefficients of standardized features")
    fig.colorbar(heatmap, ax=ax, label="Linear-combination coefficient", shrink=0.85)
    fig.tight_layout()
    save_figure(fig, "04_component_weights.png", show, output_dir)


def run_part5(show=False):
    from sklearn.decomposition import PCA

    output_dir = ROOT / "outputs" / "part5"
    (output_dir / "models").mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "outputs" / "split_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    scaler = read_json(ROOT / 'outputs' / 'part3' / 'models' / 'feature_scaler.json')
    assert scaler["feature_names"] == list(FEATURES)
    assert not {TARGET, "image_id", "image_class"}.intersection(FEATURES)
    environmental = pd.read_csv(DATA_DIR / "environmental_data.csv", usecols=["image_id", "image_class", *FEATURES])
    records = manifest[["image_id", "split"]].merge(environmental, on="image_id", validate="one_to_one")
    if len(records) != 360 or not records["image_id"].is_unique:
        raise ValueError("Expected 360 unique matched records.")
    train_mask = records["split"].eq("train").to_numpy()
    train_ids = records.loc[train_mask, "image_id"].tolist()
    if len(train_ids) != 216 or train_ids != scaler["fitted_training_image_ids"]:
        raise ValueError("PCA and the saved scaler must use the same 216 training records.")
    values = records[FEATURES].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(values[train_mask].mean(axis=0), scaler["mean"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(values[train_mask].std(axis=0, ddof=0), scaler["scale"], rtol=1e-12, atol=1e-12)
    standardized = (values - np.array(scaler["mean"])) / np.array(scaler["scale"])

    pca = PCA(n_components=5, svd_solver="full")
    # Fit directions on training predictors only.
    pca.fit(standardized[train_mask])

    # Fix axis signs for consistent plots; geometry is unchanged.
    anchors = {0: "impervious_surface_fraction", 1: "elevation_m"}
    for index, feature in anchors.items():
        if pca.components_[index, FEATURES.index(feature)] < 0:
            pca.components_[index] *= -1
    coordinates = pca.transform(standardized)
    component_names = [f"PC{i+1}" for i in range(5)]
    scores = records[["image_id", "image_class", "split"]].copy()
    for index, name in enumerate(component_names):
        scores[name] = coordinates[:, index]
    scores.to_csv(output_dir / "pca_coordinates.csv", index=False)
    variance = pd.DataFrame({"component": component_names,
                             "explained_variance": pca.explained_variance_,
                             "explained_variance_ratio": pca.explained_variance_ratio_,
                             "cumulative_explained_variance_ratio": np.cumsum(pca.explained_variance_ratio_)})
    variance.to_csv(output_dir / "explained_variance.csv", index=False)
    weights = pd.DataFrame(pca.components_.T, columns=component_names)
    weights.insert(0, "feature", FEATURES)
    weights.to_csv(output_dir / "component_weights.csv", index=False)
    transform = {
        "input_features": list(FEATURES), "feature_scaler": scaler,
        "n_components_fitted": 5, "n_components_displayed": 2,
        "pca_training_mean_standardized": pca.mean_.tolist(),
        "components": pca.components_.tolist(), "explained_variance": pca.explained_variance_.tolist(),
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "singular_values": pca.singular_values_.tolist(),
        "fitted_training_image_ids": train_ids, "fit_records": 216,
        "class_labels_used_for_fit": False, "temperature_used_for_fit": False,
        "sign_orientation": {"PC1": "positive impervious coefficient", "PC2": "positive elevation coefficient"},
    }
    write_json(output_dir / 'models' / 'pca_transform.json', transform)
    plot_pca_results(scores, variance, weights, output_dir, show)
    print("Part 5: PCA | fitted on 216 training records | 5 numerical inputs")
    print(variance.to_string(index=False, float_format=lambda value: f"{value:.6f}"))


def main():
    parser = argparse.ArgumentParser(description="Urban Environment ML")
    parser.add_argument("--part", choices=["1", "2", "3", "4", "5", "all"], default="all",
                        help="Run EDA (1), CNN (2), regression (3), linked analysis (4), PCA (5), or all five")
    parser.add_argument("--show", action="store_true", help="Open plot windows after saving results")
    parser.add_argument("--tables", action="store_true", help="Print saved report tables without retraining")
    args = parser.parse_args()
    if args.tables:
        print_report_tables(None if args.part == "all" else args.part)
        return
    parts = {"1": run_part1, "2": run_part2, "3": run_part3, "4": run_part4, "5": run_part5}
    for number, run in parts.items():
        if args.part in {number, "all"}:
            run(args.show)
    print(f"\nResults saved to: {ROOT / 'outputs'}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
