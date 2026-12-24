import numpy as np
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# ==============================
# НАСТРОЙКИ COSMOHUNTER
# ==============================

SEQUENCE_LENGTH = 50
EPOCHS = 30
BATCH_SIZE = 64

MAD_MULTIPLIER = 6.0

# Сколько обычных точек может разделять две аномалии,
# чтобы мы считали их одним участком.
MERGE_GAP = 2


# ==============================
# ПОДГОТОВКА ДАННЫХ
# ==============================

def create_sequences(features, targets, sequence_length):
    X = []
    y = []

    for i in range(sequence_length, len(features)):
        X.append(features[i - sequence_length:i])
        y.append(targets[i])

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32)
    )


# ==============================
# СОЗДАНИЕ НЕЙРОСЕТИ
# ==============================

def create_model(input_shape):
    model = Sequential([
        Input(shape=input_shape),

        LSTM(32, return_sequences=True),
        Dropout(0.2),

        LSTM(16),
        Dropout(0.2),

        Dense(16, activation="relu"),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    return model


# ==============================
# ПОИСК АНОМАЛЬНЫХ УЧАСТКОВ
# ==============================

def find_segments(mask, errors):
    indices = np.where(mask)[0]

    if len(indices) == 0:
        return []

    groups = []
    current_group = [int(indices[0])]

    for index in indices[1:]:
        index = int(index)

        if index - current_group[-1] <= MERGE_GAP + 1:
            current_group.append(index)
        else:
            groups.append(current_group)
            current_group = [index]

    groups.append(current_group)

    events = []

    for group in groups:
        start = group[0]
        end = group[-1]

        segment_errors = errors[group]

        events.append({
            "start": start,
            "end": end,

            # Количество именно аномальных точек,
            # а не просто длина диапазона.
            "points": len(group),

            "mean_error": float(np.mean(segment_errors)),
            "max_error": float(np.max(segment_errors))
        })

    return events


# ==============================
# ОЦЕНКА КАЧЕСТВА
# ==============================

def evaluate_detection(anomaly_mask, ground_truth_ranges):
    """
    Сравнивает найденные точки с эталонной разметкой.

    ground_truth_ranges:
        список диапазонов (начало, конец),
        включая обе границы.
    """

    total = len(anomaly_mask)

    true_mask = np.zeros(total, dtype=bool)

    for start, end in ground_truth_ranges:
        if start < 0 or end >= total or start > end:
            raise ValueError(
                f"Некорректный диапазон разметки: {start}-{end}"
            )

        true_mask[start:end + 1] = True

    tp = int(np.sum(anomaly_mask & true_mask))
    fp = int(np.sum(anomaly_mask & ~true_mask))
    fn = int(np.sum(~anomaly_mask & true_mask))
    tn = int(np.sum(~anomaly_mask & ~true_mask))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    if precision + recall:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    accuracy = (tp + tn) / total if total else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,

        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,

        "ground_truth_points": int(np.sum(true_mask))
    }


# ==============================
# ГЛАВНЫЙ ДЕТЕКТОР
# ==============================

def detect_anomalies(
    test_data,
    channel_types=None,
    train_data=None,
    ground_truth_ranges=None
):

    if train_data is None:
        raise ValueError("Не передан обучающий файл train_data.")

    train_data = np.asarray(train_data, dtype=np.float32)
    test_data = np.asarray(test_data, dtype=np.float32)

    if train_data.ndim != 2 or test_data.ndim != 2:
        raise ValueError("Данные должны быть двумерными массивами.")

    if train_data.shape[1] != test_data.shape[1]:
        raise ValueError(
            "Количество столбцов train и test не совпадает."
        )

    if len(train_data) <= SEQUENCE_LENGTH + 10:
        raise ValueError("Слишком мало обучающих данных.")

    if len(test_data) <= SEQUENCE_LENGTH:
        raise ValueError("Слишком мало тестовых данных.")

    if not np.all(np.isfinite(train_data)):
        raise ValueError("В train присутствуют NaN или бесконечности.")

    if not np.all(np.isfinite(test_data)):
        raise ValueError("В test присутствуют NaN или бесконечности.")

    np.random.seed(42)
    tf.keras.utils.set_random_seed(42)

    # 1. Нормализация по обучающему набору

    feature_mean = np.mean(train_data, axis=0)
    feature_std = np.std(train_data, axis=0)

    feature_std[feature_std < 1e-8] = 1.0

    train_scaled = (train_data - feature_mean) / feature_std
    test_scaled = (test_data - feature_mean) / feature_std

    # Первый столбец — основная телеметрия

    train_targets = train_scaled[:, 0]
    test_targets = test_scaled[:, 0]

    # 2. Подготовка последовательностей

    X, y = create_sequences(
        train_scaled,
        train_targets,
        SEQUENCE_LENGTH
    )

    split = int(len(X) * 0.8)

    X_train = X[:split]
    y_train = y[:split]

    X_val = X[split:]
    y_val = y[split:]

    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Недостаточно данных для обучения.")

    # 3. Обучение LSTM

    model = create_model(
        input_shape=(
            SEQUENCE_LENGTH,
            train_data.shape[1]
        )
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping],
        shuffle=False,
        verbose=1
    )

    # 4. Определение порога по проверочной выборке

    val_predictions = model.predict(
        X_val,
        verbose=0
    ).flatten()

    val_errors = np.abs(y_val - val_predictions)

    error_median = np.median(val_errors)
    error_mad = np.median(
        np.abs(val_errors - error_median)
    )

    if error_mad < 1e-8:
        threshold = float(np.percentile(val_errors, 99.5))
    else:
        threshold = float(
            error_median
            + MAD_MULTIPLIER * 1.4826 * error_mad
        )

    # 5. Предсказание тестовой выборки

    X_test, _ = create_sequences(
        test_scaled,
        test_targets,
        SEQUENCE_LENGTH
    )

    predictions = model.predict(
        X_test,
        batch_size=BATCH_SIZE,
        verbose=0
    ).flatten()

    actual = test_targets[SEQUENCE_LENGTH:]

    errors = np.abs(actual - predictions)

    # 6. Поиск аномальных точек

    detected = errors > threshold

    anomaly_mask = np.zeros(
        len(test_data),
        dtype=bool
    )

    anomaly_mask[SEQUENCE_LENGTH:] = detected

    full_errors = np.zeros(
        len(test_data),
        dtype=np.float32
    )

    full_errors[SEQUENCE_LENGTH:] = errors

    # 7. Объединение точек в участки

    events = find_segments(
        anomaly_mask,
        full_errors
    )

    total_points = int(np.sum(anomaly_mask))
    total_segments = len(events)

    # 8. Сравнение с разметкой NASA

    metrics = None

    if ground_truth_ranges is not None:
        metrics = evaluate_detection(
            anomaly_mask,
            ground_truth_ranges
        )

    # 9. Формирование результатов

    results = {
        "total_segments": total_segments,
        "total_points": total_points,

        "sensor": "Не определено",
        "degradation": "Не определено",
        "thermal": "Не определено",
        "power": "Не определено",
        "communication": "Не определено",
        "mode": "Не определено",
        "external": "Не определено",

        "threshold": threshold,
        "validation_error": float(np.mean(val_errors)),

        "metrics": metrics
    }

    return results, events
