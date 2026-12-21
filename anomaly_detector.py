import numpy as np


def detect_anomalies(data, channel_types):

    # Итоговые счётчики
    results = {
        "total": 0,
        "sensor": 0,
        "degradation": 0,
        "thermal": 0,
        "power": 0,
        "communication": 0,
        "mode": 0,
        "external": 0
    }

    events = []

    def add_event(category, channel, start, end):
        results[category] += 1

        events.append({
            "category": category,
            "channel": channel,
            "start": start,
            "end": end
        })

    # Проверяем размерность массива
    if data.ndim == 1:
        data = data.reshape(-1, 1)

    if data.ndim != 2:
        raise ValueError("Ожидается массив: время × каналы")

    for channel in range(data.shape[1]):

        values = data[:, channel].astype(float)

        valid = np.isfinite(values)

        # 1. Пропуски и бесконечные значения
        for start, end in find_segments(~valid):
            add_event(
                "communication", channel, start, end
            )

        if valid.sum() < 10:
            continue

        clean = values[valid]

        median = np.median(clean)

        # Устойчивая оценка разброса
        mad = np.median(np.abs(clean - median))
        sigma = 1.4826 * mad

        if sigma < 1e-8:
            sigma = max(np.std(clean), 1e-8)

        # 2. Поиск резких выбросов
        spikes = valid & (
            np.abs(values - median) > 5 * sigma
        )

        kind = channel_types.get(channel, "sensor")

        category = {
            "temperature": "thermal",
            "voltage": "power",
            "current": "power",
            "orientation": "external"
        }.get(kind, "sensor")

        for start, end in find_segments(spikes):
            add_event(category, channel, start, end)

        # 3. Поиск залипания датчика
        same = np.zeros(len(values), dtype=bool)

        same[1:] = (
            valid[1:] & valid[:-1]
            & (np.diff(values) == 0)
        )

        for start, end in find_segments(same):
            if end - start + 1 >= 20:
                add_event(
                    "sensor", channel, start - 1, end
                )

        # 4. Поиск постепенного дрейфа
        window = 50

        for start in range(0, len(values) - window + 1, window):

            part = values[start:start + window]

            if not np.all(np.isfinite(part)):
                continue

            first = np.mean(part[:10])
            last = np.mean(part[-10:])

            if abs(last - first) > 3 * sigma:
                add_event(
                    "degradation",
                    channel,
                    start,
                    start + window - 1
                )

    results["total"] = len(events)

    return results, events


def find_segments(mask):
    """Находит непрерывные участки True."""

    padded = np.concatenate(([False], mask, [False]))

    changes = np.diff(padded.astype(int))

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0] - 1

    return zip(starts, ends)
