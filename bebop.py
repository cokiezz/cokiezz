from tkinter import *
import tkinter
from tkinter import filedialog, messagebox

import numpy as np
from anomaly_detector import detect_anomalies

import sys
import os
import traceback

def log_error(error):
    if getattr(sys, "frozen", False):
        folder = os.path.dirname(sys.executable)
    else:
        folder = os.path.dirname(os.path.abspath(__file__))

    path = os.path.join(folder, "debug.log")

    with open(path, "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 50 + "\n")
        f.write(str(error))
        f.write("\n")

#функция для проверки и выбора файлика
def selc_file():
    file = filedialog.askopenfilename(
        title = "Выберите файл базы данных",
        filetypes=[("NumPy файлы", "*.npy")]
    )
    if file:
        file_entry.delete(0, tkinter.END)
        file_entry.insert(0, file)

def handle_exception(exc_type, exc_value, exc_traceback):
    error = "".join(
        traceback.format_exception(
            exc_type, exc_value, exc_traceback
        )
    )
    log_error(error)

sys.excepthook = handle_exception

#функция для вывода реезультатов на поле
def show_message(message):
    result_text.config(state=tkinter.NORMAL)
    result_text.delete("1.0", tkinter.END)
    result_text.insert(tkinter.END, message)
    result_text.config(state=tkinter.DISABLED)

#функция для структурирования результатов в поле
def update_results(results, events):
    lines = [
        "РЕЗУЛЬТАТЫ АНАЛИЗА",
        "",
        f"Всего аномальных участков: {results['total_segments']}",
        f"Всего аномальных точек: {results['total_points']}",
        f"Порог ошибки: {results['threshold']:.5f}",
        "",
        "НАЙДЕННЫЕ АНОМАЛИИ",
        ""
    ]

    if events:
        for i, event in enumerate(events, start=1):
            lines.extend([
                f"Участок №{i}",
                f"Начало: {event['start']}",
                f"Конец: {event['end']}",
                f"Количество точек: {event['points']}",
                f"Средняя ошибка: {event['mean_error']:.5f}",
                f"Максимальная ошибка: {event['max_error']:.5f}",
                ""
            ])
    else:
        lines.append("Аномалий не обнаружено.\n")

    # Оценка качества по эталонной разметке
    metrics = results["metrics"]

    if metrics is not None:
        lines.extend([
            "ОЦЕНКА КАЧЕСТВА ПО NASA",
            "",
            f"Эталонных точек: {metrics['ground_truth_points']}",
            f"TP (верно найдено): {metrics['tp']}",
            f"FP (ложные срабатывания): {metrics['fp']}",
            f"FN (пропущенные точки): {metrics['fn']}",
            f"TN (верно определена норма): {metrics['tn']}",
            "",
            f"Precision: {metrics['precision'] * 100:.2f}%",
            f"Recall: {metrics['recall'] * 100:.2f}%",
            f"F1-score: {metrics['f1'] * 100:.2f}%",
            f"Accuracy: {metrics['accuracy'] * 100:.2f}%",
            ""
        ])

    lines.extend([
        "КЛАССИФИКАЦИЯ АНОМАЛИЙ",
        "",
        f"Сбои датчиков: {results['sensor']}",
        f"Деградация оборудования: {results['degradation']}",
        f"Тепловые аномалии: {results['thermal']}",
        f"Аномалии питания: {results['power']}",
        f"Сбои связи: {results['communication']}",
        f"Переходы режимов: {results['mode']}",
        f"Внешние воздействия: {results['external']}"
    ])

    show_message("\n".join(lines))

#!!!ФУНКЦИЯ ДЛЯ ВЫЯВЛЕНИЯ АНОМАЛИЙ!!!
def analyze():
    from pathlib import Path

    file_path = file_entry.get().strip()

    if not file_path:
        show_message("Ошибка: сначала выберите файл test/S-1.npy!")
        return

    show_message("Загрузка данных и обучение нейросети...\nПожалуйста, подождите.")

    try:
        # Загружаем тестовый файл
        test_data = np.load(file_path, allow_pickle=False)

        # Автоматически ищем train/S-1.npy
        test_path = Path(file_path)
        train_path = test_path.parent.parent / "train" / test_path.name

        if not train_path.exists():
            raise FileNotFoundError(
                "Не найден обучающий файл:\n"
                f"{train_path}\n\n"
                "Проверьте, что папки train и test находятся "
                "рядом друг с другом."
            )

        train_data = np.load(train_path, allow_pickle=False)

        results, events = detect_anomalies(
            test_data,
            train_data=train_data,
            ground_truth_ranges=[(5300, 5747)]
            if test_path.stem == "S-1"
            else None
        )

        update_results(results, events)

    except Exception as e:
        import traceback

        error_text = traceback.format_exc()

        if getattr(sys, "frozen", False):
            folder = os.path.dirname(sys.executable)
        else:
            folder = os.path.dirname(os.path.abspath(__file__))

        log_path = os.path.join(folder, "error.log")

        with open(log_path, "w", encoding="utf-8") as file:
            file.write(error_text)

        show_message(
            "ОШИБКА ПРИ АНАЛИЗЕ",
            error_text
        )


#окно
window = tkinter.Tk()

#свойства окна
window["bg"] = "black"
window.title("CosmoHunter")
window.geometry("450x700")
window.resizable(width=False, height=False)

#своёства интерфейса
BG = "#1e2025"
PANEL = "#30333b"
TEXT = "#e5e9f0"
ACCENT = "#72c7ff"
FONT = "Consolas"

#рамка, где размещаются все элементы
frame = Frame(window, bg = "black")
frame.place(relwidth = 1, relheight = 1)

#заголовок
title = tkinter.Label(window, text="COSMO HUNTER", font=(FONT, 20, "bold"), bg=BG, fg=ACCENT)
title.pack(pady=(20, 15))

#кнопка выбора файла
label = tkinter.Label(window, text="Выберите файл .npy", font=(FONT, 12, "bold"), bg=BG, fg=ACCENT)
label.pack(pady=5)

file_entry = tkinter.Entry(window, font=(FONT, 11), bg=PANEL, fg=TEXT, insertbackground=TEXT, relief="flat")
file_entry.pack(fill="x", padx=20, ipady=6, pady=5)

browse_button = tkinter.Button(window, text="Обзор", font=(FONT, 11, "bold"), bg=BG, fg=ACCENT, command=selc_file, relief="flat")
browse_button.pack(pady=5, ipadx=20, ipady=3)

start_button = tkinter.Button(window, text="Начать анализ", font=(FONT, 12, "bold"), bg=ACCENT, fg=BG, command=analyze, relief="flat")
start_button.pack(pady=10, ipadx=15, ipady=5)

#заголовок результатов
result_label = tkinter.Label(window, text="Результаты анализа", font=(FONT, 14, "bold"), bg=BG, fg=ACCENT)
result_label.pack(pady=(10, 5))

#поле с результатами
result_text = tkinter.Text(window, font=(FONT, 11), bg=PANEL, fg=TEXT, relief="flat", wrap="word", padx=12, pady=12)
result_text.pack(fill="both", expand=True, padx=20, pady=(5, 20))

window.mainloop()
