from tkinter import *
import tkinter
from tkinter import filedialog, messagebox
import numpy as np
from anomaly_detector import detect_anomalies

#функция для проверки и выбора файлика
def selc_file():
    file = filedialog.askopenfilename(
        title = "Выберите файл базы данных",
        filetypes=[("NumPy файлы", "*.npy")]
    )
    if file:
        file_entry.delete(0, tkinter.END)
        file_entry.insert(0, file)

#функция для вывода реезультатов на поле
def update_results(results):
    result_text.config(state=tkinter.NORMAL)
    result_text.delete("1.0", tkinter.END)

    lines = [
        f"Всего аномалий: {results['total']}",
        f"Сбои датчиков: {results['sensor']}",
        f"Деградация оборудования: {results['degradation']}",
        f"Тепловые аномалии: {results['thermal']}",
        f"Аномалии питания: {results['power']}",
        f"Сбои связи: {results['communication']}",
        f"Переходы режимов: {results['mode']}",
        f"Внешние воздействия: {results['external']}"
    ]

    result_text.insert(tkinter.END, "\n\n".join(lines))
    result_text.config(state=tkinter.DISABLED)

#!!!ФУНКЦИЯ ДЛЯ ВЫЯВЛЕНИЯ АНОМАЛИЙ!!!
def analyze():
    file_path = file_entry.get()

    if not file_path:
        messagebox.showwarning(
            "Внимание",
            "Сначала выберите файл!"
        )
        return

    try:
        data = np.load(file_path, allow_pickle=False)

        channel_types = {
            0: "temperature",
            1: "voltage",
            2: "current",
            3: "orientation",
            4: "sensor"
        }

        results, events = detect_anomalies(data, channel_types)

        messagebox.showinfo("Результат",f"Найдено аномалий: {results['total']}")

    except Exception as error:
        messagebox.showerror("Ошибка", str(error))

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

#поле с начальными значениями
initial_text = (
    "Всего аномалий: ~\n\n"
    "Сбои датчиков: ~\n\n"
    "Деградация оборудования: ~\n\n"
    "Тепловые аномалии: ~\n\n"
    "Аномалии питания: ~\n\n"
    "Сбои связи: ~\n\n"
    "Переходы режимов: ~\n\n"
    "Внешние воздействия: ~"
)

result_text.insert(tkinter.END, initial_text)
result_text.config(state=tkinter.DISABLED)

window.mainloop()
