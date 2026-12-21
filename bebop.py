from tkinter import *
import tkinter
from tkinter import filedialog
from anomaly_detector import detect_anomalies
import numpy as np

#окно
window = tkinter.Tk()

#свойства окна
window["bg"] = "#A9A9A9"
window.title("CosmoHunter")
window.geometry("450x700")
window.resizable(width=False, height=False)

#рамка, где размещаются все элементы
frame = Frame(window, bg = "#A9A9A9")
frame.place(relwidth = 1, relheight = 1)

#функция для проверки и выбора файлика
def selc_file():
    file = filedialog.askopenfilename(
        title = "Выберите файл базы данных",
        filetypes=[("NumPy файлы", "*.npy")]
    )
    if file:
        file_entry.delete(0, tkinter.END)
        file_entry.insert(0, file)

#заголовок
label = tkinter.Label(window, text="Выберите файл базы данных", font=("Courier New", 14))
label["bg"] = "#A9A9A9"
label.pack(pady=20)

#поле для пути к файлу
file_entry = tkinter.Entry(window, width=50)
file_entry.pack(pady=10)

#кнопка выбора файла
brws_btn = tkinter.Button(window, text="Обзор", font="Courier", command=selc_file)
brws_btn.pack(pady=10)

data = np.load("dataset.npy", allow_pickle=False)

channel_types = {
    0: "temperature",
    1: "voltage",
    2: "current",
    3: "orientation",
    4: "sensor"
}

results, events = detect_anomalies(data, channel_types)

total_anomalies = results["total"]
sensor_errors = results["sensor"]
equipment_degradation = results["degradation"]
thermal_anomalies = results["thermal"]
power_anomalies = results["power"]
communication_errors = results["communication"]
mode_transitions = results["mode"]
external_impacts = results["external"]

window.mainloop()
