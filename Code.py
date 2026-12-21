from tkinter import *
import tkinter
from tkinter import filedialog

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
label.place(relx = 0.3, rely = 0.75, relwidth = 0.4, relheight = 0.1)
label.pack(pady=20)

# Поле для пути к файлу
file_entry = tkinter.Entry(window, width=50)
file_entry.pack(pady=10)

#кнопка выбора файла
brws_btn = tkinter.Button(window, text="Обзор", font="Courier", command=selc_file)
brws_btn.pack(pady=10)

window.mainloop()
