# app.py
from tkinter import Tk
from src.ui import GrainSizeApp

def main():
    root = Tk()
    app = GrainSizeApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
