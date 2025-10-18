
import os #设置环境变量
import warnings #忽略警告信息

from FaceRecognition import Face_MainWindow #导入自定义的人脸识别系统的主窗口模块
from sys import argv, exit #处理命令行参数和退出应用程序
from PyQt5.QtWidgets import QApplication, QMainWindow
# 设置环境变量、警告过滤器
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3" #将 TensorFlow 的日志级别设置为最低以隐藏信息
warnings.filterwarnings(action='ignore') #忽略所有警告信息
import sys
from PyQt5 import QtCore, QtGui, QtWidgets

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    MainWindow = QtWidgets.QMainWindow()
    ui = Ui_MainWindow()
    ui.setupUi(MainWindow)
    MainWindow.show()
    sys.exit(app.exec_())
