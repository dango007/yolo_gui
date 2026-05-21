import sys
import os
import time
import cv2
from PyQt5.QtWidgets import (QApplication, QMainWindow, QFileDialog, 
                             QTableWidgetItem, QMessageBox, QHeaderView)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5 import uic

# ==========================================
# 1. 检测工作线程 (分离计算与渲染，防止 UI 假死)
# ==========================================
class DetectionThread(QThread):
    # 定义信号：向主线程传递更新数据
    update_image_signal = pyqtSignal(object)  # 传递处理后的 OpenCV 图像
    update_table_signal = pyqtSignal(dict)    # 传递检测结果字典
    finished_signal = pyqtSignal()            # 任务完成信号

    def __init__(self, model_path, file_path):
        super().__init__()
        self.model_path = model_path
        self.file_path = file_path
        self._is_running = True

    def run(self):
        """核心检测逻辑应在此处实现"""
        # 模拟加载模型
        print(f"Loading model from: {self.model_path}")
        time.sleep(1) # 模拟模型加载耗时

        # 读取图像 (此处假设是单张图片，如果是视频需要写 cv2.VideoCapture 循环)
        img = cv2.imread(self.file_path)
        if img is None:
            return

        # 模拟深度学习推理过程
        for i in range(1, 4):  # 模拟检测到了3个缺陷
            if not self._is_running:
                break
            
            # 模拟推理耗时
            time.sleep(0.5) 
            
            # 模拟检测结果
            x1, y1, x2, y2 = 50 * i, 50 * i, 150 * i, 150 * i
            conf = 0.85 + (i * 0.03)
            cls_name = "Scratch"
            
            # 在图像上绘制 BBox
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, f"{cls_name} {conf:.2f}", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            # 封装该目标的检测信息
            result_data = {
                "class": cls_name,                 # 对应你的 "新建列"
                "confidence": f"{conf:.2f}",       # 对应 "置信度"
                "filename": os.path.basename(self.file_path), # 对应 "文件名"
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),   # 对应 "检测时间"
                "index": str(i),                   # 对应 "序号"
                "coordinates": f"[{x1},{y1},{x2},{y2}]"       # 对应 "缺陷坐标"
            }

            # 发送信号更新 UI
            self.update_image_signal.emit(img)
            self.update_table_signal.emit(result_data)

        self.finished_signal.emit()

    def stop(self):
        self._is_running = False


# ==========================================
# 2. 主界面控制器 (处理用户交互与视图更新)
# ==========================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        # 加载 UI 文件 (确保 detect.ui 与此脚本在同一目录下)
        uic.loadUi('detect.ui', self)

        self.model_path = ""
        self.file_path = ""
        self.detect_thread = None

        self.init_ui()
        self.bind_signals()

    def init_ui(self):
        """初始化 UI 状态与表格设置"""
        # 修复 UI 设计中缺失的表格配置
        self.tableWidget.setColumnCount(6)
        # 将 "新建列" 修正为 "缺陷类别"
        self.tableWidget.setHorizontalHeaderLabels(
            ["缺陷类别", "置信度", "文件名", "检测时间", "序号", "缺陷坐标"]
        )
        self.tableWidget.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        
        # 强制标签缩放内容，否则大图只显示左上角
        self.label_origin_image.setScaledContents(True)
        self.label_result_image.setScaledContents(True)

        self.Detect_stop.setEnabled(False)

    def bind_signals(self):
        """绑定按钮点击事件"""
        self.model_select.clicked.connect(self.select_model)
        self.File_choose.clicked.connect(self.select_file)
        self.Detect_start.clicked.connect(self.start_detection)
        self.Detect_stop.clicked.connect(self.stop_detection)

    def select_model(self):
        """选择权重文件"""
        path, _ = QFileDialog.getOpenFileName(
            self, "选择模型文件", "", "Model Files (*.pt *.onnx *.weights)"
        )
        if path:
            self.model_path = path
            self.statusbar.showMessage(f"已选择模型: {self.model_path}")

    def select_file(self):
        """选择待检测图片并预览"""
        path, _ = QFileDialog.getOpenFileName(
            self, "选择待检测图像", "", "Image Files (*.png *.jpg *.jpeg *.bmp)"
        )
        if path:
            self.file_path = path
            self.statusbar.showMessage(f"已选择文件: {self.file_path}")
            # 渲染原图
            self.display_image(self.file_path, self.label_origin_image)
            # 清空结果区域
            self.label_result_image.clear()
            self.tableWidget.setRowCount(0)

    def start_detection(self):
        """启动检测流程"""
        if not self.model_path:
            QMessageBox.warning(self, "警告", "请先选择检测模型！")
            return
        if not self.file_path:
            QMessageBox.warning(self, "警告", "请先选择待检测文件！")
            return

        # 切换按钮状态
        self.Detect_start.setEnabled(False)
        self.Detect_stop.setEnabled(True)
        self.model_select.setEnabled(False)
        self.File_choose.setEnabled(False)
        self.statusbar.showMessage("检测中...")

        # 启动工作线程
        self.detect_thread = DetectionThread(self.model_path, self.file_path)
        self.detect_thread.update_image_signal.connect(self.update_result_image)
        self.detect_thread.update_table_signal.connect(self.update_table)
        self.detect_thread.finished_signal.connect(self.detection_finished)
        self.detect_thread.start()

    def stop_detection(self):
        """强行中断检测"""
        if self.detect_thread and self.detect_thread.isRunning():
            self.detect_thread.stop()
            self.detect_thread.wait() # 确保线程完全退出
            self.statusbar.showMessage("检测已中止")
            self.detection_finished()

    def detection_finished(self):
        """检测完成的收尾工作"""
        self.Detect_start.setEnabled(True)
        self.Detect_stop.setEnabled(False)
        self.model_select.setEnabled(True)
        self.File_choose.setEnabled(True)
        if self.statusbar.currentMessage() == "检测中...":
            self.statusbar.showMessage("检测完成")

    def display_image(self, img_source, label_widget):
        """
        通用图像渲染函数：支持路径或 OpenCV 数组。
        将图像转换为 QPixmap 并渲染到 QLabel。
        """
        if isinstance(img_source, str):
            pixmap = QPixmap(img_source)
        else:
            # OpenCV (BGR) 转 QImage (RGB)
            img_rgb = cv2.cvtColor(img_source, cv2.COLOR_BGR2RGB)
            h, w, ch = img_rgb.shape
            bytes_per_line = ch * w
            q_img = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img)
            
        label_widget.setPixmap(pixmap)

    def update_result_image(self, img_array):
        """接收线程信号，更新右侧结果图像"""
        self.display_image(img_array, self.label_result_image)

    def update_table(self, data):
        """接收线程信号，追加表格数据"""
        row_position = self.tableWidget.rowCount()
        self.tableWidget.insertRow(row_position)
        
        # 对应列顺序写入数据
        self.tableWidget.setItem(row_position, 0, QTableWidgetItem(data["class"]))
        self.tableWidget.setItem(row_position, 1, QTableWidgetItem(data["confidence"]))
        self.tableWidget.setItem(row_position, 2, QTableWidgetItem(data["filename"]))
        self.tableWidget.setItem(row_position, 3, QTableWidgetItem(data["time"]))
        self.tableWidget.setItem(row_position, 4, QTableWidgetItem(data["index"]))
        self.tableWidget.setItem(row_position, 5, QTableWidgetItem(data["coordinates"]))

        # 滚动条自动追踪至最新行
        self.tableWidget.scrollToBottom()


if __name__ == '__main__':
    # 适配高分辨率屏幕
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())