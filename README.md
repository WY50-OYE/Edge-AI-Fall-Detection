# 🏃‍♂️ 基于香橙派5 Plus与STM32的边缘AI跌倒检测系统 (Edge-AI Fall Detection)

![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![Hardware](https://img.shields.io/badge/Hardware-RK3588S%20%7C%20STM32F103-green.svg)
![Framework](https://img.shields.io/badge/Framework-FastAPI%20%7C%20RKNN-orange.svg)
![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)

## 📖 项目简介
本项目是一个**纯端侧（Edge AI）**的智能跌倒检测与本地声光联动报警系统。系统采用 **香橙派 5 Plus** 作为边缘计算节点，利用其内置的 RKNPU 加速运行 `YOLOv8-pose` 模型，实时提取画面中的人体骨骼关键点并判定跌倒行为。一旦检测到跌倒，系统将通过 USB 串口向 **STM32** 微控制器发送告警指令，触发实时的声光报警硬件。

> **核心优势**：全流程无需依赖云端网络，断网环境下依然可独立完成“图像采集 -> AI推理 -> 报警联动”，具有极低延迟、高隐私保护的特性。

## ✨ 核心功能亮点
- 🧠 **端侧 NPU 加速推理**：使用 `rknn-toolkit2` 将 ONNX 模型转换为 `.rknn` 格式，部署于 RK3588S 的 NPU，实测纯 NPU 推理帧率可达 **30+ FPS**。
- 🖥️ **Web 实时监控大屏**：基于 FastAPI 构建，通过 MJPEG 协议推流。网页端不仅展示实时画面和骨骼关键点，还能记录活跃目标追踪（Tracking）状态与历史警报日志。
- 🔌 **高可靠的软硬件联动**：
  - **香橙派端**：采用 `glob` 自动扫描寻找串口设备（解决 Linux USB 端口动态分配变化问题），利用 `PySerial` 发送控制指令。
  - **STM32端**：基于 HAL 库编写，采用**非阻塞状态机**控制蜂鸣器与 LED，确保报警期间不阻塞串口接收，随时可响应解除指令。
- 🛡️ **防抖与异常处理**：具备状态锁（State Lock）机制，仅在跌倒状态切换时发送一次指令，避免高频串口通信导致卡顿。

## 🏗️ 系统架构拓扑
```text
[USB Camera] ---> [Orange Pi 5 Plus (RK3588S)]
                         |  (1. OpenCV 采集)
                         |  (2. YOLOv8-pose 实时推理)
                         |  (3. 骨骼关键点分析/跌倒判定)
                         |
                         +---> [Web UI] (FastAPI + MJPEG 监控大屏)
                         |
                         |  (4. USB Serial 串口通信, 115200 波特率)
                         v
                  [STM32F103C8T6]
                         |  (5. 串口中断接收解析)
                         |  (6. 状态机非阻塞控制)
                         |
             +-----------+-----------+
             |                       |
     [有源蜂鸣器 (长鸣)]   [LED 指示灯 (闪烁)]
```
## 🛠️ 软硬件环境

### 硬件清单

- 主控板：Orange Pi 5 Plus (RK3588S, 8GB RAM)
- 协处理器：STM32F103C8T6 核心板
- 传感器：USB 免驱摄像头 (支持 1080P)
- 报警外设：有源蜂鸣器 (低电平触发)、LED 发光二极管
- 通信模块：USB 转 TTL 串口模块 (CH340/CP2102)

### 软件环境

- **香橙派端**：Ubuntu 22.04, Python 3.10, `rknn-toolkit-lite2`, `opencv-python`, `fastapi`, `uvicorn`, `pyserial`
- **STM32端**：STM32CubeMX, Keil MDK-ARM, HAL 库

## 🚀 快速开始

### 1. 香橙派端部署 (Orange Pi)

确保已安装相关依赖包，将模型转换为 `.rknn` 后，在终端运行主程序：

```bash
# 进入代码目录
cd orangepi
# 启动检测服务 (自动挂载串口与摄像头)
python3 web_detection.py --model_path yolov8_pose.rknn --camera_id 0
运行成功后，在香橙派或局域网电脑的浏览器访问 http://127.0.0.1:8000 即可查看监控大屏。
```

2. STM32 端部署 (STM32)
使用 Keil MDK 打开 stm32/MDK-ARM/serial_code.uvprojx。

编译并烧录至 STM32 核心板。

通信协议：串口波特率 115200。

收到字符 '1'：触发报警（蜂鸣器响，LED闪烁）。

收到字符 '0'：解除报警。

📸 界面与实物展示
<img width="1275" height="661" alt="image" src="https://github.com/user-attachments/assets/4cf6b460-a680-491c-b8bc-910a9f9471d4" />
<img width="3072" height="4096" alt="ec88fd154c994a3a1ab2571ae77bb8c3" src="https://github.com/user-attachments/assets/cfdbbfee-3a67-4bf1-8d26-5a606f15da54" />

👨‍💻 作者
[WY50-OYE] - 本科生（挑战杯）

项目地址：https://github.com/WY50-OYE/Edge-AI-Fall-Detection
