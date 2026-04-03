import cv2
import insightface
import numpy as np

# ======================================
# 配置（你只需要改这里）#使用镜像站：https://hf-mirror.com
# ======================================
SOURCE_IMG_PATH = "data/face.png"
MODEL_PATH = "data/inswapper_128_int8.onnx"               # 模型文件（放同目录）
# ======================================

# 开关状态：True=换脸开启，False=显示原图
swap_enabled = False

# 加载模型（MAC CPU 专用）
app = insightface.app.FaceAnalysis(providers=['CPUExecutionProvider'])
app.prepare(ctx_id=-1, det_size=(320, 320))

# 加载本地模型，不下载
swapper = insightface.model_zoo.get_model(MODEL_PATH, download=False)

# 加载源人脸
source_img = cv2.imread(SOURCE_IMG_PATH)
source_faces = app.get(source_img)
source_face = source_faces[0]

# 打开摄像头
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("✅ 启动成功！")
print("👉 按 1 开启换脸")
print("👉 按 2 关闭换脸（显示自己）")
print("👉 按 Q 退出")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 复制原图，避免反复修改
    display_frame = frame.copy()

    # 只有开启换脸才执行
    if swap_enabled:
        faces = app.get(display_frame)
        for face in faces:
            display_frame = swapper.get(display_frame, face, source_face, paste_back=True)

    # 显示状态
    status = "换脸：ON" if swap_enabled else "换脸：OFF"
    cv2.putText(display_frame, status, (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # 显示画面
    cv2.imshow("FaceSwap - 1换脸 2恢复", display_frame)

    # 键盘控制
    key = cv2.waitKey(1) & 0xFF
    if key == ord('1'):
        swap_enabled = True
    elif key == ord('2'):
        swap_enabled = False
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
