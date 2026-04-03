import streamlit as st
import cv2
import insightface
import numpy as np
from PIL import Image
import os
import time

# ======================================
#使用镜像站：https://hf-mirror.com
# 配置 streamlit run RealTimeFaceSwap.py --server.port 5000 --server.address 0.0.0.0
# ======================================
# 直接使用相对路径 (相对于运行目录)
SOURCE_IMG_PATH = "./data/face.png"
MODEL_PATH = "./data/inswapper_128.onnx"
# ======================================
st.set_page_config(
    page_title="刘朝阳 AI 换脸",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 自定义 CSS 样式
st.markdown("""
    <style>
    /* 隐藏默认的侧边栏 */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* 隐藏右上角的 running 状态 */
    header {visibility: hidden;}

    /* 标题居中 */
    h1 {
        text-align: center;
    }

    /* 扩大图片显示区域 */
    .stImage > div {
        max-width: 100% !important;
    }

    /* 调整列宽 */
    .element-container {
        max-width: 100% !important;
    }

    /* Toast 弹窗样式 - 居中显示 */
    .toast-center-container {
        position: fixed;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        z-index: 9999;
    }

    .toast-success {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px 40px;
        border-radius: 15px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        font-size: 18px;
        font-weight: bold;
        text-align: center;
        animation: zoomIn 0.5s ease-out, fadeOut 0.5s ease-in 2.5s forwards;
    }

    @keyframes zoomIn {
        from {
            transform: scale(0.5);
            opacity: 0;
        }
        to {
            transform: scale(1);
            opacity: 1;
        }
    }

    @keyframes fadeOut {
        from {
            opacity: 1;
            transform: scale(1);
        }
        to {
            opacity: 0;
            transform: scale(0.8);
        }
    }

    /* 隐藏 Switch 的问号提示图标 */
    .stToggle [data-testid="stWidgetHelp"] {
        display: none !important;
    }
    </style>
""", unsafe_allow_html=True)

# 标题居中显示
st.markdown("<h1>🎭 刘朝阳 AI 换脸 Web 版</h1>", unsafe_allow_html=True)

# 注释掉副标题
# st.markdown("### 刘朝阳实时人脸识别与替换系统")

# 检查文件是否存在
if not os.path.exists(SOURCE_IMG_PATH):
    st.error(f"源图片不存在:{SOURCE_IMG_PATH}")
    st.info("请将人脸图片放到桌面，命名为 face.png")
    st.stop()

if not os.path.exists(MODEL_PATH):
    st.error(f"模型文件不存在:{MODEL_PATH}")
    st.info("请下载 inswapper_128.onnx 到桌面")
    st.stop()

# 顶部控制面板 - 右上角对齐
col_control_l, col_control_r = st.columns([10, 1])
with col_control_r:
    swap_enabled = st.toggle("", value=False, key="swap_toggle")

st.markdown("---")


# 初始化 - 使用缓存
@st.cache_resource
def load_models():
    """加载所有模型"""
    with st.spinner("正在初始化模型..."):
        try:
            analysis_app = insightface.app.FaceAnalysis(providers=['CPUExecutionProvider'])
            analysis_app.prepare(ctx_id=-1, det_size=(320, 320))
            swapper = insightface.model_zoo.get_model(MODEL_PATH, download=False)
            source_img = cv2.imread(SOURCE_IMG_PATH)
            source_faces = analysis_app.get(source_img)

            if len(source_faces) == 0:
                st.error("源图片中未检测到人脸!")
                return None, None, None

            return analysis_app, swapper, source_faces[0]
        except Exception as e:
            st.error(f"模型加载失败:{e}")
            return None, None, None


# 加载模型
analysis_app, swapper, source_face = load_models()

if analysis_app is None:
    st.stop()

# Toast 弹窗 - 模型加载完成（居中显示，3 秒后自动消失）
toast_container = st.container()
with toast_container:
    st.markdown("""
        <div class="toast-center-container">
            <div class="toast-success">
                ✨ 模型加载完成！
            </div>
        </div>
    """, unsafe_allow_html=True)

time.sleep(1)  # 等待 3 秒
toast_container.empty()  # 清空容器，弹窗消失

# 摄像头初始化
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    st.error("无法打开摄像头")
    st.stop()

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# 显示区域 - 扩大图片显示
col1, col2 = st.columns(2)

with col1:
    st.subheader("原始画面")
    placeholder1 = st.empty()

with col2:
    st.subheader("换脸画面")
    placeholder2 = st.empty()

# 状态显示
status_placeholder = st.empty()

# 主循环
frame_count = 0
while True:
    ret, frame = camera.read()
    if not ret:
        st.error("无法读取摄像头画面")
        break

    # 显示原始画面
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    placeholder1.image(frame_rgb, channels="RGB", use_column_width=True)

    # 处理换脸
    if swap_enabled:
        try:
            faces = analysis_app.get(frame)
            if len(faces) > 0:
                result_frame = frame.copy()
                for face in faces:
                    result_frame = swapper.get(result_frame, face, source_face, paste_back=True)
                result_rgb = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)
                placeholder2.image(result_rgb, channels="RGB", use_column_width=True)
                status_placeholder.success("🎨 换脸进行中...")
            else:
                placeholder2.image(frame_rgb, channels="RGB", use_column_width=True)
                status_placeholder.info("ℹ️ 未检测到人脸")
        except Exception as e:
            placeholder2.image(frame_rgb, channels="RGB", use_column_width=True)
            status_placeholder.error(f"❌ 处理失败:{e}")
    else:
        placeholder2.image(frame_rgb, channels="RGB", use_column_width=True)
        status_placeholder.info("⛔ 换脸已关闭")

    frame_count += 1

# 清理资源
camera.release()
cv2.destroyAllWindows()
