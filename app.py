from hashlib import sha256
from pathlib import Path

import numpy as np
import streamlit as st

from src.detectors.system import (
    EdgeRecognitionSystem,
    binary_raster,
    decode_image,
    encode_edge_png,
)


ALGORITHMS = (
    ("canny", "Canny"),
    ("raw_rf", "原始随机森林"),
    ("optimized_rf", "优化随机森林"),
)
PROFILE_NAMES = {"biped": "BIPEDv2", "bsds500": "BSDS500"}


@st.cache_resource
def load_system():
    return EdgeRecognitionSystem()


def render_results(image, result, filename):
    st.subheader("图像与边缘概率")
    original, probability = st.columns(2)
    with original:
        st.markdown("**原始图像**")
        st.image(image, channels="BGR", width="stretch")
    with probability:
        st.markdown("**随机森林边缘概率图**")
        grayscale = np.rint(np.clip(result.probability, 0, 1) * 255).astype(np.uint8)
        st.image(grayscale, width="stretch", clamp=True)
        st.caption("白色表示较高的边缘概率，黑色表示较低的边缘概率。")

    st.subheader("边缘检测对比")
    columns = st.columns(3)
    stem = Path(filename).stem
    for column, (algorithm, title) in zip(columns, ALGORITHMS):
        with column:
            st.markdown(f"**{title}**")
            mask = result.masks[algorithm]
            st.image(binary_raster(mask), width="stretch", clamp=True)
            st.metric("检测耗时", f"{result.elapsed_ms[algorithm]:.1f} ms")
            st.download_button(
                "下载 PNG",
                data=encode_edge_png(mask),
                file_name=f"{stem}_{algorithm}.png",
                mime="image/png",
                key=f"download_{algorithm}",
                on_click="ignore",
                width="stretch",
            )
    st.caption(
        f"随机森林特征提取与概率预测耗时 {result.rf_inference_ms:.1f} ms，"
        f"优化后处理耗时 {result.refinement_ms:.1f} ms。"
    )


def main():
    st.set_page_config(page_title="复杂场景边缘识别系统", layout="wide")
    st.title("复杂场景边缘识别系统")
    st.caption("单张静态图像识别 · Canny、原始随机森林与优化随机森林对比")

    try:
        with st.spinner("正在加载识别模型…"):
            system = load_system()
    except Exception as error:
        st.error("模型或配置加载失败。请检查模型文件和 configs/system.json 后重新打开页面。")
        st.code(f"{type(error).__name__}: {error}", language=None)
        return

    upload_column, controls = st.columns([2, 1])
    with upload_column:
        uploaded = st.file_uploader(
            "上传单张图像",
            type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"],
            accept_multiple_files=False,
        )
    with controls:
        profile = st.selectbox(
            "Canny 对照参数",
            options=system.profiles,
            index=system.profiles.index(system.default_canny_profile),
            format_func=lambda value: PROFILE_NAMES.get(value, value),
        )

    data = uploaded.getvalue() if uploaded is not None else None
    request_key = (sha256(data).hexdigest(), profile) if data is not None else None
    saved = st.session_state.get("recognition")
    if saved is not None and saved["key"] != request_key:
        del st.session_state["recognition"]
        saved = None

    image = None
    if saved is not None:
        image = saved["image"]
    elif data is not None:
        try:
            image = decode_image(data)
        except Exception as error:
            with upload_column:
                st.error("无法读取图像。请确认文件有效，或转换为 PNG/JPEG 后重新上传。")
                st.caption(str(error))

    if image is not None:
        height, width = image.shape[:2]
        with upload_column:
            st.caption(f"原始尺寸 {width} × {height} 像素  ·  文件大小 {len(data) / 1024:.1f} KB")

    with controls:
        recognize = st.button(
            "开始识别", type="primary", disabled=image is None, width="stretch"
        )

    with st.expander("优化后处理参数"):
        settings = system.postprocessing_settings
        st.write(
            f"非极大值抑制方法 `{settings['nms_method']}` · "
            f"高阈值 {settings['high_threshold']:.2f} · "
            f"低阈值 {settings['high_threshold'] * settings['low_ratio']:.3f} · "
            f"最小连通域比例 {settings['min_component_ratio']:.3f} · "
            f"边缘连接距离比例 {settings['max_gap_ratio']:.3f}"
        )

    if recognize:
        st.session_state.pop("recognition", None)
        saved = None
        try:
            with st.spinner("正在提取特征并识别边缘…"):
                result = system.recognize(image, profile)
            saved = {"key": request_key, "image": image, "result": result}
            st.session_state["recognition"] = saved
        except Exception as error:
            st.error("识别失败。请检查图像尺寸、模型文件和运行环境后重试。")
            st.code(f"{type(error).__name__}: {error}", language=None)

    if saved is not None:
        render_results(saved["image"], saved["result"], uploaded.name)
    elif image is not None:
        preview, _ = st.columns(2)
        with preview:
            st.subheader("待识别图像")
            st.image(image, channels="BGR", width="stretch")
    elif uploaded is None:
        st.info("上传一张图像即可开始识别。")


if __name__ == "__main__":
    main()
