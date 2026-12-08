# Dockerfile  —— 适配 TITAN Xp(sm_61) + RTX 3090(sm_86)
FROM pytorch/pytorch:1.10.2-cuda11.3-cudnn8-devel

# 基础工具与较新的编译器
RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential python3-dev python3-setuptools \
    gcc-9 g++-9 && \
    rm -rf /var/lib/apt/lists/*

# 一次编译出多架构 fatbin：6.1(你本机) + 8.6(服务器3090)
ENV CC=gcc-9 CXX=g++-9 \
    TORCH_CUDA_ARCH_LIST="6.1;8.6+PTX" \
    PYTHONUNBUFFERED=1

# 和 DenseFusion 更兼容的一组老依赖（够用且稳定）
RUN pip install --no-cache-dir \
    numpy==1.19.5 scipy==1.5.4 pillow==8.4.0 pyyaml matplotlib tqdm tensorboard

# 把代码打进镜像（也可以改成在 run 时挂载）
WORKDIR /workspace
COPY . /workspace
ENV PYTHONPATH=/workspace:$PYTHONPATH

# 预编译 KNN 扩展（失败不阻塞构建——迁就极端机器）
RUN cd lib/knn && python setup.py build_ext --inplace || true

