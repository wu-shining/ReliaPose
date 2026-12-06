# python3.11

# Install PyTorch 2.0.1 and its matching torchvision with CUDA 11.8
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --index-url https://download.pytorch.org/whl/cu118

# Install mmcv, mmdet, mmpose, and mmpretrain
pip install -U openmim
mim install "mmengine==0.10.7"
mim install "mmcv==2.1.0"
mim install "mmdet==3.2.0"
mim install "mmpose==1.3.1"
mim install "mmpretrain==1.2.0"

# Install others
pip install numpy==1.26.4 opencv-python==4.10.0.84
pip install yacs==0.1.8 motmetrics==1.4.0 tensorboard==2.20.0
