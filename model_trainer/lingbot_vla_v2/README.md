# LingBot-VLA 2.0：双臂快递分拣远端微调

把整个 `lingbot_vla_v2` 文件夹和采集数据交给远端模型训练师。默认先检查/生成计划，只有 `--execute` 会下载权重并训练。Python入口不依赖rebot_web，不打开串口、CAN或摄像头，也不使用SSH自动连接训练服务器。

采用官方 **LeRobot `lingbot_vla_v2` 实现**与格式转换后的 `lerobot/lingbot_vla_v2_base` 权重，底层来自 Robbyant LingBot-VLA 2.0 6B。使用固定的LeRobot提交和基座提交，见 `upstream_reference.json`。不要把原生Robbyant配置直接交给该入口。

## 在远端服务器安装

这是8张RTX 4090 D训练服务器使用的独立环境，**不在机器人推理/控制环境安装以下依赖**。该版本LeRobot依赖与旧0.4.4环境不同。

```bash
conda create -n lingbot-vla-v2 python=3.12 -y
conda activate lingbot-vla-v2
cd /home/trainer/lingbot_vla_v2
python -m pip install -r requirements-train.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

使用官方SDPA路径，不额外安装flash-attn。安装会下载训练依赖；执行训练时会下载基座、Qwen3-VL处理器和官方深度/视频教师，准备模型缓存和足够磁盘空间。脚本不修改系统CUDA、NVIDIA驱动或现有LeRobot环境。

## 数据与配置

从Web“模型训练 → LingBot-VLA 2.0 · 远端微调”下载完整训练师文件夹，里面的 `training.json` 已带入页面设置。也可以复制 `training.example.json` 为 `training.json`，改成远端真实路径：

```bash
cp training.example.json training.json
python train_remote.py --config training.json --dry-run
python train_remote.py --config training.json --check
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python train_remote.py --config training.json --execute
```

`--dry-run`不需要ML依赖、不检查远端文件是否已存在。`--check`读取本地元数据/视频存在性，检查固定LeRobot版本、CUDA及GPU数量，但不下载权重、不做训练。只有`--execute`下载固定版本基座并用`torch.distributed.run`调用官方训练器。真正的视频解码、显存与NCCL能力仍需远端启动小规模训练验证；本交付没有在你的训练服务器上跑过训练。

数据引用完整的 **LeRobot v3** 目录，必须有 `meta/info.json`、`meta/stats.json`、`data/**/*.parquet`、三相机的 `videos/相机键/**/*.mp4`。只传代码或单个parquet不够。不改写或复制原始数据集，输出目录必须是新的、与数据目录互不包含的路径。

标准14维顺序为左臂6关节+左夹爪、右臂6关节+右夹爪。入口核对 `observation.state` 和 `action` 的维度与名称；缺少名称或关节顺序不同会停止，不能凭维度猜测。

## 动作与三相机映射

LingBot的内部标准空间为55维。通过官方 `state_slots`、`action_slots` 处理器：

- 原始0–5及7–12，共12维臂关节映射到 `arm.position`，该槽其余2维补零并屏蔽损失。
- 原始6及13两夹爪映射到 `effector.position`。
- 末端位姿、灵巧手、腰、头、移动底盘等没有观测的数据槽不参与本机器人损失。
- 保留原数据的单位、主从角度约定及统计；未把电机实测角度假定为另一种指令角度。官方逆映射把预测还原到原始14维动作顺序。

三路RGB通过 `camera_map` 唯一指定对应顶部、左腕、右腕。示例使用已采集的 `left_深度相机`、`left_左`、`left_右`，必须确认物理安装对应关系。相机名称不同就改映射，程序不会自动猜测。不会要求用新的分辨率重新录制，官方图像处理器负责缩放。

保留基座原有 `align_params` 及深度/未来视频蒸馏。教师从RGB计算监督信息，不要求这批数据含真实深度；没有把名为“深度相机”的UVC RGB冒充深度图。没有为了省显存删除原有查询分支。

## 8卡24GB配置

默认LoRA rank16、FSDP2、bf16、梯度检查点、冻结视觉编码器；每卡微批1、累积4、8卡有效批大小32。LoRA复用官方q/k/v/o投影及可训练MoE路由器规则。`mode=full`使用常规参数微调（同样冻结视觉编码器），不是从随机权重训练新VLA。GPU数量、微批、累积、步数和学习率都可配置。

分片使用官方 `--parallelism.dp_shard=N`，不是把八张显卡显存简单合并。教师与激活仍占用每卡显存，不能保证特定配置一定不OOM。若显存不足，先保持每卡batch1并减少数据workers，不要删除查询分支或随意修改网络层数。使用较少GPU时也应重新测量显存。

`n_action_steps`默认为16，模型预测 `chunk_size=50`保持不变。该参数主要影响模型部署时每次采用的动作数，不会把训练数据截成16帧。

## 训练产物

检查点由官方训练器保存，含处理器、数据归一化和映射。数据集元数据哈希、关节名称、训练设置、固定提交记录在输出目录旁的 `*.dataset_reference.json`。保留基座和原模型，不覆盖旧输出目录。

LoRA模式保存适配器，部署必须同时保留基座权重并通过官方PEFT流程加载；不能把适配器单独当作全量 `model.safetensors`。常规微调保存全量检查点。用户选择本地完整LingBot检查点也可建立新输出目录继续微调；本入口不把“换数据微调”冒充保留优化器的断点续训。

当前Web真机异步执行器只接管ACT/SmolVLA，**本次新增的是LingBot远端微调入口**，不会静默把LingBot接入旧驱动执行。模型训练完成后，仍需在兼容环境做离线预测、14维逆映射与动作安全验证，再接实体机器人。

官方来源：

- https://github.com/Robbyant/lingbot-vla-v2
- https://huggingface.co/docs/lerobot/main/en/lingbot_vla_v2
- https://huggingface.co/docs/lerobot/main/en/multi_gpu_training
- https://huggingface.co/lerobot/lingbot_vla_v2_base

代码/基座按上游Apache-2.0；蒸馏教师各自适用上游许可，包括DINOv3许可。本文件夹只含调用代码和配置，没有重分发上游模型权重或模型实现。
