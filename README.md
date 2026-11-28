# rebot_web — 智能双臂具身快递分拣系统全栈技术总文档

> **文档适用范围**：本文档面向 `rebot_web` 当前最新生产技术栈编写，完整覆盖 **Seeed reBot B601-DM 双臂机器人硬件平台**、**LingBot-VLA 2.0（6B MoE Flow Matching + Qwen3-VL-4B + MoRGBD / DINO-Video 原生双世界模型）**、**14 维数据采集与 LeRobot v3.0 流水线**、**8×RTX 4090 D 分布式联合微调（Reward V1 → V5-WorldModel）**、**RTX 5090 本地离线/真机 18Hz 闭环控制与安全互锁**、**RGB-D 自动物理裁判与 RWR / Flow-DPO 自进化闭环**、以及 **Web 主控台（V5 世界模型多曲线实时看板）与排错运维全手册**。

---

## 目录

- [第 1 章｜项目定位、物理场景与核心技术壁垒](#第-1-章项目定位物理场景与核心技术壁垒)
- [第 2 章｜端到端系统总体架构（架构图・时序图・闭环进化）](#第-2-章端到端系统总体架构架构图时序图闭环进化)
- [第 3 章｜双机硬件拓扑、USB 带宽核算与系统级基础设施](#第-3-章双机硬件拓扑usb-带宽核算与系统级基础设施)
- [第 4 章｜现行代码仓库结构与逐模块源码解析](#第-4-章现行代码仓库结构与逐模块源码解析)
- [第 5 章｜14 维双臂运动学、数据采集完整 SOP 与 LeRobot v3.0 流水线](#第-5-章14-维双臂运动学数据采集完整-sop-与-lerobot-v30-流水线)
- [第 6 章｜LingBot-VLA 2.0 6B 架构与原生双世界模型深度剖析（含 1 秒视距论证）](#第-6-章lingbot-vla-20-6b-架构与原生双世界模型深度剖析含-1-秒视距论证)
- [第 7 章｜策略演进史与 Reward V1 → V5-WorldModel 完整训练手册](#第-7-章策略演进史与-reward-v1--v5-worldmodel-完整训练手册)
- [第 8 章｜权重回传与 RTX 5090 离线双基准测评流程](#第-8-章权重回传与-rtx-5090-离线双基准测评流程)
- [第 9 章｜真机部署、18Hz 闭环控制与硬件安全工程](#第-9-章真机部署18hz-闭环控制与硬件安全工程)
- [第 10 章｜自动化 RGB-D 物理裁判与离线 RL 闭环（RWR / Flow-DPO）](#第-10-章自动化-rgb-d-物理裁判与离线-rl-闭环rwr--flow-dpo)
- [第 11 章｜Web 主控平台（8000）、V5 多曲线看板、图库（8765）与测试](#第-11-章web-主控平台8000v5-多曲线看板图库8765与测试)
- [第 12 章｜实战排错手册（10 大真实故障与根治台账）](#第-12-章实战排错手册10-大真实故障与根治台账)
- [第 13 章｜全流程运维命令速查表与真机安全红线](#第-13-章全流程运维命令速查表与真机安全红线)

---

## 第 1 章｜项目定位、物理场景与核心技术壁垒

### 1.1 任务背景与桌面三类包裹的动力学难点

`rebot_web` 是面向真实桌面非结构化物流分拣任务的**全自主双臂具身智能平台**。在固定尺寸工作台上方装有一台俯视奥比中光 RGB-D 相机，左/右各部署一台带腕部视觉的 **Seeed reBot B601-DM 6 自由度+夹爪机械臂（共 14 维自由度）**。面对桌面上任意朝向、尺寸、材质与高度随机摆放的**三类异形快递包裹**，系统需端到端自主完成“发现 → 接触调姿 → 右臂初推 → 安全撤回让位 → 左臂精准接力 → 推入左侧目标投放区”全流程动作，而不依赖人工预编程抓取点位：

1. **高大硬纸箱（高箱，高度约 `12~20 cm`）**：重心高、箱壁呈刚性。若机械臂下压过深（如右肩俯仰超过 `130°` 以上强压）极易导致末端卡入/扎凹箱体或扭矩过载；若腕部或手指仅钩住上沿边缘便横向扫推，纸箱立刻原地翻立甚至倾倒。安全动作区间要求**精确轻压顶面中心（右肩下压约 `105°~125°`）**并控制末端水平推进线速度，推完后必须先大幅抬头脱离箱面再撤回，严禁横扫蹭翻或向右带回。
2. **中等尺寸小纸箱（中箱，高度约 `6~11 cm`）**：自重轻、摩擦力小。真机验证表明，当控制频率与步长过高（如 `25 Hz + 8.0°`，等价末端峰值角速度 `200°/s`）撞击轻质空纸箱时，瞬时冲量会将其直接抽飞出桌面；必须匹配**平稳接触冲击与适度下压摩擦力（`18 Hz + 5.5°`）**。
3. **贴桌扁平软快递袋（扁软袋，高度仅 `1.5~4 cm`）**：紧贴桌面且表面柔顺易滑。浅压时会直接从袋面凌空滑过（俗称“推空/滑空”），要求肩关节必须果断深压贴实（右肩/左肩下压可达 **`140°~160°`**）才能建立足够的法向正压力带动软袋平移。

同一条策略必须在单次推理前向中，直接依据三路视觉画面实时区分**“眼前是 `18 cm` 高硬纸箱还是 `2 cm` 扁平软袋”**，在相差近 **`45°`** 的合理压深区间之间无缝自适应，这正是传统固定轨迹脚本无法胜任、必须引入具备 **3D 几何感知与未来物理预演能力的世界模型 + 具身 VLA 大模型** 的根本原因。

### 1.2 核心设计哲学：训练层物理塑形 + 纯净真机执行

在本项目历经多轮实机测试与排错迭代后，团队确立并严格遵循一条核心工程准则：

> **所有动作精度、压深匹配、抬升防带回、左臂空间对位等问题，全部在「数据配比 + 世界模型监督 + 损失函数物理塑形」的训练阶段根治；真机推理控制环（[lingbot_eval_entry.py](backend/lingbot_eval_entry.py)）保持纯净，绝不在运行脚本中堆砌脆弱的硬编码动作修补或单边偏置外挂。**

基于上述原则，本地真机控制环只保留三项刚性工程防线：
1. 全关节动作空间软限位与物理电机硬限位双重裁剪（`SAFE_ACTION_LIMITS` + `motor_limits`）；
2. 单步变化斜率限幅、反馈跟随超前量约束与卡死熔断（`limit_action` + `FeedbackProgressWatchdog`）；
3. **`D3` 双臂中央防撞互锁**（当一只臂深入工作区中央交接带时，约束对侧臂不得同时闯入中央高度引发金属碰撞）。

### 1.3 五大核心技术壁垒

- **架构壁垒｜Qwen3-VL-4B + Token-MoE Flow Matching**：主干采用 4B 多模态大模型理解桌面全局空间与语境，动作头采用 **36 层 32-Expert Token-MoE（Top-4 路由）连续流匹配生成网络**，一次前向在 RTX 5090 上仅需约 **`0.50 s`** 即可输出未来 `50` 步连续 14 维轨迹。
- **物理预演壁垒｜原生双世界模型联合监督（V5）**：解冻 `Qwen3-VL` 主干并唤醒内置 **`MoRGBD` 3D 深度世界模型** 与 **`DINO-Video` 未来视频世界模型**，通过 `block_future_depth_to_action: false` 与 `block_suffix_to_future_video: false` 让动作专家直接检索未来空间表征，在动作出拳前预演“下压与推动后的包裹几何变化”。
- **损失塑形壁垒｜`Reward V3` + 左臂对位增益 + 本体微噪声**：放弃粗暴的单边压深重罚，转为“触包段对称精度+超死区防扎箱”、“刚抬离黄金段防带回”、“`±1.5°` 本体高斯微扰破除盲目背轨迹”以及“左臂触包 `L_pan/L_elbow` 专属对齐增益”。
- **工程鲁棒壁垒｜USB 带宽量化治理 + 同步/异步相位对齐**：将三路 `MJPG` 相机由过载的 `1080p` 统一规范至 **`1280×720 @ 30fps`** 根治顶视花屏绿屏；推理缓冲 [async_action_buffer.py](backend/async_action_buffer.py) 原生支持 `obs_tick` 丢弃滞后偏移与 4 步渐变过渡，确保动作chunk接缝零顿挫。
- **数据飞轮壁垒｜RGB-D 物理裁判 + 离线 RL 自动闭环**：[eval_reward_scorer.py](backend/eval_reward_scorer.py) 基于 12 带倾斜桌面平面拟合、体积守恒防立盒校验与 `camera_captured_at` 精确时间戳切片，全自动把每一局真机视频与深度记录切分为 🟢 绿牌正例与 🔴 红牌错题，持续驱动 **RWR（正例加权回归）与 Flow-DPO（负例偏好排斥）** 自进化。

---

## 第 2 章｜端到端系统总体架构（架构图・时序图・闭环进化）

### 2.1 全栈软硬件协同架构图

```mermaid
flowchart TB
    subgraph HW["硬件与物理传感层（14-D 双从臂 + 3路 720p MJPG + 16-bit 原始深度）"]
        ARM_L["左从臂 /dev/ttyACM0\nSeeed B601-DM (6轴+夹爪, 达妙CAN)"]
        ARM_R["右从臂 /dev/ttyACM1\nSeeed B601-DM (6轴+夹爪, 达妙CAN)"]
        LDR["左/右主臂 (/dev/ttyUSB0, /dev/ttyUSB1)\n仅遥操数据采集期接入"]
        CAM_T["顶视奥比中光\nRGB: /dev/video6 (1280x720 MJPG)\nDepth: OpenNI uint16 (480x640 mm)"]
        CAM_WL["左腕相机 /dev/video2 (1280x720 MJPG)"]
        CAM_WR["右腕相机 /dev/video4 (1280x720 MJPG)"]
    end

    subgraph LOCAL["本地控制与推理工作站（RTX 5090 24G · Ubuntu · systemd 托管）"]
        BROKER["camera_manager + vision_broker + orbbec_snapshot\n独占采集 / 零拷贝内存分发 / 16-bit 原始深度捕获"]
        WEB["FastAPI 主控平台 (0.0.0.0:8000)\n设备管理 / 遥操 / LeRobot 录制 / 离线测评 / V5 多曲线监控"]
        EVAL["lingbot_eval_entry.py 真机闭环引擎\n18Hz 控制环 · CameraPump · DynamicTaskRouter\nD3 防撞互锁 · 0.5s 密集 RGB-D 全量落盘"]
        BUFFER["FullActionChunkBuffer (async_action_buffer.py)\n同步推理 / 异步 obs_tick 对齐 + 4步线性渐变平滑"]
        SCORER["eval_reward_scorer.py RGB-D 物理裁判\nYOLOv8-World + 12带倾斜桌面拟合 + 精确时间戳切片"]
        GALLERY["LAN 静态图库 HTTP (0.0.0.0:8765)\n14+局汇总看板 & 三视角关键帧核查页"]
    end

    subgraph REMOTE["远端 8 卡训练集群（root@172.16.221.13 · 8 × RTX 4090 D 24G）"]
        DATA["MultiVLADataset (LeRobot v3.0)\nzzx_clean_89 (20,739帧) + zuo1~zuo5 左臂专修 4x"]
        VLM["Qwen3-VL-4B VLM 主干\n(train_expert_only: false + grad_ckpt)"]
        WM["原生双世界模型预测头\nMoRGBD 3D 未来深度 + DINO-Video 未来视频"]
        EXPERT["36层 Token-MoE Flow Matching Expert\nReward V3 + 左臂对位增强 + State Noise ±1.5°"]
    end

    CAM_T & CAM_WL & CAM_WR --> BROKER --> WEB & EVAL
    LDR -->|示教采样| WEB
    EVAL --> BUFFER --> ARM_L & ARM_R
    ARM_L & ARM_R -->|14维实测关节角反馈| EVAL
    EVAL -->|inference.jsonl + control.jsonl + 16-bit深度| SCORER --> GALLERY
    SCORER -->|🟢 绿牌正例 / 🔴 红牌错题| DATA
    DATA --> VLM --> WM --> EXPERT
    EXPERT -->|rsync 12GB hf_ckpt + norm_stats| EVAL
    REMOTE -.->|SSH /api/train/remote-metrics 实时抓取 5 条 Loss| WEB
```

### 2.2 真机 `18Hz` 三线程异步/同步控制时序图

```mermaid
sequenceDiagram
    autonumber
    participant Cam as CameraPump 视觉线程 (30Hz)
    participant Buf as FullActionChunkBuffer
    participant Ctrl as 主控制环 (18Hz / 55.6ms)
    participant Inf as InferenceWorker 推理线程 (RTX 5090 BF16)
    participant Arm as 双从臂硬件 (ACM0 / ACM1)
    participant Log as 诊断落盘线程 (0.5s密集+逐块)

    Ctrl->>Arm: robot.get_observation() 读取14维实测电机角 → 动作角
    Ctrl->>Buf: poll() 检查推理结果；needs_prediction(tick, lead)?
    alt 需要发起新预测（同步：块耗尽；异步：余量≤lead）
        Ctrl->>Cam: snapshot() 读取最新三路图像 + camera_stamps 校验(<1.5s)
        Ctrl->>Inf: worker.submit(obs, generation, tick, DynamicTaskRouter)
        Note over Inf: 约 500ms 完成 50步 Flow Matching 去噪
        Inf-->>Buf: put() 或 put_synchronous() 写入新 50×14 动作块
    end
    Ctrl->>Buf: take(tick)（同步取前缀；异步按 tick-obs_tick 对齐并 4 步渐变融合）
    Ctrl->>Ctrl: SAFE_ACTION_LIMITS 裁剪 + D3 双臂中央防撞互锁 + limit_action + Watchdog
    Ctrl->>Arm: send_action(command * DIRECTIONS)
    Ctrl->>Log: 后台非阻塞写入 frames/frame_XXXXX.jpg + depth_XXXXX.png (每0.5s)
```

### 2.3 模型自进化工程闭环图

```mermaid
flowchart LR
    A["1. 遥操采集 LeRobot v3.0\nzzx_clean_89 + zuo1~zuo5"] --> B["2. 8×4090 D 联合训练\nVLM解冻 + 双世界模型 + Reward V3"]
    B --> C["3. rsync 回传 12GB 权重\n匹配专属 norm_stats"]
    C --> D["4. RTX 5090 离线双基准测评\neval_zzx89_30.pkl + 错题回放"]
    D -->|MAE与偏置均达标| E["5. 真机 18Hz 闭环实测\n1280×720三视角 + 16-bit深度落盘"]
    D -->|存在系统深偏/退化| B
    E --> F["6. RGB-D 物理裁判自动分级\n🟢 +1.0~2.0 / 🔴 -1.5~-2.0"]
    F -->|绿牌加入 RWR 正例池\n红牌加入 Flow-DPO 负例池\n定位物理短板针对性补录| A
```

---

## 第 3 章｜双机硬件拓扑、USB 带宽核算与系统级基础设施

### 3.1 本地工作站（控制与真机推理）完整规格

| 硬件/系统模块 | 实际规格与绑定路径 | 核心工程细节说明 |
|---|---|---|
| **GPU 推理算力** | NVIDIA RTX 5090 Laptop GPU (`24 GB VRAM`) | 运行 LingBot-VLA 2.0 6B BF16 模型占显存约 `13 GB`，50 步推理单块耗时约 **`0.50 s`** |
| **网络与监听** | 有线 `enp129s0`：`172.18.27.47/24`<br>无线 `wlp130s0f0`：`172.16.141.164/21` | Web 主控台监听 `0.0.0.0:8000`；RGB-D 物理裁判图库监听 `0.0.0.0:8765` |
| **代码主目录** | `/home/legion/rebot_web` → `/home/legion/rebot_source_20261113/rebot_web` | 主工作区通过目录软链接指向真实源码目录 |
| **大容量数据盘** | `/dev/nvme0n1p4` (`ntfs3`, `UUID=B0F2B5BAF2B584DE`) 挂载到 `/media/legion/Data`（可用 `~800 GB`） | 托管全部 12GB 级 VLA 权重、本地训练依赖 `/media/legion/Data/rebot_models/`、离线集与真机日志 |
| **本地 Python** | `/home/legion/miniconda3/envs/lerobot/bin/python`（`Python 3.12`） | 推理时自动追加前置库目录：`/media/legion/Data/rebot_models/lingbot_eval_deps` 与 `/media/legion/Data/lingbot-vla-v2` |
| **VLM 底座缓存** | `/media/legion/Data/rebot_models/qwen3_vl_base` | [lingbot_eval_entry.py](backend/lingbot_eval_entry.py#L60) 通过 `QWEN3VL_PATH` 指定本地离线加载 |
| **双从臂串口** | 左从臂：`/dev/ttyACM0`（`left_follower`）<br>右从臂：`/dev/ttyACM1`（`right_follower`） | 达妙 CAN 总线适配器（`damiao`），夹爪力位扭矩比例 `0.12`（`force_pos_torque_ration=0.12`） |
| **双主臂串口** | 左主臂：`/dev/ttyUSB0`（`left_leader`）<br>右主臂：`/dev/ttyUSB1`（`right_leader`） | 型号 `rebot_arm_102_leader`，仅遥操示教数据采集阶段通电使用 |
| **三路视觉相机** | 左腕相机（`left`）：`/dev/video2`<br>右腕相机（`right`）：`/dev/video4`<br>顶视奥比中光 RGB（`depth`）：`/dev/video6` | **全部严格配置为 `1280×720 @ 30fps MJPG`**，外加奥比中光 OpenNI 原始 `480×640 uint16` 深度通道 |

### 3.2 USB 2.0 总线带宽量化核算与相机防花屏原理

实机排障中发现，奥比中光顶部 RGB 与两路 USB 腕部相机均挂接在主板同一个 USB 2.0 集线器拓扑下（物理上限 `480 Mbps`，扣除协议与中断开销后实际稳定吞吐约 `320~360 Mbps`）。当此前错误地将 3 路相机同时配置为 `1920×1080 @ 30fps MJPG` 时：
- 未压缩单帧图像缓冲从 **`1280×720×3 = 2.76 MB`** 暴涨至 **`1920×1080×3 = 6.22 MB`**（每路 MJPG 突发包宽随之放大 **`2.25×`**）；
- 叠加上奥比中光 `480×640×2B @ 30fps` 原始深度流（额外占用约 `147 Mbps`）与双臂串口通讯，USB 2.0 同步/批量传输在高峰期必然触发丢包，导致 MJPG 解码器读到截断扫描块，渲染出大面积**亮绿块/下半屏撕裂花屏**。
- 将 [config.json](backend/config.json#L57-L91) 统一切换为 **`1280×720 @ 30fps MJPG`** 后：
  1. **16:9 完整视野零裁切**：保持与 `1920×1080` 完全一致的 `16:9` 纵横比与广角视野；
  2. **帧内存占用直降为 `44.4%`**：6 轮三路相机 + 16-bit 深度并发压测实现 **18/18 次全清零撕裂**；
  3. **仍保留模型无损缩采样余量**：LingBot 训练与推理前会经 `640×360`（采集期）及 `256×256` / `224×224` 编码器尺寸，输入 `1280×720` 画质完全饱和且极度流畅。

### 3.3 开机自动挂载、Systemd 托管与远端训练集群规格

1. **`/etc/fstab` 数据盘永久挂载（防重启丢失模型列表）**：
   本地 `models`、`logs`、`outputs` 全部通过软链接指向 `/media/legion/Data/...`。为彻底解决重启后 NTFS 分区未自动挂载导致 Web 模型下拉框空白的问题，已在 `/etc/fstab`（原备份 `/etc/fstab.bak.20261128`）永久追加含 `nofail` 防卡启动保护的挂载项：
   ```fstab
   # Auto-mount Data NTFS partition at boot so rebot_web/models symlink is always available
   UUID=B0F2B5BAF2B584DE /media/legion/Data ntfs3 rw,nosuid,nodev,relatime,uid=1000,gid=1000,iocharset=utf8,nofail 0 0
   ```
   变更后已通过 `sudo findmnt --verify --verbose` 全项校验（0 警告 0 错误）。

2. **`/etc/systemd/system/rebot-web.service` 完整服务定义**：
   ```ini
   [Unit]
   Description=reBot control platform and shared vision services
   After=network-online.target local-fs.target
   Wants=network-online.target
   StartLimitIntervalSec=60
   StartLimitBurst=5

   [Service]
   Type=exec
   User=legion
   Group=legion
   WorkingDirectory=/home/legion/rebot_web
   Environment=HOME=/home/legion
   Environment=PYTHONUNBUFFERED=1
   Environment=WEB_HOST=0.0.0.0
   Environment=WEB_PORT=8000
   Environment=PATH=/home/legion/miniconda3/envs/lerobot/bin:/usr/local/bin:/usr/bin:/bin
   ExecStart=/home/legion/miniconda3/envs/lerobot/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --timeout-graceful-shutdown 5
   ExecStop=/home/legion/miniconda3/envs/lerobot/bin/python /home/legion/rebot_web/scripts/stop_service.py --url http://127.0.0.1:8000 --timeout 1700
   Restart=on-failure
   RestartSec=3
   KillSignal=SIGINT
   KillMode=mixed
   TimeoutStopSec=30
   SendSIGKILL=yes

   [Install]
   WantedBy=multi-user.target
   ```
   - `After=network-online.target local-fs.target` 强制在 `/media/legion/Data` 完成挂载后拉起 uvicorn；
   - `ExecStop` 优先向控制台发送平滑停止请求，确保硬件串口优雅归位断电后才终止进程。

3. **远端 8 卡训练集群规格（`root@172.16.221.13`）**：

   | 项目 | 真实路径与参数 |
   |---|---|
   | **计算节点** | **8 × NVIDIA RTX 4090 D（每卡 `24 GB VRAM`）**，`/home` 可用容量约 `689 GB` |
   | **训练代码库** | `/home/vla_seeed/workspace/lingbot-vla-v2` |
   | **训练 Python 环境** | `/home/vla_seeed/envs/lingbotvla/bin/python` |
   | **6B 预训练底座与编码器** | `/home/vla_seeed/models/models/Robbyant--lingbot-vla-v2-6b/snapshots/master`（含 `depth/model.pt`、`dino_video/teacher_step_10000.pth`）<br>`/home/vla_seeed/models/models/Qwen--Qwen3-VL-4B-Instruct/snapshots/master`<br>`/home/vla_seeed/models/hf/moge-2-vitb-normal/model.pt` |
   | **数据集根目录与输出路径** | `/home/vla_seeed/datasets/` ｜ `/home/vla_seeed/output/<run_name>/checkpoints/global_step_<N>/hf_ckpt` |
   | **SSH 运维规范** | Web 服务后台采用 `ControlMaster=auto`（复用连接以保证 `3s` 级实时 Loss 拉取）；人工排障 ad-hoc 命令统一附带 **`ssh -o ControlMaster=no`**，避免后台主控连接中断连带断开人工终端 |

---

## 第 4 章｜现行代码仓库结构与逐模块源码解析

### 4.1 本地仓库全貌（`/home/legion/rebot_web`）

```text
rebot_web/
├── backend/                          # 核心服务端：FastAPI API、臂控守护、视觉代理、LingBot 推理与物理裁判
│   ├── main.py                       # 5000+行主入口：全局作业状态机、API路由、WebSocket日志推流、串口保护
│   ├── config.json                   # 运行时持久化配置（双臂串口、720p相机列表、record_hover、eval参数、校准矩阵）
│   ├── lingbot_eval_entry.py         # 真机 18Hz 闭环评估主引擎（CameraPump / Worker / DynamicTaskRouter / D3互锁）
│   ├── async_action_buffer.py        # FullActionChunkBuffer（obs_tick 对齐、4步渐变融合）+ limit_action + Watchdog
│   ├── lingbot_offline_eval.py       # 本地 RTX 5090 离线批量测评脚本
│   ├── eval_reward_scorer.py         # RGB-D 自动物理裁判（12带桌面拟合 / 体积守恒 / 精确时间戳审计）
│   ├── remote_training_metrics_v2.py # 远端 8×4090 D 日志解析引擎（自动识别 YAML max_steps=800 与 5 路世界模型指标）
│   ├── camera_manager.py / vision_broker.py / vision_process.py  # 独占采集与跨进程共享视觉代理
│   ├── depth_manager.py / openni_depth.py / orbbec_snapshot.py   # 奥比中光 16-bit 毫米深度驱动与热插拔快照
│   ├── record_entry.py / safe_record.py / safe_teleop.py / record_hover.py / episode_trim.py  # 数据采集与自动裁剪
│   ├── arm_daemon.py / arm_worker.py / leader_connection.py / homing_profile.py / motor_settings.py  # 达妙机械臂控制
│   ├── dataset_export.py / model_evaluation.py / model_manager.py  # 数据集导出、模型元数据与评测封装
│   └── waybill_decoder.py / waybill_process.py / waybill_sources.py / waybill_store.py  # 快递面单识别流水线
├── frontend/                         # 现代化 Web 控制台（iframe 多页挂载 + 明暗主题自适应）
│   ├── index.html / console.html     # 外壳框架与导航栏
│   ├── pages/                        # home, setup, connect, camera, setup, teleop, dataset, train, eval, viewer, logs, yolo
│   └── static/js/                    # common.js（通用组件与多曲线自适应 Chart）、train.js、logs.js、eval.js 等
├── data_collector/vendor/lerobot_robot_seeed_b601/  # Seeed B601-DM 硬件插件与达妙电机总线驱动
├── sorting_operator/                 # 桌面快递检测、标注与面单业务操作模块
├── scripts/                          # stop_service.py 平滑停服脚本与部署辅助脚本
├── deploy/                           # systemd 模板
├── tests/                            # 30+ 单元测试文件与浏览器自动化用例
├── models  -> /media/legion/Data/rebot_models/models
├── logs    -> /media/legion/Data/rebot_storage/rebot_web_logs
└── outputs -> /media/legion/Data/rebot_storage/rebot_web_outputs
```

### 4.2 远端训练仓库核心改造锚点（`/home/vla_seeed/workspace/lingbot-vla-v2`）

| 远端文件 | 关键锚点 / 模块 | 工程作用 |
|---|---|---|
| `lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py` | `set_requires_grad`<br>`# [REBOT_STATE_NOISE]`<br>`# [REBOT_REWARD_V3]`<br>`# [REBOT_V5_LEFT_ALIGN]` | 根据 `train_expert_only` 决定是否解冻 Qwen3-VL；向 12 维运动状态注入本体抗过拟合高斯噪声；对触包段、超死区扎箱段、刚抬离撤回段及左臂对位关节施加非对称物理奖惩掩码。所有定制逻辑均由环境变量门控（默认关闭回退原版官方行为） |
| `lingbotvla/data/vla_data/multi_vla_dataset.py` | `MultiVLADataset` | 按配置文件文本行加载多源混合数据集（支持通过重复路径或行配比实现零侵入精准过采样，如 `zuo1~zuo5` 4× 配比） |
| `lingbotvla/data/vla_data/transform.py` | `apply_visual_augmentation` | 执行三视角（`camera_top` / `wrist_left` / `wrist_right`）亮度、对比度、饱和度、色偏一致的光度增强；严格禁止水平翻转（避免“向左推/右臂初推/左臂接力”左右镜像语义颠倒） |
| `scripts/compute_norm_stats.py` | 分布式统计器 | 对全训练集 14 维 `state` 与 `action` 提取均值、方差及分位数统计输出至 `assets/norm_stats/*.json` |

---

## 第 5 章｜14 维双臂运动学、数据采集完整 SOP 与 LeRobot v3.0 流水线

### 5.1 14 维动作空间、电机映射与内部索引总表

系统严格区分两个角度坐标系，所有训练与离线/在线策略预测输出统一位于**示教动作空间（Action Space）**，下发硬件前才乘以 `DIRECTION_MAP` 转入物理电机角空间：

$$\theta_{\text{motor}}[j] = \theta_{\text{action}}[j] \times \text{DIRECTION\_MAP}[j], \qquad \theta_{\text{action, measured}}[j] = \frac{\theta_{\text{motor, measured}}[j]}{\text{DIRECTION\_MAP}[j]}$$

| 14 维索引 | 关节键名（`ACTION_NAMES`） | `DIRECTION_MAP` | `SAFE_ACTION_LIMITS` | 远端模型内部损失索引 | 物理意义与实测典型值域 |
|---:|---|---:|---|---|---|
| `0` | `left_shoulder_pan.pos` | `-1.0` | `[-90.0°, +90.0°]` | `arm[0]` | 左肩水平横摆（正值右探中央、负值左推目标区；`zuo1~5` 覆盖 `-73.5° ~ +65.3°`） |
| **`1`** | **`left_shoulder_lift.pos`** | **`-1.0`** | **`[0.0°, 170.0°]`** | **`arm[1]`** | **左肩下压（增大=下压变深，减小=抬头离箱；实测范围 `22° ~ 170°`）** |
| `2` | `left_elbow_flex.pos` | `+1.0` | `[-200.0°, 0.0°]` | `arm[2]` | 左肘前后伸展（调节左爪前后覆盖面；实测 `-200° ~ -46°`） |
| `3` | `left_wrist_flex.pos` | `+1.0` | `[-30.0°, 90.0°]` | `arm[3]` | 左腕俯仰角 |
| `4` | `left_wrist_yaw.pos` | `+1.0` | — | `arm[4]` | 左腕偏航角 |
| `5` | `left_wrist_roll.pos` | `-1.0` | `[-75.0°, 125.0°]` | `arm[5]` | 左腕翻滚角 |
| `6` | `left_gripper.pos` | **`-6.0`** | `[0.0°, 45.0°]` | `effector[0]` | 左夹爪（含 `6:1` 减速比，保持张开推送防误夹遮挡） |
| `7` | `right_shoulder_pan.pos` | `-1.0` | `[-90.0°, 90.0°]` | `arm[6]` | 右肩水平横摆（负值左探中央推包、正值回撤右侧；范围 `-83° ~ +90°`） |
| **`8`** | **`right_shoulder_lift.pos`** | **`-1.0`** | **`[0.0°, 170.0°]`** | **`arm[7]`** | **右肩下压（高纸箱约 `105°~125°`，扁软袋需深压达 `140°~160°`）** |
| `9` | `right_elbow_flex.pos` | `+1.0` | `[-200.0°, 0.0°]` | `arm[8]` | 右肘屈伸（范围 `-200° ~ -42°`） |
| `10` | `right_wrist_flex.pos` | `+1.0` | `[-30.0°, 90.0°]` | `arm[9]` | 右腕俯仰角 |
| `11` | `right_wrist_yaw.pos` | `+1.0` | — | `arm[10]` | 右腕偏航角 |
| `12` | `right_wrist_roll.pos` | `-1.0` | `[-75.0°, 125.0°]` | `arm[11]` | 右腕翻滚角 |
| `13` | `right_gripper.pos` | **`-6.0`** | `[0.0°, 45.0°]` | `effector[1]` | 右夹爪（含 `6:1` 减速比） |

> **关键映射警示**：训练期 `seeed_zzx.yaml` 将 12 个臂关节打包在 `action.arm.position`，2 个夹爪另存于 `action.effector.position`。因此训练损失函数代码中：**左肩 `L_lift` 为 `1`、左肘为 `2`；而右肩 `R_lift` 索引为 `7`、右肘为 `8`**（比 14 维平铺少去第 6 维左夹爪偏移）。切勿在修改损失时混淆两者索引。

### 5.2 标准数据采集与清理 SOP（逐步操作指南）

1. **硬件连接与三路画面核验**：
   - 打开控制台 `http://172.18.27.47:8000/` → `设备连接` 页，确认双主臂（`ttyUSB0/1`）与双从臂（`ttyACM0/1`）在线；
   - 进入 `相机预览` 页核查三路画面均以 `1280×720 MJPG` 稳定刷新，确认无偏色、无绿屏撕裂、工作台无反光死区。
2. **双臂悬停起始位（`record_hover`）标定**：
   - 保证每条录制轨迹起点都位于标准高位悬停姿态，当前已标定在 [config.json](backend/config.json#L92-L121)：
     - 左从臂弧度：`[+0.125, -0.828, -1.292, +1.172, +0.149, -0.019, -0.022]`
     - 右从臂弧度：`[-0.065, -0.839, -1.288, +1.147, +0.019, -0.044, -0.000]`
3. **示教规范与采集操作**：
   - 进入 `数据录制` 页，填写一致的 `single_task` 指令文本（**不可随意变更**，确保文本 token 对齐）：
     `"张开左右夹爪，右夹爪压住最靠近机械臂的快递顶部向左推，左夹爪接力保持接触向左推，将快递推到左侧目标位置"`
   - 参数标准：`fps=30`、采集输出编码 resolution=`640x360`, vcodec=`h264`；
   - **示教动作纪律**：① 双爪全程自然微张；② 压高箱时顺滑轻压中心平面，推完先垂直上抬再横撤；③ 左臂接力补录时（如 `zuo1~zuo5`）刻意覆盖多种左右前后不同落点位置（`L_pan` 从 `-73°` 到 `+65°`），绝不总在同一点重复。
4. **首尾静止裁剪（`episode_trim.py`）**：
   - 使用 [episode_trim.py](backend/episode_trim.py) 过滤首尾未动或中间停顿过长的静止冗余帧，确保静止帧占比压低至 `1%` 以下（否则 Flow Matching 会学出“原地发呆”模式）。
5. **LeRobot v3.0 上传前 6 项硬性门禁检查**：
   - 本地目录 `/home/legion/.cache/huggingface/lerobot/<name>/` 必须包含：`meta/info.json`（`codebase_version == "v3.0"`）、`meta/tasks.parquet`、`meta/episodes/*.parquet`、`data/chunk-000/file-*.parquet` 与 `videos/observation.images.{depth,left,right}/`；
   - 核对字段名与视频尺寸完全一致（`640×360`），`timestamp` 单调严格递增且与实际帧数一致。

### 5.3 全量数据集资产与 `norm_stats` 工程红线

| 数据集标识 | 回合/帧规模 | 构成特点与用途 |
|---|---:|---|
| `zzx_clean_37` | `37 eps / 8,462 frames` | 早期干净基础纸箱示范集；现行稳定基准统计 **`seeed_zzx.json`** 的来源 |
| `zzx_clean_58` | `58 eps` | 增补中等纸箱及多放置角度变体 |
| **`zzx_clean_89`** | **`89 eps / 20,739 frames`** | 前 `58` 条纸箱（`64.4%`, `13,366` 帧）+ 后 `31` 条贴桌扁软袋（`35.6%`, `7,373` 帧）；实测首尾静止帧仅 **`0.9%`** |
| **`zuo1` ~ `zuo5`** | **`6 eps / 1,124 frames`** | 最新专采**左臂多落点接力专修数据**（`LeRobot v3.0`, `640×360 h264`）：`L_pan [-73.5°, +65.3°]`、`L_lift [55.8°, 170.0°]` |
| **`seeed_zzx95_wm_v5.txt`** | **`21 子集（等效 25,235 帧）`** | **`zzx_clean_89`（1× 原比）+ `zuo1~zuo5`（4× 过采样，占比 `17.8%`）**；当前 V5 世界模型主力混训集 |

**归一化统计指令与工程红线**：
```bash
# 如需为新基准计算全新 norm_stats（仅重头训底座时启用）：
bash train.sh scripts/compute_norm_stats.py ./configs/vla/norm_compute/post_data.yaml \
  --data.robot_name seeed_zzx \
  --data.train_path assets/training_data/seeed_zzx89.txt \
  --data.norm_path assets/norm_stats/seeed_zzx89.json
```
> **重大工程红线——接续微调严禁中途切换不同的 `norm_stats`**：
> 实测对比 `seeed_zzx.json` 与 `seeed_zzx89.json`：后者纳入了 `31` 条扁软袋深压帧后，右肩统计标准差 `std` 从 `22.11°` 陡增至 `29.51°`（`q99=160.08°`）。在已基于 `seeed_zzx.json` 训练完毕的 `V2 step800` 上强行替换成 `seeed_zzx89.json` 进行 `V4` 微调时，动作网络沿旧标准化权重直出同样向量，经更宽的 `std` 反归一化后直接造成**右臂系统性深偏 `+13.9°`、左臂 `+6.0°`**，离线总 MAE 从 `6.96°` 退化到 `8.46°`。因此后续在同系权重上接续训练（如当前的 **V5-WorldModel**），**必须锁定原 `assets/norm_stats/seeed_zzx.json` 不变**。

---

## 第 6 章｜LingBot-VLA 2.0 6B 架构与原生双世界模型深度剖析（含 1 秒视距论证）

### 6.1 LingBot-VLA 2.0 6B 内部双系统结构

LingBot-VLA 2.0 采用 **VLM 空间认知 + 双世界模型隐空间对齐 + MoE 流匹配动作专家** 一体化设计：

1. **视觉-语言认知主干（`Qwen3-VL-4B-Instruct`）**：同步编码顶视 RGB、左腕 RGB、右腕 RGB（每路经 resize 至编码尺寸并计算三维空间位置编码 `grid_thw`）与自然语言任务指令，形成蕴含物体形态、相对坐标与任务阶段的多模态隐状态。
2. **原生双世界模型对齐头（`align_params`）**：
   - **`MoRGBD` 3D 深度世界模型（空间几何理解）**：同时使用 `moge-2-vitb-normal` 与 `morgbd` 教师网络对隐藏层中抽取的 **`num_task_tokens: 8`** 语义查询槽进行监督，产生 `Depth_Loss`（当前帧深度结构重建）与 `Future_Depth_Loss`（未来时刻场景 3D 结构演化）；
   - **`DINO-Video` 未来视频世界模型（时序物理动力学）**：利用 DINO-Video 教师网络监督未来帧的外观切片与特征余弦相似度（`use_mse_loss: true`, `use_patch_loss: true`, `use_cosine_loss: true`），产生 `FutureVideo_Loss`。
   - **双向打通机制**：在 `V5` 配置中设定 `block_future_depth_to_action: false` 与 `block_suffix_to_future_video: false`，允许后半段 Action Expert 在做自注意力/交叉注意力去噪生成 50 步轨迹时，**直接“偷看”前面已经推演好的未来 3D 深度与未来视频隐表征**！
3. **Token-MoE 流匹配动作专家（Action Expert）**：
   - 共 `36` 层全开稀疏专家（`token_moe_layers: [0..35]`），每层 `32` 个路由专家每次选 `Top-4`（`routed_scaling_factor: 4.0`），辅以共享专家（`704` 维）与负载均衡损失 `SeqWise_Loss`、`RouterZ_Loss`；
   - 动作空间维度 `action_dim: 55` 兼容全机器人通用槽位，由 `seeed_zzx` 掩码精确映射到本项目 14 维连续关节轨迹。

### 6.2 在 8×4090 D 24GB 集群唤醒世界模型的关键配置

此前 V1~V4 训练配置全部继承 `train_expert_only: true`（冻结 VLM 与世界模型权重只练动作头），导致世界模型损失长期停留在初始化水平不更新。在 `V5-WorldModel` 中通过以下组合配置成功实现 **24GB 单卡零 OOM 全栈解冻联合微调**：
- `train_expert_only: false`：解冻 `Qwen3-VL-4B` 主干与双世界模型对齐投影头（保持 `freeze_vision_encoder: true` 保护 ViT 底层纹理特征）；
- `enable_gradient_checkpointing: true` + `vlm_fsdp: true` + `data_parallel_mode: fsdp2` + `micro_batch_size: 1`：用极小激活检查点重算换取全参数可微分，**实测 8 卡稳定占用 `17,852 MiB / 24,564 MiB`（`72.7%`）、满载算力 `100%`、单步耗时约 `22.8~26.0 s`、核心温度稳定 `44~50 °C`**；
- 将世界模型损失权重整体从默认极小值 `0.004` **放大 `5×` 至 `0.02`**（`depth_loss_weight=0.02`, `future_depth_loss_weight=0.02`, `future_video_loss_weight=0.02`），使世界模型预测损失真正在总梯度中占比达到 `15%~22%` 而不淹没动作主目标。

### 6.3 专项技术论证：「只预测 `1 秒` 后世界状态够不够？有哪些短板与完整长视距路线？」

#### 1. `t + 1.0 秒` 默认设置（`num_future_frames: 1, effective_fps: 1.0`）的工程依据
当前一个推理块包含 `50` 步动作：按 `30Hz` 录制频率对应 **`1.67 秒`** 动作时段（按 `18Hz` 真机实际步频对应 **`2.78 秒`**）。世界模型锚定 `t + 1.0 s` 刚好精准覆盖从“手臂靠近包裹 → 下压触箱 → 开始推动/触发翻倒拐点”的**黄金接触动力学区间**；同时因为真机运行闭环重规划（每次仅依赖当前最新局部短视野连续滚动作，并不开环盲走 10 秒），`1 秒` 前瞻足以支撑单次接触的成败判断。

#### 2. `1 秒` 视距的客观局限（长时序任务短板）
一个完整的双臂接力分拣动作（右臂初推 → 右臂抬高回撤 → 左臂判断新落点后接力推离）往往历时 **`4 ~ 8 秒`**：
- **`t + 1.0 s` 看不到交接终点**：右臂推出时，模型无法预演 `t + 3s` 后右臂是否顺利抬高撤离而未带回包裹，也无法提前给左臂预判最佳等待对位区；
- **没有推理期“选优过滤（Lookahead Rejection）”**：即便隐空间预演到 `1 秒后盒子正在倾倒`，单次普通流匹配采样仍会照常执行该轨迹，缺乏“预测坏结果则拒收重采”的物理否决机制。

#### 3. 两级延长视距的完整技术演进路线（可直接在本项目代码落地）

| 演进层级 | 核心改动点与对应模块 | 实现预期收益 |
|---|---|---|
| **第一级｜训练层多帧长视距监督（`V6` 扩展方向）** | 将 `align_params.video` 修改为：`num_future_frames: 2`（或 `3`）、`effective_fps: 0.5`（每帧间隔 `2.0s`），同步确保 `Future_Depth` 权重匹配 | 世界模型一次前向同时监督 **`t + 2.0s`**（右臂推进末段与抬升瞬间）与 **`t + 4.0s`**（左臂接力对位），直接拉通右推与左推跨块因果联系 |
| **第二级｜推理层 System-2 阶段拆解 + Best-of-N 想象过滤** | 1. 启用已内置在 [lingbot_eval_entry.py](backend/lingbot_eval_entry.py#L462-L501) 的 **`DynamicTaskRouter`**（监测顶视快递质心 `cx` 自动更新阶段文本指令，分别下达“右臂初推”“右臂抬高撤回”“左臂接力推走”）；<br>2. 在 Flow Matching 推理时并行采样 `N=4` 条候选噪音轨迹，由内部世界模型头对未来深度变化评分，自动淘汰可能导致立盒/失控突变的候选后再发送真机执行 | 把需要长视野猜全程的问题，拆成由高层阶段路由控制、低层带物理否决权的闭环控制流，安全性与泛化性成倍跃升 |

---

## 第 7 章｜策略演进史与 Reward V1 → V5-WorldModel 完整训练手册

### 7.1 全代际策略演进与实测成绩对照表

| 版本代号 | 远端实验名 / 步数 / 学习率 | 核心机制与配方 | 实测表现、核心指标与迭代驱动力 |
|---|---|---|---|
| **Base-Clean58 / 89** | 底座 + 标准均衡 `fm_loss` | 纯均匀 MSE 流匹配行为克隆 | 具备基本推动能力，但轻触易滑空、高箱偶扎箱、回摆常带回 |
| **Reward V1** (`step2400`) | 接底座, `2400 步` | 引入触包段掩码加权 + **单边浅压 `2.3×` / 深压 `1.3×` 惩罚** | 成功消除滑空并首度在真机拿 **`+4.00`**；但单边惩罚引发 `26°~50°` 过压正偏置 |
| **Reward V2** (`step800`) | 接 `V1`, `800 步` | 保持压触同时新增撤回抬头段（`actions < -0.15`）防带回重罚 | 长期稳定冠军基线：**30 组离线总 MAE `6.96°`**（`R_lift 4.31°`），真机大箱连拿 **`+4.00`**；遗留短板：① 错漏刚离开箱顶 `125°→70°` 黄金抬升段；② 左臂 `L_lift` 误差 `12.45°` 达右臂 `2.9×` |
| **Reward V3** | `seeed_zzx89_reward_v3_800` | 对称精准压触 + **`u_t - v_t > 0.15` 超死区防扎箱重罚 `+0.5×`** + 导数判定 **`delta_lift < -0.02`** 刚抬离防带回 | 验证梯度健康无爆炸，正式作为 `V4/V5` 核心损失内核合入 |
| **V4** (`step1200`) | 接 `V2`, `1200 步`, `4e-5` | `Reward V3` + `±1.5°` 状态噪声 + `image_augment` + **误换 `seeed_zzx89.json`** + 软袋 `2×` | 离线总 MAE 倒退至 `8.46°`，按压偏置深偏 **`+13.90°`**（实机 `133905` 右肩冲到 `152.4°`），精确定位到**统计换尺祸首**后立即停止继续迭代该线 |
| **V5-WorldModel**（当前在训） | `lingbot_zzx95_wm_v5_800`<br>接 `V2 step800`, `800 步`, `2.5e-5` | **① 解冻 VLM (`train_expert_only: false`, `grad_ckpt: true`) + 双世界模型权重 `0.02` (`5×`)<br>② 合入 `zuo1~zuo5` 4× 过采样（`25,235 帧`）<br>③ 左臂触包对位增益 `L_pan/L_elbow +0.8×`<br>④ 锚定原 `seeed_zzx.json` + 还原箱/袋 `1×` 配比 + `Reward V3` + `State Noise ±1.5°` + `image_augment`** | **当前在训终极主力**：8 卡零 OOM 跑通，第 68 步实时 **`Loss=0.1646, VLA_Loss=0.1299, Depth_Loss=0.7759, Future_Depth_Loss=0.7759, FutureVideo_Loss=0.1070, GradNorm=1.32`（`22.8s/step`）**，`step_400` 预期 00:36、`step_800` 预期 03:30 产出 |

### 7.2 `V5` 训练层四大核心源码公式全解（`modeling_lingbot_vla_v2.py`）

1. **本体防死背噪声（`LINGBOT_STATE_NOISE_STD=0.05`）**：
   $$\tilde{s}_{t, 0:12} = s_{t, 0:12} + \epsilon, \quad \epsilon \sim \mathcal{N}(0, 0.05^2 I)$$
   标准化空间标准差 `0.05` 约等于物理角度 **`±1.5°`**（仅加在 `12` 个手臂关节状态，不动夹爪及垫零维度）。这直接封死模型靠记住“上一步手臂在 `80.1°` 所以这一步必输出固定轨迹”的惰性捷径，迫使其每帧认真读视觉画面纠偏。
2. **`Reward V3` 对称精准接触 + 超死区防扎箱 + 刚抬离防带回（`LINGBOT_REWARD_V3=1`）**：
   - 触包段掩码：`left_press = actions[:,:,1] > 0.35`，`right_press = actions[:,:,7] > 0.35`（对应下压超过均值 `+0.35σ`）；
   - 该时段整步梯度权重放大 `1.0 + 0.6*L + 0.5*R`，对应肩肘俯仰维额外给 **`+0.8×` 精确对称跟踪增益**；
   - 防过压扎箱死区 penalty：若模型预测速度向量比真实值额外往深压方向超过归一化死区 `0.15`（即 $u_t - v_t > 0.15$ 约超深 `+3.5°`），额外触发 **`+0.5×` 惩罚梯度**；
   - 刚抬离撤回黄金段（解决 `V2` 漏掉 `125°→70°` 瞬间的问题）：定义真实差分抬升导数 $\Delta_{\text{lift}} = a_{t+1,\text{lift}} - a_{t,\text{lift}} < -0.02$ 并集上高位回撤掩码 `actions < -0.10`，若在撤离期肩高过低则对肩俯仰施加 **`+1.2×`** 重罚，对肘前伸蹭箱顶施加 **`+1.0×`** 惩罚。
3. **`V5` 左臂对位专属增益（`LINGBOT_LEFT_ALIGN_BOOST=1`）**：
   $$\text{dim\_mult}[:, :, 0] += 0.8 \cdot \text{left\_press}, \qquad \text{dim\_mult}[:, :, 2] += 0.8 \cdot \text{left\_press}$$
   在左臂处于 `left_press` 触包阶段时，专门对左肩横摆 **`L_pan (0)`** 与左肘前后伸展 **`L_elbow (2)`** 额外各注入 **`+0.8×`** 损失权重，配合 `zuo1~zuo5` 4× 多落点样本彻底消灭左臂偏斜扫空与钩盒角翻倒顽疾。
4. **三视角一致光度增强（`image_augment: true`）**：
   每条样本以共享随机种子同时扰动顶视、左腕、右腕三幅图像亮度、对比度与色调，增强对不同桌面照度与反光箱面的鲁棒性，**严禁几何左右翻转**。

### 7.3 `seeed_zzx95_wm_v5_800.yaml` 完整核心配置清单

```yaml
model:
  model_path: /home/vla_seeed/output/lingbot_zzx89_reward_v2_800/checkpoints/global_step_800/hf_ckpt
  tokenizer_path: /home/vla_seeed/models/models/Qwen--Qwen3-VL-4B-Instruct/snapshots/master
  post_training: true
  adanorm_time: true
  config_key: LingbotVLAV2Config
  moe_implementation: fused

data:
  datasets_type: vla
  data_name: multi
  train_path: assets/training_data/seeed_zzx95_wm_v5.txt
  image_augment: true
  norm_stats_file: assets/norm_stats/seeed_zzx.json   # 锁定 V2 原始尺度，严禁中途改统计！
  use_future_image: true                              # 开启未来帧供应世界模型对齐

train:
  output_dir: /home/vla_seeed/output/lingbot_zzx95_wm_v5_800
  enable_gradient_checkpointing: true
  vlm_fsdp: true
  data_parallel_mode: fsdp2
  freeze_vision_encoder: true
  train_expert_only: false                            # 核心：解冻 Qwen3-VL + 双世界模型头！
  optimizer: muon
  lr: 2.5e-5
  lr_decay_style: cosine
  micro_batch_size: 1
  global_batch_size: 8
  max_steps: 800
  save_steps: 400
  align_params:
    depth_loss_weight: 0.02                           # 空间 3D 当前深度权重 (5x)
    future_depth_loss_weight: 0.02                    # 空间 3D 未来深度权重 (5x)
    use_future_video: true
    depth:
      use_future_depth: true
      block_future_depth_to_action: false             # 允许动作专家查询未来深度表征
    video:
      attention_mode: flex_block_causal
      block_suffix_to_future_video: false             # 允许动作专家查询未来视频表征
      num_future_frames: 1
      effective_fps: 1.0
      future_video_loss_weight: 0.02                  # 时序未来视频世界模型权重 (5x)
```

### 7.4 远端 8 卡启动、监控与安全停机指令

```bash
# 1. 连接集群（独立通道，避免抢占主控复用）
ssh -o ControlMaster=no root@172.16.221.13
cd /home/vla_seeed/workspace/lingbot-vla-v2
export PATH=/home/vla_seeed/envs/lingbotvla/bin:$PATH

# 2. 注入物理塑形环境变量并后台无中断启动
export LINGBOT_REWARD_V3=1
export LINGBOT_LEFT_ALIGN_BOOST=1
export LINGBOT_STATE_NOISE_STD=0.05
setsid bash train.sh tasks/vla/train_lingbotvla.py \
  ./configs/vla/real_robot/seeed_zzx95_wm_v5_800.yaml \
  </dev/null >/home/vla_seeed/output/lingbot_zzx95_wm_v5_800.log 2>&1 &

# 3. 实时观察 8 卡显存、温度与全部 5 项 Loss
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
grep -E 'Step [0-9]+/|VLA_Loss|Depth_Loss|FutureVideo_Loss|async_hf' \
  /home/vla_seeed/output/lingbot_zzx95_wm_v5_800.log | tail -n 15

# 4. 如需提前停止任务（强制用字符类防自杀写法，切勿裸写 pkill -f）
pkill -f '[s]eeed_zzx95_wm_v5_800.yaml'
```

---

## 第 8 章｜权重回传与 RTX 5090 离线双基准测评流程

### 8.1 12 GB 权重断点拉取与模型目录独立配置规范

每当远端产出 `global_step_400` 或 `global_step_800` 并且确认后台异步 HF 转存线程（`hf_success` 且无 `.tmp` 残留）完成后，单线程拉回本地数据盘 `/media/legion/Data/rebot_models/models/`（**严禁双开并发 `rsync` 写同一目录防止文件损坏**）：

```bash
DST=/media/legion/Data/rebot_models/models/lingbot_zzx95_wm_v5_step400
BASE=/media/legion/Data/rebot_models/models/lingbot_zzx89_reward_v2_step800
mkdir -p "$DST"

rsync -ah --partial --stats -e "ssh -o ControlMaster=no" \
  root@172.16.221.13:/home/vla_seeed/output/lingbot_zzx95_wm_v5_800/checkpoints/global_step_400/hf_ckpt/ \
  "$DST/"

# 拷贝与之匹配的机器人配置与归一化文件（确保模型级统计彻底隔离）
cp "$BASE/seeed_zzx.yaml" "$DST/seeed_zzx.yaml"
cp "$BASE/seeed_zzx.json" "$DST/seeed_zzx.json"
cp "$BASE/lingbotvla_cli.yaml" "$DST/lingbotvla_cli.yaml"
```

> **模型自动统计隔离机制**：[lingbot_eval_entry.py](backend/lingbot_eval_entry.py#L690-L696) 在加载时检查模型文件夹内文件清单：若存在 `seeed_zzx89.json` 则加载对应 `assets/norm_stats/seeed_zzx89.json`，否则默认锚定 `assets/norm_stats/seeed_zzx.json`，保障多版本权重在同一个 Web 下拉菜单里共存、切换零串扰。

### 8.2 RTX 5090 本地双基准测评体系与真实对比实证

为防止带缺陷的权重直接上机砸坏包裹或撞损电机，每次新版本回传必须先跑通 RTX 5090 离线双检验：
1. **30 组分层离线数据集**（`/media/legion/Data/rebot_models/eval_zzx89_30.pkl`，`60 MB`）：均匀分层抽样 **`10 组早期大/中箱 (box_early)` + `10 组中期箱 (box_mid)` + `10 组扁软袋 (soft_bag)`**；
2. **真机事故关键帧重放**：抽取过去真机日志 `20261128_210302` / `161240` 中发生扎箱或左臂推空的原始三路图像 + 实测 14 维状态，检验新权重首步/峰值压深预测是否纠正偏差。

**实测横向标杆对照（已记录真实离线 + 真机检验数据）**：

| 评测指标 | `V2 step800`（现役基线） | `V4 step1200`（已停迭代对照） | 判据阈值 / 准入门槛（新版本需满足） |
|---|---:|---:|---|
| **30 组总关节 MAE** | **`6.96°`** | `8.46°`（退化） | **低于 `6.96°`** |
| **左肩 `L_lift` MAE** | `12.45°` | `15.53°` | 明显收敛（目标 `< 10°`） |
| **右肩 `R_lift` MAE** | **`4.31°`** | `6.84°` | 保持 `< 5.0°` |
| **分场景 MAE (`早期箱/中期箱/软袋`)** | `6.19° / 7.05° / 7.65°` | 全局偏高 | 三场景均衡下降，无软袋偏科退化 |
| **按压系统偏置 (`L / R`)** | `-0.79° / -5.88°` | **`+5.97° / +13.90°`**（深偏重压） | 系统偏置绝对值 `< ±5°` |
| **真机回放 `133905`（扁包/低位）`R_max`** | `133.9°` | `152.4°`（过大） | 适度贴压且不顶死机座 |

---

## 第 9 章｜真机部署、18Hz 闭环控制与硬件安全工程

### 9.1 真机启动前 7 步安全核查清单

1. 检查桌面无金属螺丝刀、杂物或未固定线缆；包裹放在中右初始区域（高约 `2~20 cm`）。
2. 检查 `/media/legion/Data` 已挂载且 [config.json](backend/config.json) 中三路相机均为 `1280×720 MJPG`。
3. 确认双主臂处于安全闲置或断电态，无人手误触遥操杆。
4. 在 Web 控制台 `设备连接` 页查看双从臂无通信报错、端口 `/dev/ttyACM0` 与 `/dev/ttyACM1` 可写。
5. 在 `相机预览` 确认三路画面延迟正常、顶视无绿屏花屏。
6. 于 `模型评估` 页选中已通过离线基准的模型（例如 `models/lingbot_zzx95_wm_v5_step800`），确认参数为：
   - **`async_inference: false`**（同步推理，首块零积压）
   - **`async_control_hz: 18.0`**、`async_max_step_deg: 5.5`
   - `pre_pose_hover: true`、`auto_home: true`
7. **操作员手始终放在物理急停按钮旁，再点击开始评估！**

### 9.2 `lingbot_eval_entry.py` 核心机制逐项解构

1. **CUDA 首次推理预热消除延迟**（[lingbot_eval_entry.py#L708-L729](backend/lingbot_eval_entry.py#L708-L729)）：模型加载上显存后立即构造零图前向编译一遍所有 Flash/Flex-Attention CUDA 内核并复位 `set_seed_everywhere(42)`，彻底避免正式第一回合首帧卡顿超 `1.5s` 被缓冲判废。
2. **后台相机泵 `CameraPump` 与新鲜度门控**：30Hz 非阻塞采集线程独立拉取 `("深度相机", "左", "右")`，并记录每路系统绝对采集时间戳。任一通道静止超时（默认 `camera_max_age_s=1.5s`）立即冻结悬停并告警，**绝不用过期黑帧驱动真机**。
3. **平滑悬停预备位（`pre_pose` 余弦插值）**：启动任务前在 `30 Hz` 以 $0.5(1 - \cos(\pi i / N))$ 余弦缓起曲线花 `2.5~5.0s` 将双臂从任意姿态平稳牵引至标准悬停位（最大允许残差 `≤ 3.0°`），完全消除上电猛冲。
4. **同步 vs 异步缓冲区（`FullActionChunkBuffer`，[async_action_buffer.py](backend/async_action_buffer.py)）**：
   - **同步模式（`put_synchronous`，现役主力默认）**：控制环消耗完上一整块 `50` 步动作后才触发下一次视觉拍照与模型去噪；去噪的 `0.5s` 期间保持当前稳定实测姿态悬停，**彻底消除观测过期滞后，轨迹最精准**。
   - **异步模式（`put`, `align_obs_tick=True, blend_steps=4`）**：若启用提前预取，缓冲区先按观测拍摄号计算过时步数 `elapsed = tick - obs_tick` 丢弃已滞后的前缀步骤，再对旧块末尾与新块起点做 `4` 步线性插值融合，杜绝接缝回卷顿挫。
5. **动力学防抽飞参数红线**：真实对比测试证实，若设到 **`25 Hz + 8.0°`（折合单轴极限摆速 `200°/s`）** 撞击轻质空纸箱会瞬间把纸箱凌空抽飞出桌；将控制频率稳控在 **`18 Hz`、单步极限 `5.5°`** 时（峰值约 `99°/s`），所有箱型均紧贴桌面平稳滑行。
6. **`DynamicTaskRouter` 热切换子任务**：支持运行中通过监控 `/tmp/lingbot_current_task.txt` 文件变化毫秒级热更新文本指令，无需重载 `13 GB` 显存模型。
7. **全量密集诊断落盘（`logs/lingbot_eval/<run_id>/`）**：
   - `inference.jsonl`：记录每步块请求号、精确 `camera_captured_at`、`state_measured_action` 与 50 步动作；
   - `control.jsonl`：每 `2s` 记录关节实测、缓冲区规划、`command_motor_deg` 与跟随误差峰值；
   - `request_XXXXX_source.jpg` + `_depth.png`：每次推理的三路高清原图+深度；
   - **`frames/frame_XXXXX.jpg` + `depth_XXXXX.png`**：每 `0.5 秒` 高频抓拍的连续顶视彩色流与 16-bit 深度流，确保物理裁判即使在长达 2.7 秒的动作块中途也能捕获倒箱/抽飞瞬间。
8. **三大刚性硬件防撞底线**（[lingbot_eval_entry.py#L1017-L1041](backend/lingbot_eval_entry.py#L1017-L1041)）：
   - **防撞互锁 `D3`**：当右臂在动作空间已探入中央交接带（`measured[7] < -30.0°`）时，强制限制左臂不得越过中央（`target[0] <= 5.0°`）且保持抬高避让（`target[1] <= 75.0°`）；反之左臂深入中右区（`measured[0] > 15.0°`）时，限制右臂 `target[7] >= -25.0°` 禁止闯入，从物理层根绝左右臂正面硬撞；
   - **动态超前与斜率限幅 `limit_action`**：步进角变化严禁超出 `max_step_deg (5.5°)`，指令超前真实电机反馈角严禁超过 `max_lead_deg`；
   - **堵转熔断 `FeedbackProgressWatchdog`**：监测若连续高指令却无法推动电机（碰撞卡死桌面或快递死角），即刻中止循环并平滑断使能保机安全。

---

## 第 10 章｜自动化 RGB-D 物理裁判与离线 RL 闭环（`RWR / Flow-DPO`）

### 10.1 倾斜桌面线性平面拟合与几何物理校验体系

由 [eval_reward_scorer.py](backend/eval_reward_scorer.py) 全自动对每局 `logs/lingbot_eval/<run_id>/` 进行离线全帧审查。其攻克了顶视单目无法测高、传统深度减固定阈值误判严重的三大难题：

1. **12 带倾斜桌面线性拟合（解决相机前倾 `> 200mm` 深度斜率假高箱问题）**：
   顶视奥比中光相机俯拍角度存在物理前倾，桌面近端与远端深度值实测相差超过 `200 mm`。脚本沿着图像纵向 `y ∈ [0.30H, 0.92H]` 等距取 **12 条横带**（屏蔽当前快递盒 `±15%` 包围区以免污染桌面点），取每带第 `80` 百分位（贴近真实桌面基准）进行 **3 轮鲁棒残差剔除的线性回归**：
   $$z_{\text{table}}(y) = m \cdot y + b$$
   再用盒子中心 $c_y$ 处的精确局部桌面深度减盒顶中央 60% 区域（第 65 百分位，避开近处机械臂遮挡）：
   $$h_{\text{box}} = \frac{\max\big(0,\, z_{\text{table}}(c_y) - z_{\text{box\_top}}\big)}{10.0} \quad (\text{cm})$$
   彻底把同一扁箱在桌前位置被误算成 `26 cm` 假高箱的问题拉回毫米级真实高度。
2. **体积守恒防立盒双校验（`BAD_*_TIP_OVER`）**：
   真机平推中即使发生角度微小变化也允许小幅波动，只有同时满足：**① 物理盒高骤增 `>= +5.5 cm`；② 顶面像素投影宽/面积明显缩窄或高宽比显著抬升**（说明原本平放的扁盒/立盒确实从躺姿翻立起来了），才精准判定为推翻重罚，绝不冤枉大盒推歪或手臂遮挡帧。
3. **真实时间戳切片对齐（`camera_captured_at`）**：
   将连续动作片段按每次推理请求拍照的真实物理时间戳半开区间 $[t_i, t_{i+1})$ 切分去匹配 `control.jsonl` 中最高频率的关节跟随误差，彻底解决此前用等间隔索引 `i * chunk_dur_s` 切错时区导致误判过载的隐患。

### 10.2 全维度奖惩评分标准全表

| 裁判标签 | 奖惩分值 | 底层物理与几何判定规则 |
|---|---:|---|
| `GOOD_RIGHT_PUSH` / `GOOD_LEFT_PUSH` | **`+1.0 ~ +2.0`** | 包裹重心/左沿有效向左推进 **`dx <= -25 px`**（跨遮挡片段 `<= -40 px`）+ 对应手臂深入可达区 + 确实大幅下压并有效横扫 **`> 10°~15°`** |
| `GOOD_PUSH_OUT_LEFT` | **`+1.5`** | 包裹已达画面最左待投放区（`cx0 < 180`）且左臂推到位（`L_pan > 35°`）成功将其清出左视野 |
| `BAD_RIGHT_OVERPRESS` / `BAD_LEFT_OVERPRESS` | **`-1.5`** | 未能有效推走（`dx > -100 px`）+ 实测停在深压区（`meas_end >= 98°`）+ 模型持续指令进一步深压过冲 **`>= +20°`** |
| `BAD_RIGHT_TIP_OVER` / `BAD_LEFT_TIP_OVER` | **`-1.5`** | 倾斜桌面拟合高度骤增 `>= +5.5 cm` 且体积守恒条件检验通过（箱体翻立） |
| `BAD_RIGHT_FLUNG` / `BAD_LEFT_FLUNG` | **`-1.5`** | 机械臂发生快速大扫动后包裹并非正常从左侧出画，而在工作区中间连续 `>= 3` 帧突然消失（抽飞出桌） |
| `BAD_RIGHT_DRAG_BACK` / `BAD_LEFT_DRAG_BACK` | **`-2.0`** | 推进结束回摆时未抬高离箱，造成包裹被反向向右拖回 **`>= +20 px`** |
| `BAD_RIGHT_REVERSE` / `BAD_LEFT_REVERSE` | **`-2.0`** | 在推包接触过程中反而将包裹向右侧反推 **`>= +25 px`** |
| `BAD_*_SKEW` / `MISS_*_SHALLOW` / `MISS_*_OFFSET` | `-1.0 ~ -1.2` | 大幅扫动但包裹几乎纹丝不动（空推/偏置未碰实）或纵向严重跑偏 |
| `UNSAFE_OVERLOAD` / `UNSAFE_COLLISION` | **`-2.0`** | 真实时间戳窗口内关节跟随滞后 `> 28°`、撞击限位或触发双臂中央干涉碰撞 |
| `HUMAN_INTERVENTION` / `NEUTRAL` / `RETREAT_RESET` | **`0.0`** | 检出人手伸入桌内扶正摆包、起步对位与无带回的干净撤回均中性豁免，不污染奖惩数据集 |

### 10.3 `Eval → Score → RWR / Flow-DPO` 离线强化闭环流程

1. 每轮真机批量测评结束后运行 `eval_reward_scorer.py --limit 15` 自动产出 `reward_scores.json` 与可视化标注图集；
2. **正例回流（RWR, Reward-Weighted Regression）**：筛选所有 🟢 绿牌成功推包与安全接力段（`+1.0 ~ +2.0`），将其 `inference.jsonl` 关联帧与高权重采纳为在线强化正样本池；
3. **错题负向排斥（Flow-DPO）**：收集全部 🔴 红牌负样本块（过压扎箱、翻盒、带回、推偏），构建同观测状态下的负样本偏好对（`y_win` 来自安全示教/绿牌，`y_lose` 来自红牌错题），直接输入流匹配偏好损失施加排斥梯度，彻底摆脱人工盲调超参。

---

## 第 11 章｜Web 主控平台（`8000`）、V5 多曲线看板、图库（`8765`）与测试

### 11.1 控制台 12 大功能页与 V5 世界模型实时多曲线看板

本地 FastAPI 服务（[backend/main.py](backend/main.py)）面向浏览器提供 12 个高集成中文页面：
- **核心调试与作业页**：`首页概览 (home)`、`环境部署 (setup)`、`设备连接 (connect)`、`相机与深度预览 (camera)`、`主从遥操作 (teleop)`、`LeRobot 数据录制与归档 (dataset)`、`数据集浏览回放 (viewer)`、`模型训练 (train)`、`真机策略评估 (eval)`、`日志与命令 (logs)`、`目标标注与面单业务 (yolo)`。
- **全新升级的 V5 世界模型多曲线监控看板（位于 `模型训练` 与 `日志与命令` 页面及全屏放大模态框）**：
  - 由 [remote_training_metrics_v2.py](backend/remote_training_metrics_v2.py) 自动通过 SSH 解析远端正在执行的 LingBot 训练 YAML `max_steps`（**精准显示进度分母 `XX / 800` 及百分比与预计剩余时间 `ETA`，彻底修正此前把 `steps_per_epoch = 3154` 误作分母的问题**）；
  - 同时实时抽取 **5 条完整联合指标曲线** 并配合自动换行图例与右端数值防重叠避让：
    1. **`Total Loss`**（蓝色 `#2563eb`）：总联合损失；
    2. **`VLA Loss`**（绿色 `#16a34a`）：Action Expert Flow Matching 动作损失；
    3. **`Depth (WM)`**（琥珀 `#d97706`）：`MoRGBD` 空间当前 3D 深度对齐损失；
    4. **`FutDepth (WM)`**（紫色 `#9333ea`）：`MoRGBD` 未来 `t+1s` 3D 深度预测损失；
    5. **`FutVideo (WM)`**（青色 `#0891b2`）：`DINO-Video` 未来视频演变预测损失。
  - **一键三模式视图切换**：支持在面板顶部即时切换 **`全部 5 曲线` / `动作 VLA` / `世界模型 WM`**，查看任意视角独立自动放缩的 Y 轴动态。

### 11.2 局域网裁判与视觉核查静态图库（端口 `8765`）

通过独立静态文件服务向局域网任何电脑/平板/手机展示可视化测评成果：
- 物理裁判 14+ 局总览看板：`http://172.18.27.47:8765/index.html`（或 Wi-Fi 地址 `http://172.16.141.164:8765/index.html`）；
- V4 / 对比局三路原图与动作数值逐帧诊断页：`http://172.18.27.47:8765/v4_debug.html`；
- VLM 快递检测示意原图：`http://172.18.27.47:8765/parcel_detected_1.jpg`。

```bash
# 如主机重启后需要手动恢复 8765 静态图库：
python3 -m http.server 8765 --bind 0.0.0.0 --directory /home/legion/rebot_web/outputs/reward_scoring
```

### 11.3 核心 HTTP / WebSocket API 与自动化测试验证

- **系统与硬件接口**：`GET /api/status`、`GET /api/runtime`、`GET/POST /api/config`、`POST /api/connect`、`POST /api/disconnect`、`POST /api/stop`、`GET /api/ports`、`POST /api/devices/home-and-disable`；
- **相机与深度接口**：`POST /api/cameras/scan`、`GET /api/cameras/devices`、`GET /api/camera/stream`、`GET /api/camera/snapshot`、`GET /api/depth/snapshot`；
- **遥操、训练、远端多曲线监控与日志推流**：`POST /api/teleop/start`、`GET /api/train/remote-metrics?force=1`、`WS /ws/logs`、`WS /ws/monitor`。
- **核心自动化单元测试运行命令**：
  ```bash
  cd /home/legion/rebot_web
  PYTHONPATH=. /home/legion/miniconda3/envs/lerobot/bin/python -m unittest discover -s tests -p "test_remote_training_metrics.py"
  PYTHONPATH=. /home/legion/miniconda3/envs/lerobot/bin/python -m unittest discover -s tests -p "test_lingbot_vla_v2.py"
  PYTHONPATH=. /home/legion/miniconda3/envs/lerobot/bin/python -m unittest discover -s tests -p "test_*.py"
  ```

---

## 第 12 章｜实战排错手册（10 大真实故障与根治台账）

| # | 故障现象 | 深度根因定位 | 诊断命令 / 关键线索 | 永久根治方案 |
|---:|---|---|---|---|
| **1** | **重启电脑后 Web 模型下拉框全部为空** | `/dev/nvme0n1p4` (`ntfs3`) 未写入 `/etc/fstab` 自动挂载，`rebot_web/models` 软链指向未就绪的路径而悬空 | `ls -la /home/legion/rebot_web/models` 与 `lsblk -f` | 已将 `UUID=B0F2B5BAF2B584DE` 加 `nofail` 写入 `/etc/fstab`，并在 `rebot-web.service` 声明 `After=local-fs.target` |
| **2** | **顶视相机大面积亮绿块/下半屏撕裂花屏** | 3 路 `1920×1080 MJPG` + 奥比中光 16-bit 深度 + 双臂同挤 USB 2.0 480M 总线引起 MJPG 数据包丢包截断 | 检查 `Bus 003` 设备拓扑及 `config.json` 相机分辨率 | 在 [config.json](backend/config.json#L57-L91) 统一改为 `16:9` **`1280×720 @ 30fps MJPG`**（帧带宽降至 44%），并建议奥比中光优先插蓝色 USB 3.0 口 |
| **3** | **微调新模型按压反而系统性过深（`+13.9°` 偏置）** | 基于 `seeed_zzx.json` 练成的权重中途切到 `seeed_zzx89.json`（右肩 `std` 由 `22.11°` 涨至 `29.51°`）放大了反归一化输出 | 离线 30 组回放与比对 `seeed_zzx*.json` 中 `std` 参数 | 在 [lingbot_eval_entry.py](backend/lingbot_eval_entry.py#L690-L696) 实行模型目录级统计隔离，续训严格锚定原 `seeed_zzx.json` |
| **4** | **真机将空纸箱直接抽飞出桌面** | `25 Hz + 8.0°`（角速度 `200°/s`）瞬时冲量大于轻纸箱静摩擦极限 | 检查 `inference.jsonl` 步频及高频视频连续 3 帧消失 | 真机主配置锁定 **`async_control_hz=18.0`, `async_max_step_deg=5.5`**，并在裁判加入 `BAD_*_FLUNG` 红牌 |
| **5** | **桌面近前侧矮盒被裁判误判为 `26 cm` 假高箱** | 顶视相机倾斜架设产生 `> 200 mm` 桌面纵深梯度，统一常量桌深基准彻底失真 | 打印图像纵行不同深度差 | [eval_reward_scorer.py](backend/eval_reward_scorer.py#L142-L167) 改用 12 横带鲁棒线性拟合 `z_table(y) = m·y + b` 局部减除 |
| **6** | **左臂接力只钩盒子边角就横推导致翻盒或扫偏** | 原训练集中左臂接力片段视角变体极少，导致左肩 `L_lift` 误差长期为右臂 `2.5~3×`，且缺乏横向对位梯度监督 | `V2` 离线分关节误差：`L_lift 12.45°` vs `R_lift 4.31°` | 采录 `zuo1~zuo5` 多落点左臂专修数据 `4×` 过采样 + 开启 `LINGBOT_LEFT_ALIGN_BOOST=1` 给 `L_pan/L_elbow` 额外 `+0.8×` |
| **7** | **训练曲线进度错显示为 `20/3154` 且看不到世界模型曲线** | 解析脚本只匹配日志里每轮步数 `Step 20/3154` 而未读取 YAML `max_steps=800`，前端也仅绘制 `Train/Val` 两根线 | 对比日志前缀 `Step: 20/800` 与正文 `Step 20/3154` | 修复 [remote_training_metrics_v2.py](backend/remote_training_metrics_v2.py) 优先抽取 YAML `max_steps=800` 并解析 5 项 Loss；前端升级为 V5 世界模型多曲线自适应看板 |
| **8** | **评估启动直接报错 `Permission denied: .../lerobot/bin/python`** | conda 环境中 `bin/python` 软链接意外被文本内容覆盖 | `ls -l /home/legion/miniconda3/envs/lerobot/bin/python*` | 备份异常文件后重建 `ln -s python3.12 python` 软链接并重启 `rebot-web.service` |
| **9** | **远端执行 `pkill -f ...` 把自己 SSH 会话一起杀死（`exit 255`）** | `pkill -f pattern` 匹配到当前外层 `ssh ... "bash -c ..."` 命令自身文本 | SSH 返回码 `255` 且目标训练仍残留在后台 | 所有 `pkill` 强制加字符类防自命中：**`pkill -f '[s]eeed_...'`** |
| **10** | **新拉权重文件夹同时出现两套 `rsync` 引发文件写坏或残片** | 服务重启/超时重复拉起了另一条写往同目录的 `rsync`，产生并发覆盖与 `.tmp` 残片 | `ps aux | grep rsync` 出现两个相同目标进程 | 单目标严禁并发拉取，保留先发完整 `rsync`，终止重复进程并清理隐藏临时文件后重验文件完整性 |

---

## 第 13 章｜全流程运维命令速查表与真机安全红线

### 13.1 日常高频运维指令速查

```bash
# 1. 重启 Web 主控制台并核查运行态（每次修改 backend/frontend 后执行）
sudo systemctl restart rebot-web.service && systemctl is-active rebot-web.service

# 2. 强制查询远端 V5 世界模型训练进度与 5 项 Loss 指标（本地 8000 服务）
curl -s "http://127.0.0.1:8000/api/train/remote-metrics?force=1" | \
  /home/legion/miniconda3/envs/lerobot/bin/python -m json.tool | head -n 45

# 3. 批量运行 RGB-D 自动物理裁判更新最近 15 局真机评分报告与图库
/home/legion/miniconda3/envs/lerobot/bin/python /home/legion/rebot_web/backend/eval_reward_scorer.py --limit 15

# 4. 校验开机自动挂载 (/etc/fstab) 与系统日志
sudo findmnt --verify --verbose
journalctl -u rebot-web.service -n 60 --no-pager

# 5. Python 后端修改静态语法检查 + 前端 JS 语法检查
/home/legion/miniconda3/envs/lerobot/bin/python -m py_compile \
  /home/legion/rebot_web/backend/lingbot_eval_entry.py \
  /home/legion/rebot_web/backend/eval_reward_scorer.py \
  /home/legion/rebot_web/backend/remote_training_metrics_v2.py
node --check /home/legion/rebot_web/frontend/static/js/common.js \
  /home/legion/rebot_web/frontend/static/js/train.js \
  /home/legion/rebot_web/frontend/static/js/logs.js
```

### 13.2 真机安全操作不可逾越的五条红线

1. **未通过 RTX 5090 离线 30 组基准及历史错题关键帧回放的新权重，严禁直接上真机！**
2. **启动真机推理前，必须在 Web 预览页肉眼确认三路 `1280×720` 相机流畅无绿屏、桌前无闲杂人员，且操作员手部始终按在物理急停按钮旁！**
3. **接续已有检查点做微调时，严禁中途更换不同尺度的 `norm_stats.json`，切忌擅自删除 `D3` 双臂中央防撞互锁！**
4. **切勿在推理代码中外挂硬编码推箱/硬降脚本掩盖模型短板，所有物理行为缺陷一律通过数据配比、世界模型与损失函数塑形在训练源头解决！**
5. **真机评估控制参数保持在 `18 Hz, max_step_deg ≤ 5.5°, sync 模式为主`，防止高角速度冲量抽飞纸箱或损坏达妙减速器！**
