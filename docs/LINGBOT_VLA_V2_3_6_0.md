# 3.6.0：LingBot-VLA 2.0 远端微调

按用户切换后的任务新增LingBot-VLA 2.0微调，停止继续此前未完成的工作。没有继续部署WALL-X或更换当前实体机器人推理策略。

## 入口

Web“模型训练”页面新增独立的LingBot远端微调表单，支持自动保存、相机映射、LoRA/常规微调、GPU数、每卡微批、梯度累积、学习率、执行步数及保存间隔。生成计划、下载配置和下载完整文件夹不调用本机训练进程。相机源按数组原子保存，避免相机键改名后旧键残留在配置里。

关联文件在 `model_trainer/lingbot_vla_v2/`，主入口 `train_remote.py`。使用单独Python 3.12远端训练环境，不升级Ubuntu机器人控制环境。完整操作步骤见该目录README。

采用官方LeRobot的LingBot-VLA 2.0实现。LeRobot固定提交 `b00571809f7cab69abeee19744d8dd3c18977aa2`，基座 `lerobot/lingbot_vla_v2_base` 固定提交 `32d0a32a881c351d28b6c970ab4ecbc119d29e79`。没有把Robbyant原生配置冒充LeRobot配置；未下载或重分发6B权重。

14维动作通过官方槽处理器分别映射12个臂关节与2个夹爪，保留原始单位、关节顺序和独立的状态/动作统计。三路RGB需要明确匹配顶部/左腕/右腕；保留官方深度和未来视频蒸馏，教师从RGB生成监督，不要求采集数据附带真实深度。

默认8卡FSDP2、bf16、梯度检查点、冻结视觉编码器，LoRA rank16，每卡微批1、累积4，有效批大小32。保存原模型，新建输出目录。LoRA产物为适配器，必须连同基座按官方流程加载。当前ACT/SmolVLA异步执行器不会自动接管LingBot检查点。

## 验证

- 23项Python回归测试通过，覆盖槽映射及逆序还原、参数边界、固定官方CLI字段、三相机与统计检查、独立文件夹dry-run、API不启动本机训练、下载文件完整性及原ACT训练回归。
- Playwright浏览器测试使用隔离页面、真实自动保存脚本及拦截的API，验证GPU数保存、相机改名不残留旧键、配置生成/下载、整包下载前刷新保存、失败状态反馈。没有连接真实设备/API。截图 `/tmp/rebot-lingbot-training-ui.png`。
- 只读检查现有all_1：30剧集、17419帧；14维名称、三路RGB视频和mean/std统计通过。没有解码整套数据或修改数据集。
- 对照固定提交的官方dataclass记录CLI字段，避免混用旧版`--eval_freq`或录制器专用参数；实际使用`--env_eval_freq=0`。
- 本机未安装新训练依赖，未下载基座或教师，未连接远端服务器，也未执行GPU训练。因此未验证实际显存、NCCL与训练收敛；远端先执行`--check`，再启动短步数训练验证。

## 真机评估的完整动作块调度

LingBot单次推理约需0.6–0.7秒，30Hz控制下已经跨越约20个动作tick。若沿用ACT的低延迟“按绝对tick拼接后缀”策略，新块前段会因推理耗时被丢弃，预取块也只把尾部接在旧块后面，容易省略模型学习到的接近、接触和开始推动阶段。

真机评估现使用完整动作块预取：当前块始终执行完整；下一块在后台提前推理，只暂存、不与当前块拼接；当前块结束后，下一块从第0步完整启用。预取触发点同时参考 `prefetch_ratio` 和最近实测推理延迟，默认不会仅因60%阈值而过早生成动作。同步模式继续使用完整块，行为不变。

Web评估诊断日志新增 `strategy=full_chunk_prefetch`、`activated_chunks`；控制日志新增 `buffer_strategy`。独立分拣包的LingBot原生推理也使用相同策略；ACT/SmolVLA仍保留原有低延迟后缀对齐逻辑。

Web服务重启后才会加载新API与版本。在现有硬件任务收尾完成后执行：

```bash
sudo systemctl restart rebot-web
```

官方来源：

- https://github.com/Robbyant/lingbot-vla-v2
- https://huggingface.co/docs/lerobot/main/en/lingbot_vla_v2
- https://huggingface.co/docs/lerobot/main/en/multi_gpu_training
- https://huggingface.co/lerobot/lingbot_vla_v2_base
