# 配置与运行产物

## 按模型选择 YAML

| 模型 | 配置文件 |
| --- | --- |
| 原版单相机 ACT | [train.yaml](../configs/train.yaml) |
| M0 双 RGB | [m0.yaml](../configs/act_study/m0.yaml) |
| M1 双 RGB + 深度 | [m1.yaml](../configs/act_study/m1.yaml) |
| M2 双 RGB + 流匹配 | [m2.yaml](../configs/act_study/m2.yaml) |
| M3 双 RGB + 深度 + 流匹配 | [m3.yaml](../configs/act_study/m3.yaml) |
| M8 双 RGB + 腕部深度 | [m8.yaml](../configs/act_study/m8.yaml) |
| M8 双 RGB | [m8_rgb2.yaml](../configs/act_study/m8_rgb2.yaml) |
| M8 原分辨率 | [m8_full.yaml](../configs/act_study/m8_full.yaml)、[m8_rgb2_full.yaml](../configs/act_study/m8_rgb2_full.yaml) |

在项目根目录运行 `./run.sh <操作> [模型]`。操作用 `train`、`replay` 或 `infer`，模型用 `act`、`m0`、`m1`、`m2`、`m3` 或 `m8`。省略模型时使用 M3。训练数据集与推理检查点由所选模型的 YAML 指定。

```bash
./run.sh train m0
./run.sh replay m0
./run.sh infer m3

./run.sh train act
./run.sh replay act
./run.sh infer act
```

也可以用 `--model m3`。命令行显式传入的参数覆盖 YAML，配置中的相对路径从项目根目录解析。使用自定义数据集和检查点时，可以编辑模型配置或通过 `--config` 加载另一份 YAML。各模型预设默认使用 CUDA 和 50 步预测。原版 `train.sh`、`evaluate.sh` 以及无模型参数的 `run.sh evaluate` 继续使用原版 ACT。

M0–M3 默认采用原版 ACT 的 512 维、8 个注意力头、3200 维前馈层和 4/1/4 层设置。训练阶段、检查点目录及正式数据集设置见 [四组训练说明](ACT_RGBD_IMPLEMENTATION.md#训练-m0m3)。

M0–M3 和 M8 的正式预设默认读取 `prepared/open_door_rgb2d/full` 与同级的 `split.json`。准备数据的命令见 [新电脑训练 M8](../README.md#在新电脑上训练-m8)。

M2 从 M0 初始化，M3 从 M1 初始化。先训练相应父组。原版超参数位于 `policy`、`training`、`logging` 和 `checkpoint`，离线评估选项位于 `evaluation`。四组的训练超参数在各自文件顶层，训练输出和续训路径在 `run`，离线推理在 `replay`，真机设置在 `robot_inference`。

| 常改参数 | 用法 |
| --- | --- |
| 预测与消费长度 | `chunk_size` 决定训练时预测多少步。Study 的 `replay.execution_steps` 和 `robot_inference.replan_action_steps` 可覆盖检查点的消费前缀 |
| 模型和损失 | 可改 Transformer 维度、头数、层数、dropout、VAE 开关和 KL 权重。M2/M3 还可改热身更新数、修正器宽度及学习率 |
| GPU 与精度 | 训练默认 CUDA/BF16。回放和真机有单独的设备与精度。真机精度为 `null` 时继承检查点 |
| 离线模式 | Study 可设数据划分、episode、起点、帧数和移动阈值。M2/M3/M8 可用 `refinement_steps: 0` 回放 ACT 提议，或用正次数配合 `compare_zero: true` 做同权重对照 |
| 真机模式 | 原版支持 `replan`、`chunk`、`temporal`、`hybrid`。M0–M3 和 M8 使用 `replan`。夹爪支持 `hold` 和 `policy`，发送动作通过命令行 `--execute` 启用 |

调整 Study 的训练步数或输出目录后，把 `replay.checkpoint` 和 `robot_inference.checkpoint` 指向本次产物。父组产物变化时同步更新 M2/M3 的 `run.parent_checkpoint`，并与父组保持 ACT 架构和数据配置一致。续训时填 `run.resume` 和新的 `run.output`，父模型初始化路径由续训检查点接管。更改预测长度或模型架构后需要重新训练，推理按实际加载检查点的模型形状运行。

## M8 训练和回放

M8 在 ACT 上使用共享的 DINOv3 ViT-S/16。两路 RGB 在模型内按同一分辨率缩放到默认宽 512、高 384。`rgb2d` 在已配准的腕部深度原图上按 RGB patch 统计有效深度的中位数、第 25 百分位和有效像素比例。小 MLP 把统计量投影到 ACT 的特征维度，以有效比例缩放后加到对应腕部 token。空 patch 的深度增量为零。

编码器读取固定视角和下采样后的腕部特征，解码器额外通过交叉注意力读取原腕部 patch。随后每个动作 token 默认选择四个 FFN 专家中的两个，训练记录 `moe_balance`。M8 自行完成 `base`、`warmup`、`joint` 三阶段。前两阶段依次训练 ACT 和流匹配修正器，最后联合训练。流匹配修正六轴关节动作，第七维由 ACT 输出。

首次训练读取 `dinov3_weights` 指定的文件。Git 仓库附带 ViT-S/16 的 LVD-1689M 原始 PyTorch 权重，默认路径为 `weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth`。权重适用 Meta 的 DINOv3 许可证，许可证副本随权重提供。参见 [DINOv3 权重来源](https://github.com/facebookresearch/dinov3#pretrained-models)。

| 输入模式 | 默认 `384×512` | 原分辨率 `480×640` |
| --- | --- | --- |
| 双 RGB + 腕部深度 | [m8.yaml](../configs/act_study/m8.yaml) | [m8_full.yaml](../configs/act_study/m8_full.yaml) |
| 双 RGB | [m8_rgb2.yaml](../configs/act_study/m8_rgb2.yaml) | [m8_rgb2_full.yaml](../configs/act_study/m8_rgb2_full.yaml) |

```bash
./run.sh train m8
./run.sh replay m8
./run.sh infer m8

./run.sh train m8 --config configs/act_study/m8_full.yaml
./run.sh replay m8 --config configs/act_study/m8_full.yaml
./run.sh infer m8 --config configs/act_study/m8_full.yaml
```

双 RGB 使用表中对应 YAML，通过相同的训练、回放和真机入口运行。每档分辨率有各自的检查点路径。

四个预设默认从同一份 `observation-ready-v1` 的 `rgb2d` 数据取样。三个变体继承 `m8.yaml` 的公共参数，覆盖输入模式、分辨率或产物路径。纯 `rgb2` 数据可用于 `rgb2` 模式，需采用相同的状态、动作和时序契约。四个预设的 ACT 均为 512 维、8 个注意力头、3200 维前馈层，主编码器、解码器和 VAE 编码器为 4/1/4 层。使用 CUDA BF16、批大小 4，三个训练阶段分别运行 50,000、1,000、50,000 步，每 10,000 步和阶段结束时保存检查点。若用自定义数据目录和划分，检查 YAML 中的 `dataset`、`repo_id` 和 `split_file`。训练输出在 `runs/m8_<输入模式>_dinov3_h50`，原分辨率输出在 `runs/m8_<输入模式>_dinov3_full_h50`，回放与真机默认读取对应的 `joint-050000/pretrained_model`。逐层张量形状见 [M8 数据流](M8_DATA_FLOW.md)。

| 参数 | 用法 |
| --- | --- |
| `input_mode` | `rgb2` 或 `rgb2d`。训练、回放与真机使用配套的 YAML 和 checkpoint |
| `image_height / image_width` | 网络内缩放尺寸，DINOv3 下须为 16 的正整数倍。相机采集保持 640×480 |
| `freeze_backbone / dinov3_weights` | 默认冻结骨干。预训练权重只在首次训练时读取，并随模型保存。设为 `null` 仅适合随机权重冒烟 |
| `use_multiscale / wrist_pool_stride` | 开关腕部局部交叉注意力和设置送入编码器的腕部池化步长 |
| `use_moe / moe_experts / moe_top_k / moe_balance_weight` | 开关稀疏 FFN，设置专家总数、激活数及负载均衡损失权重 |
| `base_steps / warmup_steps / steps` | ACT 基础训练、修正器热身、联合训练的更新数 |
| `chunk_size / execution_steps` | 默认预测 50 步、执行前 4 步。训练 100 步版本时可复用逐帧数据并改 `chunk_size` |
| `refinement_steps` | 默认 2 次 Euler 修正。回放或真机可设为 0，输出当前 checkpoint 的 ACT 提议 |

回放可用 `--compare-zero` 对比同一 checkpoint 的两次修正与零修正。完成联合阶段后，用 `joint-*/pretrained_model` 目录内的模型和处理器运行回放或真机推理。训练输出包含阶段 checkpoint、逐步损失、数据指纹及初始 DINOv3 权重的 SHA-256。实现变更见 [M8 修改说明](M8_IMPLEMENTATION.md)。模型与真机的评价口径见 [RML63 模型训练与真机评价指标](EVALUATION_METRICS.md)。

## 原版 ACT 配置参考

默认配置是 `configs/train.yaml`。`--config another.yaml` 将该文件作为局部覆盖与默认配置合并；命令行训练参数最后覆盖。未知键、负数间隔和不支持的精度会直接报错。

| 配置项 | 默认值 | 含义 |
|---|---|---|
| dataset.source | data/source | 输入 LeRobotDataset v3 目录 |
| dataset.root / split_file | data/full / data/split.json | 准备后的数据与轨迹划分清单 |
| dataset.link_payload | false | true 时只在准备目录写训练统计量和元数据，data/videos/images 通过符号链接直接读取源数据。M0–M3 加载时会校验实际文件内容 |
| dataset.train_ratio / seed | 0.8 / 42 | 按完整 episode 划分；小数据集至少各保留一条 |
| training.steps / batch_size | 50000 / 32 | 优化步数和每批观测起点数 |
| training.run_name | act_50k_h50 | 50 步模型的训练输出名。已有目录需要恢复或换名 |
| training.mixed_precision | bf16 | 可选 bf16、fp16、字符串 "no" |
| training.num_workers / prefetch_factor | 2 / 2 | 数据读取并行度和预取量 |
| training.resume_config | null | 恢复用 pretrained_model/train_config.json |
| logging.every_steps | 100 | 聚合多少个更新后记录一次，1 为逐步记录 |
| checkpoint.every_steps | 10000 | 保存间隔；结束时另保存最后一步 |
| policy.chunk_size / n_action_steps | 50 / 50 | 原版 LeRobot 策略的预测块长度和内部执行块长度。真机脚本可另设重规划前缀 |
| policy.optimizer_lr / optimizer_lr_backbone | 1e-5 / 1e-5 | ACT 与视觉骨干学习率 |
| policy.kl_weight | 10 | VAE 的 KL 项权重 |
| plot.enabled / formats | true / [png,pdf] | 自动出图开关与文件格式（亦支持 svg） |
| plot.dpi / smoothing_window | 160 / 20 | 位图分辨率与平滑记录条数 |
| monitor.interval_seconds | 2 | 硬件采样间隔 |
| monitor.temperature_limit_c | 90 | 连续高温保护阈值 |
| monitor.min_host_free_mib | 750 | 连续主机低内存保护阈值 |
| evaluation.enabled | true | all 流程结束后是否做离线测试 |
| evaluation.samples_per_episode / all_frames | 64 / false | 均匀测试采样或全部测试帧 |
| evaluation.batch_size / num_workers | 8 / 2 | 评估批量和读取进程数 |
| benchmark.enabled | false | all 流程是否先执行 batch 基准 |
| benchmark.headroom_gib | 2 | 自动 batch 推荐要求的整卡显存余量 |

`training.batch_size: auto` 需要与当前数据、模型设置相匹配的成功基准报告。模型、分辨率或相机数发生变化时需要重新测速，并使用新的 `benchmark.report_dir`。

## 日志语义

`loss.csv` 和 `loss.jsonl` 从官方 `MetricsTracker` 的原始浮点数据读取，不经过控制台三位小数格式。每行的 `interval_steps` 是实际聚合更新数，`elapsed_seconds` 是本次进程内的相对时间。恢复训练会创建新的报告目录，`step` 保留全局优化步数。

`weighted_kl_loss = loss - l1_loss`，等同于当前 KL 权重乘原始 `kld_loss`，可能有小量浮点误差。`epoch` 沿用 LeRobot 固定 batch 的近似计数，末尾小批次会使其与精确遍历数略有偏差。

未记录的分量不会由历史日志凭空补全。绘图中的平滑线仅用于阅读趋势；训练目标的窗口均值不等于独立测试的推理 L1。

## 可复现记录

每次运行保存 `resolved_config.yaml`，并保留官方 checkpoint 中的 `train_config.json`、优化器状态及训练步数。归一化统计量与划分清单有 SHA256 校验。数据集内容、相机/关节映射和机器人控制语义仍由数据提供者负责。

## 常见问题

- **CUDA unavailable**：检查 NVIDIA 驱动、WSL GPU 映射及 PyTorch `+cu126` 构建；启动器不自动切换 CPU。
- **TorchCodec/FFmpeg 加载失败**：安装发行版 FFmpeg 及共享库；只有一个可执行文件不够。运行 `scripts/check_environment.py` 查看具体加载错误。
- **输出目录已存在**：设置新的 run_name，或者指定 resume_config；不覆盖旧模型。
- **绘图失败但 checkpoint 存在**：先检查本次报告目录的 plot.log，修复依赖后单独运行 `./run.sh plot --log-dir ...`。监控报告会区分训练状态和出图状态。
- **修改了划分比例或随机种子**：选择新的数据输出目录与 split_file；训练与测试轨迹不应跨实验混淆。
- **笔记本吞吐波动**：同时检查驱动报告的功率上限、温度与显存，而非只看 GPU 利用率。
