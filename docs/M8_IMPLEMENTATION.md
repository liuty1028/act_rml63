# RML63 M8 修改说明

M8 是与 M0–M3 并列的 ACT 模型。它用 DINOv3 提取双视角图像特征，在动作解码器中加入多尺度交叉注意力和稀疏 MoE，再用流匹配修正关节动作。M8 有双 RGB 和双 RGB 加腕部深度两版，两版共用模型代码，各自训练和保存 checkpoint。

DINOv3 每层的张量变化、腕部深度融合和 ACT token 形状见 [M8 数据流](M8_DATA_FLOW.md)。

## 1. 两种观测模式

| 模式 | 观测输入 | 参数文件 |
| --- | --- | --- |
| `rgb2` | 固定 RGB、腕部 RGB、RML63 关节和夹爪状态 | [m8_rgb2.yaml](../configs/act_study/m8_rgb2.yaml) |
| `rgb2d` | 两路 RGB、配准后的腕部深度、RML63 关节和夹爪状态 | [m8.yaml](../configs/act_study/m8.yaml) |

两份配置默认指向同一份预处理好的 LeRobot v3 `rgb2d` 数据集。训练和回放按 `input_mode` 选择送进策略的字段，因此两组可以共用帧、动作标签和训练划分。真机采集对应两种模式，`rgb2` 开启两路彩色流，`rgb2d` 再开启腕部深度流并用同一套配准流程将深度对齐到腕部 RGB。

## 2. 视觉网络和深度融合

- 加入共享的 **DINOv3 ViT-S/16**，替换 M8 的 ResNet-18 视觉骨干。默认冻结骨干，从本地官方权重初始化。两路 RGB 的默认网络输入为宽 512、高 384，每路生成 `24×32` 个空间 patch token。原分辨率预设使用 `480×640`，每路生成 `30×40` 个空间 patch token。两种网格都投影到 ACT 的特征维度。初始权重的 SHA-256 写入训练记录，骨干参数随 checkpoint 保存。
- `rgb2d` 在配准后的腕部深度原图上，按 RGB patch 的位置取对应区域。使用距离范围与有效性掩码排除不可用像素，计算有效深度中位数、第 25 百分位和有效像素比例。三个统计量经小 MLP 生成深度向量，按有效像素比例缩放后加到同位置的腕部 RGB token。空 patch 的深度增量为零。
- 深度融合沿用腕部 RGB 的 patch 网格。两种模式的观测 token 数量一致，`rgb2d` 的腕部 token 额外携带局部深度信息。固定视角负责提供整场景信息。

## 3. ACT 动作解码器

- **多尺度交叉注意力**。从同一次 DINOv3 前向得到腕部细粒度特征。默认将这组特征按步长 2 池化，把粗粒度腕部 token 和固定视角 token 送入 ACT 编码器。动作查询先读取编码器输出，再通过增加的一路交叉注意力读取细粒度腕部 token。
- DINOv3 版 M8 的 ACT 主编码器使用 PyTorch SDPA，只读取注意力输出。原分辨率的 1,502 个输入 token 因此可以减少训练时的注意力显存占用，参数和检查点结构保持一致。
- **稀疏 MoE 前馈网络**。交叉注意力处理后的动作 token 进入门控网络。默认从 4 个 FFN 专家中选 2 个，并按路由权重合并输出。训练加入专家负载均衡项，动作窗口中的填充步由掩码排除。
- YAML 中的 `use_multiscale` 和 `use_moe` 可以分别控制两个模块，支持单独比较各自对开门任务的影响。

## 4. 流匹配、训练和推理

M8 从自己的 ACT 基础模型开始，在同一次运行中依次训练三个阶段。

| 阶段 | 改动 |
| --- | --- |
| `base` | 用示教动作训练 M8 的 ACT 动作提议，CVAE 提供训练时的潜变量。 |
| `warmup` | 冻结 ACT，训练流匹配修正器，使其从 ACT 提议向示教关节动作学习修正。 |
| `joint` | 联合优化 ACT 和修正器，使用热身阶段记录的损失尺度。 |

推理时用零潜变量生成 ACT 提议，再用流匹配修正六轴关节目标。夹爪目标由 ACT 输出。默认预测 **50 步**，动作块形状为 `[B, 50, 7]`，默认执行前 **4 步**后重规划，修正器默认执行 **2 次 Euler 更新**。推理入口校验 checkpoint 声明的动作块长度和输入模式。训练 100 步版本时，可在 YAML 改 `chunk_size` 并复用同一份逐帧数据。

## 5. 文件和入口改动

| 文件 | 修改内容 |
| --- | --- |
| [m8_dinov3.py](../scripts/m8_dinov3.py) | 新增 ViT-S/16 patch 编码器、二维 RoPE 和官方权重加载。 |
| [act_m8_model.py](../scripts/act_m8_model.py) | 注册 M8 配置和策略，加入深度 patch 融合、多尺度解码器和稀疏 MoE。 |
| [act_study.py](../scripts/act_study.py) 和 [act_study_model.py](../scripts/act_study_model.py) | 将 M8 接入共享数据读取、三阶段训练、续训、流匹配和离线回放。 |
| [project_config.py](../scripts/project_config.py)、[act_cli.py](../scripts/act_cli.py) 和 [run.sh](../run.sh) | 新增 `m8` 模型选择、YAML 模式继承和命令分发。 |
| [infer_robot.py](../scripts/infer_robot.py) | 加入 M8 checkpoint 加载、两种相机采集路径和动作块形状校验。 |
| [test_act_m8.py](../tests/test_act_m8.py) | 加入对 50 步默认值、深度掩码、训练阶段梯度和双 RGB 相机采集的回归用例。 |

运行入口为 `./run.sh train m8`、`./run.sh replay m8` 和 `./run.sh infer m8`。双 RGB 版在对应命令后加 `--config configs/act_study/m8_rgb2.yaml`。权重位置、训练参数和相机配置见 [M8 配置说明](CONFIGURATION.md#m8-训练和回放) 和 [真机推理说明](REAL_ROBOT_INFERENCE.md#m8-双相机预览)。
