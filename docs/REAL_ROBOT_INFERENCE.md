# RealMan + RealSense 实时推理

`scripts/infer_robot.py` 通过 D435 获取 RGB 帧、读取机械臂关节/夹爪状态、调用 ACT checkpoint 的前处理器和后处理器，并支持把 6 个关节动作及 1 个夹爪动作发给 RML63。

## 原版单相机 ACT 预览

脚本默认只推理和记录动作，不发送机械臂或夹爪命令。它仍会连接机械臂并读取当前关节角度。默认路径对应使用当前预设训练生成的 50 步 checkpoint。模型准备好后运行：

```bash
./run.sh infer act
```

默认 checkpoint 为 `runs/act_50k_h50/checkpoints/last/pretrained_model`，机械臂地址为 `192.168.1.18:8080`，D435 序列号为 `048522075838`，图像尺寸和帧率为 `640×480 @ 30 FPS`。可用 `--checkpoint`、`--robot-ip`、`--robot-port`、`--camera-serial` 覆盖。

动作和状态日志写入 `reports/robot_inference_<UTC时间>/actions.csv`。

## M0–M3 双相机预览

在所选模型的 `robot_inference` 中填写两路相机序列号、机械臂地址和检查点。检查点的上一级需要有训练生成的 `study_state.json`。模型名可写在 `infer` 后，省略时使用 M3。模型 YAML 中的检查点决定加载哪次训练的策略。

```bash
./run.sh infer m3
```

临时修改可追加 `--fixed-camera-serial`、`--checkpoint` 或 `--refinement-steps`。

腕部输出 RGB 与 Z16，固定相机输出 RGB，均使用 640×480 @ 30 FPS。两路相机使用可比较的主机时间戳，固定 RGB 匹配容差为 20 ms，腕部 RGB 与深度容差为 1 ms。观测窗口截止于腕部时间戳后 75 ms。M1/M3 用转换数据时相同的算法把 Z16 配准到腕部 RGB，再转成米。四组的状态第七维都读取 SDK 原始 `actpos`。物理时钟偏差和丢帧行为须在实际相机上测量。

真机推理默认使用 CUDA。用默认 GPU preset 训练的检查点在支持 BF16 的 GPU 上使用 BF16 自动混合精度。运行时打印实际设备和精度。相机读帧和深度配准在主机处理，模型推理在 GPU 上完成。CUDA 不可见时入口报错。

用当前预设训练的检查点每次预测 50 步，历史检查点按自身记录的长度加载。四组使用固定前缀重规划，默认长度取检查点的 `n_action_steps`，冒烟配置为 4 步。腕部帧跳过时重新预测。M2/M3 可用 `--refinement-steps 0` 对照同权重的零修正输出。可用 `--device cpu` 预览。日志中的 `decision_lag_ms` 记录动作相对 75 ms 决策时刻的延迟。执行路径在移动到初始姿态前先检查双相机、机器人状态和模型输出。若观测读完时已过决策时刻、动作延迟超过一个帧周期，或整个循环超过时间上限，则终止执行。

默认 `hold` 模式只读取原始反馈，运行中保持夹爪。使用 `--gripper-mode policy` 时，第七维按 SDK 位置 1–1000 处理，发送仍需经过连续帧确认。原版的 0/1/2 映射适用于单相机旧检查点。只有按 `observation-ready-v1` 数据训练的 study 检查点允许进入执行路径。此入口已验证检查点加载和模拟观测，实机模式须完成相机时钟和控制延迟联调。

## M8 双相机预览

填写对应 M8 YAML 里的两路相机序列号、机器人地址和已完成的联合训练 checkpoint 路径。用 `m8` 选择双 RGB＋腕部深度，或用 `m8_rgb2.yaml` 选择双 RGB。

```bash
./run.sh infer m8
./run.sh infer m8 --config configs/act_study/m8_rgb2.yaml
./run.sh infer m8 --config configs/act_study/m8_full.yaml
```

两种模式都同步固定相机和腕部相机。`rgb2` 只打开彩色流，`rgb2d` 同时打开腕部深度流并使用同一套深度配准。M8 在策略内缩放 RGB，保持训练和真机使用相同的 patch 网格。默认前缀为 4 步、流匹配修正 2 次。可用 `--refinement-steps 0` 查看同一 checkpoint 的 ACT 提议。

两档 DINOv3 输入分别为 `384×512` 和 `480×640`，均使用同分辨率训练得到的检查点。比较分辨率时沿用默认的 4 步前缀。另测 10 步可加 `--replan-action-steps 10`，单次重规划仍受帧时限约束。对应训练入口见 [M8 配置](CONFIGURATION.md#m8-训练和回放)。

## 执行模式

确认预览输出和机械臂状态后才添加 `--execute`。夹爪模式默认是 `hold`，即不跟随模型夹爪动作；执行模式启动后先读取机械臂关节限位，使用 `rm_movej` 以默认 10% 规划速度移动到 `[99, 8, -153, 3, 58, 0]` 度，随后用夹爪位置 1 闭合夹爪；程序等待输入 `OK`（大小写不敏感）后才开始推理。可通过 `--initial-speed` 调整初始移动速度百分比。

输入 `OK` 后，执行模式会用一帧做策略预热，并丢弃预热动作。原版默认 `replan` 每次预测依次消费 10 步后再规划，可用 `--replan-action-steps` 修改。`chunk` 每次消费整个块，`temporal` 每个周期都重新预测并融合历史预测，`hybrid` 按时间切换前缀长度。时间集成系数可用 `--temporal-ensemble-coeff` 调节，默认 0.01。关节使用低跟随透传。发送前把目标限制在实测角度附近，默认单步最大偏差为 1°，同时遵守机械臂报告的关节限位。循环超过默认 100 ms 时会退出，异常退出和 Ctrl+C 会尝试慢停再断开 SDK。

示例：

```bash
# 每次预测执行10步后重新推理（默认）
./run.sh infer act --execute --inference-mode replan

# 自定义为每次执行10步后重新推理
./run.sh infer act --execute --inference-mode replan --replan-action-steps 10

# 预测一个动作块，逐步执行完后再推理
./run.sh infer act --execute --inference-mode chunk

# 每个控制周期重推理，并融合重叠动作块
./run.sh infer act --execute --inference-mode temporal

# 前5秒每20步推理，之后每3步推理
./run.sh infer act --execute --inference-mode hybrid
```

原版单相机数据的最后一维 `gripper_raw` 是离散值 0、1、2。原版 `hold` 模式用常闭标签 1 构造模型状态，夹爪只在启动时闭合一次。原版 `policy` 模式要求显式把 0、1、2 映射到 RML 夹爪位置（范围 1 到 1000）。标签 1 对应该任务的闭合状态，0 和 2 的开口位置需要按任务和采集定义标定。

```bash
./run.sh infer act --execute \
  --gripper-mode policy \
  --gripper-position-map '0=<类别0的标定位置>,1=<闭合位置>,2=<类别2的标定位置>'
```

`policy` 执行模式会读取实际夹爪开口度，将其转换成模型使用的最近类别；模型类别连续稳定若干帧后才发送夹爪位置命令。默认需要连续 3 帧一致，可用 `--gripper-confirm-frames` 调整。

`rm_movej_canfd` 直接透传角度，官方文档强调需要平稳、稳定的通信周期；脚本默认使用 30 FPS 和低跟随，不开启高跟随。启动真实执行前应先在预览模式确认模型输出和工作空间无误。

## 真机首测安全步骤

1. 确认机械臂周围、门/工件运动路径和相机视野内没有人或障碍物；确认急停可立即触达，并由熟悉机械臂的人在旁监护。`rm_movej` 到初始姿态会走规划路径，关节限位检查不能判断路径碰撞。
2. 先运行默认预览模式，检查日志里的当前关节角和模型预测是否合理。预览模式不发运动命令。
3. 首次执行时使用低速、短时验证，手放在急停附近。程序启动后会先移动到初始姿态并闭合夹爪，然后等待 `OK`；输入前再次确认运动区域安全。可用 `--initial-speed 5` 将初始规划速度降至 5%。
4. 推理中如发生卡顿、通信异常或动作异常，按实体急停；Ctrl+C/API 慢停是附加措施，通信中断或进程卡死时不能代替实体急停。

本检查仅覆盖脚本静态保护逻辑，不能证明示教路径、夹具/门体碰撞风险或真实机械臂的安全等级。未连接或驱动机械臂进行验证。
