# DJI FPV 单机飞行

在 Isaac Lab 中训练一架无人机从 1 m 高度飞向同高度的目标，减速并悬停。每个并行场景只包含一架飞行器。`--num-envs 512` 表示并行采集 512 份单机经验。没有夹爪、易拉罐或抓取任务依赖。

**建议先看 [Waypoint 回放](videos/waypoint_recommended.mp4)**，再看 [Bodyrate 回放](videos/bodyrate_recommended.mp4)。两者使用同一个目标 (3, 1.5, 1) m。绿色方块标出空间目标，地面的环表示半径 0.5 m 的水平投影。策略使用状态向量，视频来自 Isaac Sim 渲染。

[实验与抓取回归报告](results/REPORT.md)记录了训练轮数、评估标准、逐回合对比和已知局限。

## 从这里运行

本机工程目录为 `/mnt/data/lzf/drone_flight`。`run.sh` 自动切换到这里并使用 `../virtualenvs/env_drone_flight/bin/python`，无需激活或更改抓取环境。相对路径按本目录解析。`--out` 必须是新目录，以下示例使用时间戳以保留旧结果。

```bash
cd /mnt/data/lzf/drone_flight
bash run.sh --help
run="results/local_$(date +%Y%m%d_%H%M%S)"
bash run.sh waypoint evaluate --checkpoint results/tune_w/initial.zip --num-envs 512 --seed 97531 --out "$run/eval_w"
bash run.sh bodyrate evaluate --checkpoint results/tune_b/initial.zip --num-envs 512 --seed 97531 --out "$run/eval_b"
bash run.sh waypoint video --checkpoint results/tune_w/initial.zip --target 3 1.5 --out "$run/video_w"
bash run.sh bodyrate video --checkpoint results/tune_b/initial.zip --target 3 1.5 --out "$run/video_b"
```

评估生成 `evaluation.json` 和 `cases.npz`。其中 `xy` 是每个场景相对于原点的目标，`trace[T,N,7]` 依次保存三维位置误差、世界系线速度和终止或超时标记。`valid` 从第一次重置开始一直为假，`stable` 表示通过最后一秒的悬停判据，`first` 为首次到达时间。录像生成 `flight.mp4`、`trajectory.csv` 和 `video.json`。

## 如何训练

本次使用 Stable-Baselines3 的 PPO。下列两条命令各自新建一个网络，先用 2400 批合成控制示范拟合策略，再用 512 个 Isaac Lab 场景做 6 轮 PPO。建议在共享机器上顺序运行。

```bash
cd /mnt/data/lzf/drone_flight
run="results/train_$(date +%Y%m%d_%H%M%S)"
bash run.sh bodyrate train --num-envs 512 --seed 2026 --warmup 2400 --iterations 6 --lr 0.000006 --out "$run/bodyrate"
bash run.sh waypoint train --num-envs 512 --seed 2026 --warmup 2400 --iterations 6 --lr 0.000006 --out "$run/waypoint"
```

- `initial.zip` 保存 PPO 开始前的网络。设置了 `--warmup 2400` 时，它已学习控制示范。省略 `--warmup` 时它是随机初始网络。
- `final.zip` 保存 PPO 更新后的网络。`config.json`、`training.json`、`progress.jsonl` 分别记录命令选项、实际训练配置与参数变化、每轮采样数据。
- `--iterations` 计的是完整 rollout 和更新次数。每轮样本数为 `num_envs × rollout`。Bodyrate 默认采 100 步，Waypoint 默认采 20 步，每轮均覆盖 2 秒仿真。
- `--checkpoint` 可从同一任务的 SB3 压缩包续训，保留网络和优化器参数。新实验从新场景起步，重新计步。续训时省略 `--warmup` 和 `--std`。抓取的 RSL-RL 权重不能用于这两个飞行策略。

只验证随机初始化的 PPO 流程，或检查跨超时的续训，可运行以下命令。六轮随机初始化小试没有学会稳定飞行。

```bash
cd /mnt/data/lzf/drone_flight
run="results/check_$(date +%Y%m%d_%H%M%S)"
bash run.sh bodyrate train --num-envs 128 --iterations 6 --goal-range 1.5 --std 0.2 --lr 0.0003 --out "$run/pilot_b"
bash run.sh waypoint train --num-envs 128 --iterations 6 --goal-range 1.5 --std 0.08 --lr 0.0003 --out "$run/pilot_w"
bash run.sh waypoint train --checkpoint results/tune_w/final.zip --num-envs 16 --iterations 16 --seed 2026 --lr 0.000006 --out "$run/resume_w"
```

## 两个环境的区别

| 项目 | Bodyrate | Waypoint |
|---|---|---|
| Gymnasium ID | `FAST-Quadcopter-Bodyrate` | `FAST-Quadcopter-Waypoint` |
| 策略频率 | 50 Hz | 10 Hz |
| 动作 | 4 维，总推力和机体系三轴角速度 | 9 维，世界系末端相对位移、速度和加速度 |
| 动作缩放 | 推力 0 至 2 倍重力，角速度每轴 ±1 rad/s | 每轴分别为 ±1 m、±3 m/s、±10 m/s² |
| 底层控制 | 角速度误差转换为力矩 | 每 0.1 s 重规划一条 0.5 s 的单段最小加加速度轨迹，跟踪位置与姿态 |
| 适用方向 | 学习推力与姿态调节 | 学习目标点引导与局部轨迹 |

两个环境都使用 200 Hz 物理仿真和 100 Hz 低层控制。16 维观测按顺序是世界系目标减当前位置 (3)、WXYZ 四元数 (4)、机体系重力方向 (3)、世界系线速度 (3) 和角速度 (3)。动作裁剪到 [-1, 1]。训练默认每约 10 s 更换目标，回合上限约 30 s。目标横纵坐标在场景原点两侧各 10 m 内独立采样。主要奖励来自接近目标和保持在目标半径内。超出 0.5–2 m 高度或倾斜超过 60° 会触发重置。

## 代码与来源

- `flight.py` 负责先启动 AppLauncher，随后注册环境并运行物理检查、训练、评估或录制。`run.sh` 采用无窗口模式，仅指定 GPU 0，检测到该卡有计算进程时退出。PPO 网络在 CPU，物理仿真在 GPU。普通训练、评估关闭相机和 ROS。
- `envs/quadcopter.py` 指向本项目内的 USD。`envs/quadcopter_bodyrate_env.py` 和 `envs/quadcopter_waypoint_env.py` 实现任务。`envs/observations.py` 负责统一状态顺序。`utils/controller.py` 与 `utils/minco.py` 负责控制和轨迹。
- `reinforcement_learning/sb3/initialization.py` 生成合成示范。`train.py` 定义实际使用的 PPO 参数。`wrapper.py` 将自动重置前的末帧提供给 PPO。`verification.py` 与 `record.py` 负责评估与录像。
- 上游是 [Wyz000/swarm_rl 固定版本](https://github.com/Wyz000/swarm_rl/tree/b6ffb159cbf0a6ca33f365fbacbad1165e4e1797)，[DJI FPV USD](https://github.com/Wyz000/swarm_rl/blob/b6ffb159cbf0a6ca33f365fbacbad1165e4e1797/assets/dji_fpv/v1/dji_fpv.usd)、[控制器](https://github.com/Wyz000/swarm_rl/blob/b6ffb159cbf0a6ca33f365fbacbad1165e4e1797/utils/controller.py)与 [MINCO](https://github.com/Wyz000/swarm_rl/blob/b6ffb159cbf0a6ca33f365fbacbad1165e4e1797/utils/minco.py)有原始副本。`upstream/` 为该版本的稀疏检出。该版本根目录没有明确的许可证文件，本次仅本地实验，未推送或发布资产。
- `config/agents/` 保留上游配置参考。上游的 SB3、SKRL 脚本保存在 `upstream/reinforcement_learning/`。本次只验证了本项目的 SB3 入口，未按上游 YAML 跑一亿步，也未验证 SKRL。
- 本机使用 Python 3.10.12、Isaac Sim 4.5.0、Isaac Lab v2.1.0（`21f7136`）、PyTorch 2.5.1+cu118、SB3 2.8.0、Gymnasium 1.2.3。飞行虚拟环境复制了依赖文件，约占 18 GB，Isaac Lab 的可编辑安装仍指向工作站上同一份 SDK 源码。运行飞行任务无需导入 `visual_fm`，抓取对照脚本仅在 `results/` 下单独使用。

## 本机检查

```bash
cd /mnt/data/lzf/drone_flight
env CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD" ../virtualenvs/env_drone_flight/bin/python -B -m unittest discover -s tests -v
run="results/physics_$(date +%Y%m%d_%H%M%S)"
bash run.sh bodyrate physics --num-envs 4 --out "$run/bodyrate"
bash run.sh waypoint physics --num-envs 4 --out "$run/waypoint"
```

若需本机 ROS 2 Humble 调试发布，可以在启动命令前设置 `FLIGHT_ROS=1 ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=87`。请使用与其他任务分开的域。飞行代码没有实机接口，本实验未验证实机性能。
