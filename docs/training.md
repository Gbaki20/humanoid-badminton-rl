# 训练代码导读

这里保留了六次实验的训练实现。它们分别依赖当时的策略、观测维度和优化器状态，编号之间还穿插了其他实验。请按各自的起点阅读，不能把这六条命令依次运行来复现从零训练的全过程。

## 课程提交

| 用途 | 入口 | 训练起点与选模 | 关注点 |
| --- | --- | --- | --- |
| 对战 8330 | [接球训练](../training/course_8330/train_receive20.py) | 7830 → 8330 | [奖励参数](../configs/course_8330/reward-config.json)、[无对手拦截时的落点预测](../training/course_8330/mixed_receive_rewards.py) |
| 合作 1003 | [同策略双人训练](../training/course_1003/train_cooperative_rally.py) | 12650 起，取 14080 | [双方共享奖励](../configs/course_1003.json)，既要求过网，也鼓励把球送进对方可接的区域 |

1003 是提交包的标识。该实验原定追加 2000 轮，实际选用了第 1430 次更新的权重。启动器把目标设到选模点。两个提交版本都用 123 维观测和 23 维输出。课程包里的 TorchScript 推理文件不能替代恢复 PPO 用的训练存档。

## 结课后继续探索

| 阶段 | 快照 | 观测维度 | 重点阅读 |
| --- | --- | ---: | --- |
| 无球移动 | 7675 → 8925 | 225 | [站位误差、步长、打滑与时限](../training/locomotion/train_wholebody_move.py) · [配置](../configs/locomotion.json) |
| 单拍实球 | 13975 起，计划 400 轮 | 241 | [来球与出球](../training/striking/real_feed.py) · [右臂模板和奖励](../training/striking/train_wholebody_move.py) |
| 移动与五拍混训 | 24643 → 25643 | 245 | [移动专项](../training/multi_shot/drill.py) · [难度调整](../training/multi_shot/curriculum.py) · [换球](../training/multi_shot/rally.py) · [配置](../configs/multi_shot.json) |
| 首页双人对打 | 24893 起，单独编号 0 → 100 | 245 | [双人环境与共享回报](../training/self_play/train.py) · [配置](../configs/self_play.json) · [逐局评估](../evaluation/self_play.py) |

我从混训中间的 24893 分出了双人实验。五拍训练里，程序在一拍结束后生成下一球。双人实验中，双方从发球开始使用同一个球，按物理碰撞得到下一拍。训练用 1024 个场地，固定评估用 64 个场地，分别对应 2048 和 128 个球员视角。评估看的是每个场地的第一局。首页展示了其中最长的一局。

## 选择训练存档

下表的两个编号分别对应 `checkpoints/model_<编号>.pt`。存档含策略、价值网络、观测归一化参数、优化器状态和迭代号。横向读每一行，选择同一阶段的存档。尤其要注意 1003 是课程提交名，100 是另一条实验线的更新次数。

| 启动子命令 | 起点 | 结果 | 观测 → 动作 |
| --- | ---: | ---: | ---: |
| course_8330 | 7830 | 8330 | 123 → 23 |
| course_1003 | 12650 | 14080 | 123 → 23 |
| locomotion | 7675 | 8925 | 225 → 23 |
| striking | 13975 | 14375 | 241 → 23 |
| multi_shot | 24643 | 25643 | 245 → 23 |
| self_play | 24893 | 100 | 245 → 23 |

安装 PyTorch 后可以执行 `python tools/check_weights.py`。它核对 [SHA-256 清单](../checkpoints/manifest.json)，再用两组合成观测在 CPU 上检查网络能否输出 23 个有限值。这个检查不模拟机器人动作。

## 本地使用

先准备兼容的 Linux、NVIDIA GPU、Isaac Sim / Isaac Lab、PyTorch、TensorDict、RSL-RL、NumPy 和 TensorBoard 环境，以及 [BadmintonLab-Game](https://github.com/ailab-pku/BadmintonLab-Game) 的比赛版本。实验依赖其中的双人环境和比赛规则，使用时指定含 `source/badmintonlab_game` 的根目录。只加载可信的 PPO 存档，部分训练入口会反序列化完整优化器状态。

只检查代码和启动命令时，用 Python 3.10 或更高版本即可，无需 GPU。

```bash
python tools/check_sources.py
python tools/check_results.py
python tools/run_stage.py multi_shot --game ../BadmintonLab-Game \
  --checkpoint checkpoints/model_24643.pt --out runs/mixed --dry-run
```

去掉 `--dry-run` 才会启动仿真。每次使用全新的输出目录。要跳过训练，直接运行下面第二条命令。评估使用 24893 初始化基座，加载 100 作为对打策略。若自行续训，请把第二条命令中的 `checkpoints/model_100.pt` 换成 `runs/demo/ppo/model_100.pt`。

```bash
python tools/run_stage.py self_play --game ../BadmintonLab-Game \
  --checkpoint checkpoints/model_24893.pt --out runs/demo
python tools/run_stage.py self_play --game ../BadmintonLab-Game \
  --checkpoint checkpoints/model_24893.pt --evaluate checkpoints/model_100.pt \
  --out runs/eval100
tensorboard --logdir runs
```

打开 `runs/eval100/eval_100.json`，在 `rows` 中依次读取触球数、过网数、控制步数和倒地标志。原始 64 局中有 1 局零触球、56 局一拍、6 局两拍、1 局九拍。可与 [逐局数据](../results/self-play.csv) 的 update=100 对照。该入口只生成评估记录，不录制视频。存档不含整个仿真器的瞬时状态，复跑建议比较分布。

其他阶段替换子命令和起点即可。运行 `course_8330` 还要加上 `--reference` 指向 [BadmintonLab-Motion](https://github.com/ailab-pku/BadmintonLab-Motion) 的 `Mid_receive_success_002_FINAL.npz`。训练器使用单张可见显卡，可在启动前设置 `CUDA_VISIBLE_DEVICES`。

## 文件与复现边界

- [阶段表](../configs/stages.json) 给出起点和默认运行规模。自对弈的并行数和种子直接定义在训练入口。其余 JSON 是运行时配置记录，已经去掉机器路径。自对弈适配器会读取多拍配置中的几何参数和 PPO 配置，1003 会读取 8330 的基础奖励。
- [共用代码](../training/common/) 只合并相同实现。各阶段保留同名但不同版本的模块，统一启动器会优先加载对应阶段。历史脚本中还保留部分未启用的诊断和导出分支，这些私有辅助脚本没有一起打包。
- [参考数据](../configs/poses/) 含待机姿态、低姿态及两段处理过的右臂模板。单拍的 `feeds.npz`、多拍的 `paired.npz` 和 `fast.npy` 是数值来球样本。使用 `numpy.load(..., allow_pickle=False)` 查看。双人自对弈不再从这些文件喂球。
- [观测与奖励](design.md) 解释各版本的区别。固定来球统计来自独立评估，表格复算只读取已保存的数据，不会重新运行物理仿真。这里没有提供每一次课程切换、完整环境镜像或从随机初始化到最终权重的一键流程。
