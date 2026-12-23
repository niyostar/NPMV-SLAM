# npmvslam Windows 实验版

## 直接运行

本机已部署在 `E:\npmvslam`。双击 `run_replica.cmd` 运行 Replica room0 前 26 帧。它会保留 1,500 步首帧训练和后续自适应步数，关闭近邻缓存，跳过专门的末帧颜色细化和网格生成，计算轨迹和图像指标。

双击 `run_replica_full.cmd` 跑 room0 全部 2,000 帧，保留专门的颜色细化和 TSDF 网格生成，跳过整场景网格评分。双击 `run_replay.cmd` 可单独比较旧版和优化版的建图训练。无参数双击 `run_windows.cmd` 默认做 TUM 4 帧快速检查。

用 PowerShell 运行完整 room0 序列，保留末帧颜色细化、重渲染和网格生成。下面第一条实验命令跳过整场景的额外网格指标，去掉 `--no-mesh-eval` 可以开启。完整 2,000 帧和整场景网格指标尚未实测。按需运行其中一条，每次结果会自动分目录保存。

```powershell
Set-Location -LiteralPath 'E:\npmvslam'
.\run_windows.cmd configs/Replica/room0.yaml --no-mesh-eval
.\run_windows.cmd configs/Replica/room0.yaml --frames 26 --no-refine --no-mesh --neighbor-cache-mb 0
.\run_windows.cmd configs/Replica/room0.yaml --frames 26 --no-refine --no-mesh --neighbor-cache-mb 512
.\run_windows.cmd configs/Replica/room0.yaml --frames 26 --no-refine --mesh --no-mesh-eval --neighbor-cache-mb 0 --bf16-neighbors
```

- `--frames N` 从序列开头取 N 帧。省略后跑完整序列。`--no-refine` 跳过专门的末帧颜色细化，仍会对最后一帧做普通建图。
- `--no-mesh` 跳过 TSDF 和网格评估，保留 Replica 重渲染。`--no-metrics` 跳过 PSNR、MS-SSIM、LPIPS。`--render` 和 `--mesh` 可显式开启其他数据集的渲染或网格输出。
- `--neighbor-cache-mb` 是固定窗口查表的显存预算，单位 MiB，默认 0。预算充足且像素复用高时才建表。首批训练会与在线查询逐项核对。普通多帧窗口仍会实时查邻居，几何和颜色分支在同一次前向中共用结果。
- `--torch-features` 切换回 PyTorch 特征索引作为对照。默认用 `native\gather.dll` 合并局部和冻结特征的读取，反向传播只累加需要更新的非零梯度。该 CUDA 路径用于单精度 32 通道特征，其他布局自动回退。
- `--bf16-neighbors` 只在建图训练中给颜色邻居网络的线性层启用 BF16 自动混合精度。权重、距离、特征加权、跟踪和评估保持原精度。默认关闭。它可能改变优化轨迹和自适应步数。
- `--profile` 在训练步骤之间同步 GPU，按几何和颜色阶段报告取样与准备、渲染与损失、反向传播、Adam 时间。分析时开启，比较总耗时时关闭。
- `--input_folder` 可覆盖数据目录。`--output` 可覆盖结果根目录。样例 `.\run_windows.cmd configs/Replica/office0.yaml --frames 26 --no-refine --no-mesh`。

## 复现原训练循环对照

`run_reference.cmd` 跑 room0 前 26 帧，使用旧版建图循环。要测优化版的相同流程，请使用以下命令。两个实验均关闭额外的末帧颜色细化，开启图像指标、TSDF 网格生成，跳过整场景网格评分。

```powershell
.\run_windows.cmd configs/Replica/room0.yaml --frames 26 --no-refine --mesh --no-mesh-eval --neighbor-cache-mb 0
```

两边共用 Windows 单进程跟踪、CUDA 近邻查询和相同的数据读取、保存与离线评估。对照脚本加载备份中的旧建图方法、解码器和渲染器，在内存中适配查询入口、特征副本、动态半径位置和计时。这个对照仅衡量 Windows 环境下替换建图代码的效果。原生 Linux FAISS 和 Instant-NGP 未参与实测。

## 如何读结果

默认路径为 `output\Replica\room0\final\<时间戳>`。完整序列请为关键帧、检查点、临时深度图和渲染结果预留充足的磁盘空间。建议一次只启动一个实验。

| 文件 | 用途 |
|---|---|
| `run_config.json` | 命令参数和合并后的实际配置 |
| `mapping.jsonl` | 每次建图的帧号、窗口、步数、点数和分段时间 |
| `summary.json` | 设备、总耗时、训练步数、轨迹和重渲染指标 |
| `rendered_image`、`mesh`、`ckpts` | 渲染图、可选网格和模型检查点 |

`online_s` 包括跟踪、建图、在线可视化和在线保存，不含模型启动及后续离线评估。`map_s` 是各次 `optimize_map` 的累计耗时，含函数内的加点、选帧、准备、训练与可视化。`training_s` 只计训练循环。`build_s` 是近邻表构建耗时，已计入 `map_s`。`render_s` 是单独计时的离线渲染调用总耗时，不含指标计算和文件写入。早期测试没有记录这个字段。`peak_torch_MiB` 只反映 PyTorch 分配的显存峰值。

比较两次完成的实验时，用实际结果目录替换下面命令中的占位符。自适应步数不同时也要检查 `regular_step_ms`。不同跟踪轨迹影响后续加点数量和训练步数。

```powershell
& 'E:\.conda\envs\skysplat\python.exe' experiments/compare.py '基线结果目录' '优化结果目录'
& 'E:\.conda\envs\skysplat\python.exe' tests/verify_windows.py
```

`run_replay.cmd` 从 room0 的第 800 至 1000 帧每隔 20 帧取一帧，再加入第 1005 帧。用这 12 帧的 RGB-D 和真值位姿建固定点云，分别用 2、6、12 帧窗口跑 150 步，每档重复两次并交换新旧执行顺序。这里的 `original_loop`、`windows_loop`、`cuda_features` 分别表示原始循环、PyTorch 版批量训练、最终 CUDA 特征版。旧循环使用 `experiments\original` 的原始代码，把查询入口接到同一个 Windows CUDA 网格。两边都关闭近邻缓存，从相同权重和种子开始。仅计单次 `optimize_map`，跳过插点和自适应步数。这里没有重建前 1,005 帧的完整地图，也没有计入跟踪。结果保存在 `output\replay`。

## 运行环境与备份

- 本机使用 `E:\.conda\envs\skysplat\python.exe`、Python 3.10、PyTorch 2.4.0+cu121 和 RTX 4070。启动脚本只对当前进程设置路径。额外依赖、AlexNet 权重及 tiny-cuda-nn HashGrid 放在项目内的 `vendor`。压缩包不包含整个 Conda 环境、Replica、ScanNet 或已生成的实验输出。
- Replica 的 8 个配置指向 `H:\nerf\Replica`。ScanNet 的 `scene0000.yaml` 指向 `E:\ScanNet\scans\scene0000_00`。TUM freiburg1_desk 位于项目下的 `datasets`。
- Windows 版使用单进程单卡共享点云。`native\point_grid.dll` 在当前 CUDA 流按动态半径查最多 8 个近邻。这里和 Linux 的 FAISS IVF 实现可能选到不同邻居。tiny-cuda-nn 为本机编译的编码器版本，MLP 和优化器仍在 PyTorch 中。
- `native\rebuild.cmd` 供重新编译时使用，依赖本机 VS 2022 Build Tools、Conda 中的 CUDA 工具链及通过参数指定的 `tiny-cuda-nn` 源码。它会在临时目录构建，成功后替换 Windows 扩展。不同 GPU 或不同 Python/PyTorch ABI 需要重新核对二进制兼容性。本机正常运行无需重编。
