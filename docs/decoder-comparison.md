# 两层和五层解码器对照

正常运行使用五层网络，几何和颜色网络均在第三层后拼接位置编码。保留 16 级 HashGrid、原来的几何冻结设置和 CUDA 算子。对照脚本 run_replay.cmd 与 run_reference.cmd 固定用两层，确保可以和原始对照代码共用权重。

在项目根目录依次运行以下命令。

~~~powershell
.\run_windows.cmd configs/experiments/room0_5block.yaml --frames 26 --no-refine --no-mesh
.\run_windows.cmd configs/experiments/room0_2block.yaml --frames 26 --no-refine --no-mesh
~~~

实验从头训练，首帧 1500 步，其余 21 次建图各 150 步。正常配置仍按新增点数调整训练步数。两组均使用 1219 作为随机种子。重渲染评估第 0、5、10、15、20、25 帧。短序列不能替代全场景轨迹与网格评价。

运行 tests/decoder_layout.py 可验证两种架构。需要测试历史检查点时，在命令行追加可信的本地 .tar 路径。重新从检查点渲染网格时会根据权重形状推断层数和跳连位置。
