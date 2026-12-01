# 中文快速开始

modisp 提供 CPU 基础包和可选 CUDA 12 插件，支持固体 Rayleigh、表面水载
P–SV/Scholte 型根及 Love 多模态相速度。

## 安装

```sh
python -m pip install /path/to/modisp-0.6.0.dev4-<匹配标签>.whl
modisp doctor
```

CPU 使用不需要 CUDA。有 NVIDIA GPU 时，再安装版本完全一致的
`modisp_cuda12` wheel。离线安装：

```sh
python -m pip install --no-index --find-links /path/to/wheelhouse 'modisp[cuda12]==0.6.0.dev4'
```

从源码安装使用 `python -m pip install <CPU源码包.tar.gz>`，需要 C++17
编译器和 CMake；CUDA 源码构建另需 CUDA 12 工具链。详见[安装说明](INSTALL.md)。

## 统一的单模型与批量接口

`dispersion`、`dispersion_batch` 和 `Solver` 都返回完整的
`DispersionBatch`，单模型只是 `B=1` 的批量。

```python
import numpy as np
from modisp import dispersion

# 厚度 km、Vp/Vs km/s、密度 g/cm³；最后一行是半空间。
model = np.array([[0.3, 2.0, 0.8, 2.0], [0.0, 5.0, 2.8, 2.6]])
periods = np.logspace(-1, 1, 30)  # 秒，允许乱序和重复
result = dispersion(model, periods, nmodes=2, wave="rayleigh",
                    backend="cpu", threads=4)
rayleigh = result.phase_velocity[0, 0]
print(result.period, rayleigh)
print(result.status, result.trace_flags)
```

未检出的点保留 NaN 和 `NOT_FOUND`；数值未收敛或接受失败保留 NaN 和
`UNRESOLVED`/`REJECTED`，不再过滤周期或抛出单曲线专用异常。

从 0.1.0 迁移时，将 `pd(periods, mode=m)` 改为
`dispersion(model, periods, nmodes=m+1)`，将 `curve.velocity` 改为
`result.phase_velocity[0, m]`。

## 水层和混合模型

```python
water_model = np.vstack([[0.025, 1.5, 0.0, 1.02], model])
result = dispersion(water_model, periods, nmodes=3, backend="auto")
print(result.phase_velocity.shape)  # [1, 3, 30]
print(result.backend_used, result.status, result.trace_flags)
```

首层 `Vs=0` 表示声学流体，使用给定的水深、Vp 和密度。含水时 `rayleigh`
表示耦合 P–SV 根族，包括 Scholte 型低速根。无黏水层不改变 Love 相速度。
适用范围与不包含的功能见 [README](../README.md#scope-and-numerical-diagnostics)。

## 复用 Solver

```python
from modisp import Solver

with Solver(backend="auto", threads=8, chunk_size=100) as solver:
    batch = solver(thickness, vp, vs, rho, periods, nmodes=3, wave="rayleigh")
    print(batch.phase_velocity.shape)  # [模型数, 模态数, 周期数]
    print(solver.stats(), solver.last_result is batch)
```

模型参数为相同形状的 `[B,L]` 数组；层数不同可用 `to_batch` 插入零厚度
固体层。`auto` 在匹配插件及设备可用时用 CUDA，否则用 CPU 并记录原因。
显式 `cuda` 不可用时报错，数值失败不会切换后端。同一 Solver 不可并发调用；
`close()` 或 `with` 释放资源。

## 精度档位

默认算术精度为 FP64。`balanced` 和 `fast` 使用局部自适应采样，
分别允许在不一致区间宽度达到近根尺度的 0.5 倍和 1 倍时停止细分，
因此近根簇可能发生遗漏或近似。

```python
with Solver(backend="auto", accuracy="balanced", close_root_rtol=0.005) as solver:
    result = solver(thickness, vp, vs, rho, periods, nmodes=5)
    approximate = result.approximate_search    # 所有近似搜索结果均明确标记
    uncertain_rank = result.mode_index_uncertain
    close = result.close_root_mask             # 已恢复根中的相邻近根
```

`close_root_rtol=0.005` 表示 0.5%，可配置。`high` 逐根搜索，不按此阈值合并。
默认 `search_strategy="shape_adaptive"`，用局部五点积分一致性决定细分。
`secular=None` 按实际后端选择：CUDA 默认 `fast`，CPU 默认 `dunkin`；
`backend="auto"` 回退 CPU 时也采用 `dunkin`。legacy `uniform` 默认仍用 `dunkin`。
显式 `secular="fast"` 或 `"dunkin"` 可覆盖自适应求解器的默认选择。固定节点 CPU 测量约 1.03–1.19× 函数加速、1.07–1.10×
求解器加速，A800 1,024 模型约 1.33×，详见 [0.3.2 说明](SECULAR_FAST_0_3_2.md)。
`sampling_rtol` 三档默认 `1e-3`／`1e-2`／`5e-2`，与速度精化容差和近根尺度分别管理。
需要复现 0.3.0 时显式选择 `search_strategy="qe_adaptive"`。
实现、独立验证和性能测量见 [0.3.1 形状自适应说明](SHAPE_ADAPTIVE_0_3_1.md) 和 [0.3.2 快速频散函数说明](SECULAR_FAST_0_3_2.md)。
近似档的 `mode` 是恢复根的排序编号；遗漏近根簇后可能错位。`close_root_mask=False`
不能证明没有漏掉近根。默认根精修容差为 high `1e-6`、balanced `1e-5`、fast `1e-4`；
显式 `c_tol_rel` 仍优先。`search_level=8/9/10` 分别表示 high/balanced/fast 形状搜索；6/7 为旧路径的观测网格。
详见[性能与精度报告](PERFORMANCE.md)。

自适应搜索默认使用 `accuracy="auto"`，也可在命令行显式传入 `--accuracy auto`。
五点采样同号、归一化振幅单调且绝对值均大于 0.125、区间上界低于半空间横波速度的
99% 时，可将形状一致性容差从 `1e-2` 放宽到 `5e-2`。相速度根的默认精修容差为
`1e-5`；显式 `sampling_rtol` 可固定所有区间的采样容差。用形状为 `[B,T]` 的
`result.auto_relaxed` 查看哪些模型和周期保留了放宽采样的结果。
自动档独立复核搜索未收敛、括根未解或根族冲突的轨迹，包含单周期和端点。
可在 `continuity_flags` 中按 `ContinuityFlag.SEARCH` 检索这些轨迹。

### CUDA 单精度

用 `Solver(backend="cuda", precision="float32")` 启用单精度自适应求解。
相速度输出为 `float32`。在 `high` 中，符号有歧义的少量轨迹可用
FP64 复核，`TRACE_FP64_REPAIR` 和 `stats()["fp64_repair_traces"]` 记录
复核情况。精度选项与 `auto`、`high`、`balanced`、`fast` 预设分别设置。

## 群速度与跨频率预测

```python
with Solver(backend="cuda", group_velocity=True, group_rtol=1e-3,
            frequency_strategy="anchor_continuation", anchor_stride=4) as solver:
    result = solver(*model.T, periods, nmodes=3)
    group = result.group_velocity          # 始终 FP64，[B,K,T]
    valid = result.group_velocity_valid    # 有限且群速度 flags 为零
    print(result.frequency_strategy_used, result.frequency_strategy_reason)
```

自适应独立搜索会复用完全相同的输入周期，输出保留原始顺序和重复项。
CUDA 的 FP32 high 路径保留整批周期，以维持原有的复核预算。
`stats()` 中的 `periods_requested` 和 `periods_computed` 分别给出请求周期数和每个模型实际计算的周期数。

群速度通过频散方程的局部隐式导数求得，单个周期也能计算。私有根精修
不修改相速度输出；群速度计算失败时独立标记并保留 NaN。
`group_velocity_flags` 使用 `GroupVelocityFlag`，涵盖缺根、精修失败、
导数不稳定、病态条件、近根和非有限值。未启用时群速度相关数组为 `None`。

沿拓要求 CPU 或 CUDA 上至少八个不同周期，且网格中能构成含内部目标的双锚点区间。
内部排序去重后恢复全部输出的输入顺序。high 或较小周期网格保留
独立搜索并记录原因。锚点全局搜索，中间周期局部预测；不安全时回退全局。
局部接受带 `TRACE_CONTINUATION_APPROXIMATE=65536`，粗域审查不构成
根完整性或物理分支身份的证明。默认自动选取搜索路径，群速度按需开启。
详见[算法与标志说明](GROUP_CONTINUATION_0_5_0.md)。

## 诊断和编号

`status`：0 有效，1 完成搜索但未检出，2 数值未收敛，3 接受条件拒绝。
`mode_mask` 标记有限输出，`trace_flags` 是按位累计诊断：

| 位值 | 含义 |
|---:|---|
| 4 | 最终搜索未收敛，整条周期轨迹输出 NaN |
| 8 | 搜索采样或工作量达到上限；后续回退成功时可同时存在有效输出 |
| 16 | 请求根接近半空间 Vs 截止 |
| 32 / 64 | 非有限或数值塌缩 / 精修失败 |
| 128 | 接受条件拒绝 |
| 256 | 用户显式给定搜索边界 |
| 512 | 密度反解未通过重新求值的间距检查 |
| 1024 | 采样族结果出现分歧；结合最终状态判断 |
| 8192 | 形状搜索回退到对应的 0.3.0 路径 |

`result.mode` 表示每个周期按相速度升序排列的数组槽位。`identify_modes=True` 可另外输出物理阶次和跨周期分支。显式 `cmin/cmax`
会裁切搜索谱，此时模式 0 仅表示窗口内首根。`root_count` 至多计入请求模态
加 2 个保护根。`search_level=3` 表示自适应检查通过，5 表示密集回退通过，
-3 表示 Love 根族解析为空，-4 表示显式窗口与搜索域不相交。

## 命令行

```sh
python examples/make_input.py input.npz
modisp forward input.npz --output result.npz --backend cpu --threads 4 --nmodes 3
modisp forward input.npz --output fp32.npz --backend cuda --precision float32
modisp doctor
```

NPZ 输出保留速度、mask、状态、标志、搜索范围和实际后端。未收敛时退出码
为 2，文件仍完整写出。完整参数说明见 [Python API](API.md)。

自动档、balanced 和 fast 默认按升序比较互异周期上同阶相速度。中心根缺失或超出两侧包络 5% 时，仅复核受影响的模型和周期。首末周期还用相邻两个内侧周期做单侧外推，将异常端点交给独立求解复核。CUDA FP32 还检查相邻根间距是否小于等于 16 ULP。结果的 `continuity_flags[B,T]` 通过 `ContinuityFlag.REVIEWED`、`REPAIRED`、`UNRESOLVED`、`NO_BILATERAL` 等位记录证据。端点和持续多个周期的漏支可能逃过筛查。可用 `Solver(continuity_check=False)` 或 CLI 的 `--no-continuity-check` 关闭默认筛查。

## 相速度灵敏核、本征函数与模态识别

默认的 `frequency_strategy="auto"` 会为每次求解选择逐频或双锚点沿拓。CPU 参考周期疏密、层数和波型，CUDA 还参考本次分块实际可容纳的模型数及所选设备的双精度吞吐能力。使用 `result.frequency_strategy_used` 和 `result.frequency_strategy_reason` 查看选择。若需固定路径，可指定 `"independent"` 或 `"anchor_continuation"`。
下面只求 Vs 和密度的层核，同时在指定深度取本征函数并识别模态。

```python
from modisp import dispersion

r = dispersion(model, periods, nmodes=3, backend="cpu",
               phase_kernels=("vs", "rho"), depths=[0., 0.1, 1.],
               identify_modes=True)
vs_kernel = r.phase_kernels["vs"][0, 0]          # [周期, 层]
valid = r.phase_kernel_valid["vs"][0, 0]
uz = r.eigenfunctions["uz"][0, 0]               # [周期, 深度]
order, track = r.mode_order[0], r.branch_id[0]
```

层核是固定周期的绝对偏导。模型以 km、km/s 和 g/cm³ 输入。本征函数包含水层和
半空间的质量归一化，界面采样取下侧。近交叉时物理阶次与振型分支可分别变化；
未知编号为 −1，可用 `branch_flags` 和 `branch_match_score` 了解判定依据。

输出和诊断字段见 [API 说明](API.md#phase-kernels-eigenfunctions-and-mode-identification)。
