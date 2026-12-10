# ITK 向量图像强度重缩放滤波器课程项目

报告以 2026 年 12 月 7 日作业 **1370812** 为主结果，另用 11 月 2 日作业 **1016498** 的 100 组测试核对复现性。

1. 阅读[Word](report/提交报告.docx)。
2. 解压后在含 `verify.py` 的目录打开终端。使用 Python 3.9 或更新版本。Windows 可用 `py -3` 代替 `python`，Linux 可用 `python3`。复算只需标准库，无需联网、集群账号或 DCU。

```text
python -B verify.py --out replay_review
python -B source/vector_rescale_model.py
```

第一条重新核算两个作业的原始计时、加速比和正确性，成功时打印 `PASS`。第二条在普通电脑上展示 CPU、OFF 和 ON 的归约与输出。

3. 打开 `replay_review/summary.json` 和 `replay_review/samples_latest.csv`。主结果三路均值应为 **5.195058 / 2.929831 / 0.312548 ms**，OFF/ON 为 **9.3740×**。从零开始的命令、结果字段、源文件定位和设备实测步骤见 [复现与源代码阅读指南](docs/复现与源代码阅读指南.md)。

| 路径 | 用途 |
|---|---|
| `report/` | PDF、Word 和 Markdown 报告 |
| `data/latest/raw/` | 主作业原始二进制输出、逐次记录、配对与启动证据 |
| `data/history_1016498/` | 历史 100 组记录及与全部组哈希一致的完整输出 |
| `environment/` 和 `evidence/` | 环境、输入身份、源文件哈希和历史修改 |
| `source/` | 开源 ITK CPU 源码、可读数值模型、独立 HIP 诊断源及实现路径 |
| `scripts/` | DCU 单函数重测和可选归约诊断 |

复现指南分为两条路线。本地使用随包数据复算，无需海光权限。服务器路线从上传 ZIP、SSH 登录和环境检查开始，再在获准使用的 R9、海光 DCU 和 Slurm 环境中重新测量。