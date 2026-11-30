# MoTiP 代码包

这份代码包整理的是论文实际使用的实现。MoTiP 全称为
**Motif-conditioned Virtual Tissue Perturbation**，其中 T 对应 Tissue。

建议先看 `docs/PAPER_TO_CODE.md`，按论文实验找到相应代码；想先运行一个例子，
使用 `scripts/demo.py`。胃癌、PAAD 和 COAD 的历史实现分别保留，
没有用一套新写的代码冒充三种癌症的原始实验。

## 已整理的内容

- 胃癌开发与 IHGC 验证：特征与图构建、组织标签编辑、关系编辑、条件输入探测、
  结构识别、位置×替换交叉对照、噪声分析、同实例上下文及完整响应核算。
- PAAD V2、COAD：独立实现、目标筛选生成规则、阈值、排序和并列处理、
  训练范围、随机种子、统计及验收代码。
- 原始配置和分析锁、依赖记录、输入路径模板、论文名称与历史代码名称的对应关系。
- 一个不需要患者数据的合成例子，以及统一的 CPU 数值检查入口。

## 怎么运行

在代码包根目录，用 Python 3.11 和支持 C++17 的 `g++`：

```bash
python scripts/validate_release.py
python scripts/demo.py --output /tmp/motip-demo
python scripts/run_checks.py --output /tmp/motip-checks
```

运行目录必须是新目录。依赖见 `environments/checks-pinned.txt`。
例子会输出可读的 `DEMO_README.txt` 和完整的 `DEMO_RESULT.json`。
检查结果写入指定目录的 `CHECK_REPORT.json`，失败时保留日志。

这些检查验证算法和计算过程，不代表重新运行了全部患者实验。
完整复现还需要相应的患者数据、冻结表示和模型、输入身份记录。
尤其 COAD 的部分大型支持域与图缓存仍在原计算服务器，不能仅凭收到的结果包
声称完成了从原始切片开始的独立复跑。

## 文件怎么读

| 想看什么 | 文件 |
|---|---|
| 论文每项实验对应哪些代码 | `docs/PAPER_TO_CODE.md` |
| 三个癌种怎样选择目标 | `docs/TARGET_SELECTION.md` |
| 如何准备新的运行目录、还缺哪些输入 | `docs/REPRODUCING.md` |
| MF/MR/GF/GR 与原代码名称对应关系 | `docs/TERMINOLOGY.md` |
| 本次整理改过什么 | `docs/RELEASE_NOTES.md` |
| 源码完整性与数值检查结果 | `validation/` |

## 发布状态

本仓库提供 MoTiP 的研究代码、分析配置与复现说明。代码许可证和正式论文引用信息
尚待作者确定。原始切片、临床 Excel、IHGC 私有图像、编码器权重和模型文件不在
本仓库中。

仓库地址：https://github.com/caigoufirst/MoTiP 。投稿阶段的私有代码版本为 `v0.1.0`。
首次投稿时代码不公开。计划在论文发表时公开源代码、训练与评估配置，以及复现材料，
但须遵守适用的第三方许可限制。

代码发布不修改论文、图片、Overleaf 源码或已有实验结果。论文中的代码可用性声明
应由作者在仓库公开后填写实际网址及版本。
