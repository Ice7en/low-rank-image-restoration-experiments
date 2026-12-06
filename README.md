# 从低秩结构到恢复动力学

这是《图像处理与识别》读书报告的配套代码。报告从 DELTA 和 RepTRFD 出发，考察一个问题：观测位置拟合得更好时，缺失位置会不会反而离真值更远？第 6 章的矩阵反例给出一个具体情形。两组因子的初始输出、观测残差和观测核都相同，缺失误差的初始变化率却一正一负。

[浏览代码](./图像恢复读书报告_实验代码/) · [下载 ZIP](./图像恢复读书报告_实验代码.zip) · [实验说明](./图像恢复读书报告_实验代码/实验说明.md)

## 文件目录

```text
图像恢复读书报告_实验代码/
├── 第3章_数据结构与恢复质量/     等谱样本、自表达与 Balloons 对照
├── 第4章_RepTRFD复现/            Airplane 补全
├── 第5章_跨区域信息传递/        固定基、频带误差与分块切线核
├── 第6章_矩阵等价参数化/        互逆缩放与剪切反例
├── 第7章_张量环与神经网络/      秩二环、神经支路与伪缺失筛选
├── 实验结果/                   报告使用的数值与图件
├── 数据/
├── 原论文代码/
├── 辅助代码/
├── 实验说明.md
└── requirements.txt
```

在实验代码文件夹中，可以用 NumPy 先跑两个小例子：

```bash
python -B "第3章_数据结构与恢复质量/01_等谱样本构造.py"
python -B "第5章_跨区域信息传递/07_自表达的分块切线核.py"
```

Balloons 和 Airplane 的数据来源、训练设置及 RepTRFD 作者代码的获取方式见《实验说明》。

## 论文与作者代码

- Yang 等，*DELTA: Deep Low-Rank Tensor Representation for Multi-Dimensional Data Recovery*，IEEE Transactions on Pattern Analysis and Machine Intelligence，48(3)，3018–3035，2026。 [论文](https://doi.org/10.1109/TPAMI.2025.3630339) · [作者代码与数据](https://taixiangjiang.github.io/demos/DELTA_DEMO/demo_index.html)
- Xu 等，*Reparameterized Tensor Ring Functional Decomposition for Multi-Dimensional Data Recovery*，IEEE/CVF Conference on Computer Vision and Pattern Recognition，26389–26398，2026。 [论文](https://arxiv.org/abs/2603.01034) · [实验使用的作者代码版本](https://github.com/YangyangXu2002/RepTRFD/tree/5df755e2c6932275962ff626a0538618976f4d6a)
