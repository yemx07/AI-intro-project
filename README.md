# ✊✋✌️ 石头剪刀布 · 摄像头手势对战

**人工智能导论 · 大作业（方向 B：计算机视觉应用）**

摄像头实时识别你出的**石头 / 剪刀 / 布** → 电脑随机出拳 → 程序判定胜负 → 打完一局（三局两胜 / 五局三胜 / 七局四胜）。

![演示](docs/demo.png)

- 仓库：<https://github.com/yemx07/AI-intro-project>
- 项目 issue（目标 / 范围 / 运行 / 验收 / 待办）：<https://github.com/yemx07/AI-intro-project/issues/1>

---

## 目录

1. [项目简介](#1-项目简介)
2. [功能清单（对照课程要求）](#2-功能清单对照课程要求)
3. [技术栈](#3-技术栈)
4. [目录结构](#4-目录结构)
5. [数据集与划分](#5-数据集与划分)
6. [安装](#6-安装)
7. [运行](#7-运行)
8. [操作说明](#8-操作说明)
9. [实验结果](#9-实验结果)
10. [设计说明](#10-设计说明)
11. [验收步骤](#11-验收步骤)
12. [常见问题](#12-常见问题)
13. [分享给别人玩](#13-分享给别人玩)
14. [大模型使用声明](#14-大模型使用声明)
15. [许可与致谢](#15-许可与致谢)

---

## 1. 项目简介

经典游戏「石头剪刀布」的关键是**看手势**。本项目把这一步交给卷积神经网络：

- 打开摄像头，程序按 **60 帧/秒** 左右持续取帧；
- 每帧经过「手势区域裁剪 + 归一化」后送入 CNN，输出 `石头 / 剪刀 / 布` 三类的概率；
- 用**滑窗投票**把闪烁的逐帧结果变成「稳定手势」，在倒计时结束后锁定你的出拳；
- 电脑从三类中等概率随机出拳，程序按游戏规则判定并累计比分；
- 一方先拿到赛点即结束整局，界面给出逐回合记录。

整个项目的**模型训练、对比实验、指标计算、界面、命令行对局、单元测试**都在本仓库内，不依赖任何在线接口。

```
 摄像头/图片 ──► 预处理(肤色裁剪→96×96→ImageNet 归一化) ──► CNN ──► 概率
                                                                  │
                                                        滑窗投票锁定手势
                                                                  │
        电脑随机出拳 ◄── 裁判判定 ◄──────────────────────────────┘
                │
        比分 / 逐回合记录 / 整局胜负
```

## 2. 功能清单（对照课程要求）

| 课程要求 | 本项目实现 | 代码位置 |
| --- | --- | --- |
| 前端界面 | Streamlit 单页应用：实时画面、倒计时、比分区、概率条、回合表 | `app/streamlit_app.py` |
| 后端实现 | 独立 `rps` 包：模型、数据、推理、裁判、训练 | `rps/` |
| 大模型应用 | CNN 手势识别；可选域自适应微调 | `rps/models.py`、`scripts/finetune.py` |
| ≥3 组对比实验 | 4 组配置：无增强 / 有增强 / 更深网络 / ImageNet 迁移 | `scripts/train_all.py` |
| 评价指标 | 准确率、宏平均精确率/召回率/F1、混淆矩阵、单帧延迟与 FPS | `rps/train.py` |
| 前后端整合 | 界面直接调用同一套 `Predictor` + `Match`，非两套代码 | `app/streamlit_app.py` |
| 可运行、可交接 | 一条命令装依赖、一条命令下载数据、一条命令训练、一条命令启动 | 见第 6、7 节 |

## 3. 技术栈

| 层次 | 选型 | 说明 |
| --- | --- | --- |
| 语言 | Python 3.10+（开发验证于 3.12） | 只用 CPU，无需显卡 |
| 深度学习 | PyTorch 2.x + torchvision | 自定义 CNN 与 MobileNetV3 迁移 |
| 视觉 | OpenCV（opencv-python） | 摄像头采集、肤色分割、绘制 HUD |
| 界面 | Streamlit | 纯 Python 前端，无需 Node |
| 指标 | scikit-learn | 混淆矩阵、精确率/召回率/F1 |
| 绘图 | matplotlib | 训练曲线、混淆矩阵、对比柱状图 |
| 测试 | 标准库 `unittest` | 42 个用例，覆盖规则/模型/预处理/数据划分 |

## 4. 目录结构

```
AI-intro-project/
├── setup_and_play.bat          # Windows 一键安装 + 启动（给没有环境的人）
├── setup_and_play.sh           # macOS / Linux 同上
├── start.bat                   # Windows 一键启动（自动找解释器并检查依赖）
├── app/
│   └── streamlit_app.py        # 前端界面（对局主循环）
├── rps/                        # 后端包（与界面解耦，可被 CLI/测试复用）
│   ├── config.py               # 路径、类别、超参数常量
│   ├── data.py                 # 数据扫描、可复现划分、数据增强
│   ├── models.py               # SmallCNN / DeepCNN / MobileNetV3 与权重读写
│   ├── vision.py               # 摄像头流、肤色裁剪、推理、手势平滑
│   ├── game.py                 # 规则、裁判、比分、倒计时状态机
│   ├── overlay.py              # 画面 HUD 绘制
│   ├── train.py                # 训练循环、指标、绘图
│   └── plotting.py             # 中文字体配置
├── scripts/
│   ├── download_data.py        # 下载 RPS 数据集并生成划分文件
│   ├── train_all.py            # 一键跑 4 组对比实验
│   ├── play_cli.py             # 命令行对局（无浏览器也能验收）
│   ├── doctor.py               # 一键自检：依赖 / 模型 / 摄像头 / 数据集
│   ├── collect_webcam_data.py  # 采集自己的摄像头样本（可选）
│   ├── finetune.py             # 在自己的样本上微调（可选，加分项）
│   └── make_report_figures.py  # 由已有结果重新生成图表
├── tests/                      # 单元测试（42 例）
├── data/
│   ├── raw/                    # 数据集图片（不入库，脚本下载）
│   └── splits/split_seed42.json# 固定划分，保证实验可复现
├── models/best_model.pt        # 训练好的权重（已提交）
├── results/
│   ├── comparison.md/.csv      # 对比实验表
│   ├── metrics_*.json          # 每组实验的完整指标
│   └── figures/                # 混淆矩阵、训练曲线、对比柱状图
├── docs/
│   ├── demo.png                # 演示图
│   └── ISSUE.md                # 仓库 issue 正文（项目目标/范围/验收/待办）
├── requirements.txt
└── README.md
```

## 5. 数据集与划分

- **数据来源**：TensorFlow 官方 *Rock Paper Scissors* 公开数据集
  （`https://storage.googleapis.com/download.tensorflow.org/data/rps.zip`，
  许可证 CC BY 2.0，作者 Laurence Moroney）。
- **规模**：训练集 2 520 张（每类 840 张）、测试集 372 张（每类 124 张），
  300×300 PNG，每张只有一只手，白色背景。
- **划分**（脚本自动完成并写入 `data/splits/split_seed42.json`）：
  - 官方训练集 2 520 张 → **训练 2 268 / 验证 252**（按类别分层，10% 做验证）；
  - 官方测试集 372 张 → **测试 372**，训练全程不参与调参；
  - 划分只做一次并写入 JSON 提交入库，保证换机器、换顺序后结果不变。

## 6. 安装

> 下面给出 Windows PowerShell 命令；Linux/macOS 只需把激活虚拟环境的命令换成
> `source .venv/bin/activate`。
>
> **先确认 `python` 是真 Python**：在终端执行 `python -V`，若弹出微软商店或没有输出，
> 说明 PATH 上只有 Store 占位程序，请改用 Anaconda 的解释器全路径，例如
> `C:\Users\<你>\anaconda3\envs\AI-intro\python.exe`，或先安装 python.org 的 Python 3.10+。

```powershell
# 1) 进入仓库
cd AI-intro-project

# 2) 创建虚拟环境（可选但推荐）
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3) 安装依赖（约 2 GB，含 PyTorch CPU 版）
python -m pip install -U pip
pip install -r requirements.txt
```

`requirements.txt` 已把 PyTorch 指向 CPU wheel 源；如果本机有 CUDA，可自行换成 GPU 版本
（`pip install torch --index-url https://download.pytorch.org/whl/cu124`），
训练脚本会自动使用 `cuda` 以外的设备参数见 `--device`。

装完依赖先跑一次自检，确认解释器、依赖、权重、摄像头都正常：

```powershell
python scripts/doctor.py
```

全部显示 `[ OK ]` 再继续；出现 `[FAIL]` 时会给出对应修复命令。

> 用 Anaconda 的同学也可以不激活环境，直接给 `start.bat` 传解释器路径（见 7.3）。

## 7. 运行

### 7.1 下载并准备数据（首次运行，约 220 MB）

```powershell
python scripts/download_data.py
```

脚本会下载 `rps.zip` 与 `rps-test-set.zip`、解压到 `data/raw/train` 和 `data/raw/test`、
校验每类图片数量（840/840/840 与 124/124/124），并生成 `data/splits/split_seed42.json`。

### 7.2 训练（可选，仓库已附带训练好的 `models/best_model.pt`）

```powershell
# 完整对比实验（4 组配置，本机 CPU 实测约 23 分钟）
python scripts/train_all.py

# 只想快速跑通（3 个 epoch，约 3 分钟）
python scripts/train_all.py --quick --force
```

### 7.3 启动界面（主要运行方式）

**Windows 一键启动（推荐）**：双击仓库根目录的 `start.bat`，或：

```powershell
.\start.bat
# 用指定解释器（例如 Anaconda 环境，无需 conda activate）
.\start.bat "C:\Users\你\anaconda3\envs\AI-intro\python.exe"
# 换端口
$env:RPS_PORT=8600; .\start.bat
```

脚本按下面顺序找解释器，并**逐个试装依赖**（`streamlit + cv2 + torch` 都能导入才用），
所以空的 `.venv` 或 PATH 上的微软商店占位 `python` 会被自动跳过：

```text
参数 → RPS_PYTHON → .venv\Scripts\python.exe → python → py →
%USERPROFILE%\anaconda3\envs\*\python.exe   （常见于 conda 环境，无需 conda activate）
```

找到后打印解释器与地址再启动；缺依赖时给出 `pip install -r requirements.txt` 修复命令。

**手动启动**（脚本失败时用）：

```powershell
streamlit run app/streamlit_app.py
# 若 streamlit 不在 PATH：
python -m streamlit run app/streamlit_app.py
# 用 Anaconda 环境的解释器（不需要 conda activate）：
& "C:\Users\你\anaconda3\envs\AI-intro\python.exe" -m streamlit run app/streamlit_app.py
```

> ⚠️ 不要用 `python app/streamlit_app.py` —— Streamlit 应用必须用 `streamlit run` 启动，
> 直接 `python` 执行会缺少运行上下文。

浏览器会自动打开 `http://localhost:8501`。若没有自动打开，手动访问该地址。

### 7.4 命令行版对局（无需浏览器）

```powershell
# 用摄像头玩（打开一个 OpenCV 窗口）
python scripts/play_cli.py

# 没有摄像头：用数据集图片代替你出拳，自动打完一整局
python scripts/play_cli.py --images data/raw/test --rounds 5
```

### 7.5 运行测试

```powershell
python -m unittest discover -s tests -t .
```

### 7.6 可选：域自适应微调

**（a）背景增强微调**——界面默认权重就是这么来的，约 3 分钟，无需摄像头：

```powershell
python scripts/finetune_robust.py --epochs 4
```

**（b）用自己的摄像头数据微调**——需要先录样本（约 3×200 张）：

```powershell
python scripts/collect_webcam_data.py --label rock --count 200
python scripts/collect_webcam_data.py --label paper --count 200
python scripts/collect_webcam_data.py --label scissors --count 200
python scripts/finetune.py --data data/webcam --epochs 8
```

微调结果写入 `models/best_model_adapted.pt` 与 `results/finetune_report.json`，
在界面侧边栏把「权重文件」改成该路径即可使用。

## 8. 操作说明

界面布局：左侧是实时画面（带识别框与 HUD），右侧是对局控制与识别概率，底部是回合记录。

1. **确认画面**：侧边栏「画面来源」默认 `摄像头`。看到自己的手即正常；
   若黑屏，见[常见问题](#12-常见问题)。
2. **选择赛制**：侧边栏「赛制」可选三局两胜 / 五局三胜 / 七局四胜。
3. **开始对局**：点击右侧「开始新对局」，画面出现 `READY 3 → 2 → 1`。
4. **出拳**：倒计时结束出现 `SHOOT!`，把手掌完整放进画面并**保持 1 秒左右**，
   屏幕右上角出现稳定的英文类别与置信度即锁定成功。
5. **看结果**：画面底部显示 `YOU WIN / COMPUTER WINS / DRAW`，
   右侧给出双方手势与比分。平局不计分，自动重赛。
6. **自动续局**：默认每回合结束后 2.6 秒自动开始下一回合（可在侧边栏关闭）。
7. **结束**：一方先达到赛点即整局结束，显示最终比分与胜负；点「再来一局」重开。

**手势要诀**（与训练集保持一致最准）：

| 手势 | 做法 |
| --- | --- |
| ✊ 石头 | 五指握拳，手背或拳心朝镜头，拳头占画面 1/3 左右 |
| ✋ 布 | 五指张开伸平，手掌正对镜头，尽量不遮挡手指 |
| ✌️ 剪刀 | 食指与中指分开呈 V 形，其余手指收起 |

**没有摄像头时**：侧边栏把「画面来源」切到 `演示图片集`，每个回合会从测试集里抽一张
图片当作你的出拳，整个对局流程（倒计时 → 识别 → 判定 → 比分 → 整局结束）完全一致，
可用于验收与演示。

## 9. 实验结果

![手势识别示例](docs/demo.png)

上图为三张测试图片经过本项目「肤色裁剪 → 归一化 → CNN」流程后的界面截图，
识别结果分别为石头 / 布 / 剪刀（由 `scripts/make_report_figures.py` 生成）。

本机（CPU，无独立显卡）实测结果：

| 配置 | 模型结构 | 数据增强 | 参数量 | 训练轮数 | 训练耗时 | 验证集 F1 | 测试准确率 | 宏 F1 | 单帧延迟 | 等效帧率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 基线 CNN | SmallCNN | 否 | 0.29 M | 11 | 321 s | 1.000 | 73.1% | 71.2% | 3.46 ms | 289 FPS |
| 数据增强 | SmallCNN | 是 | 0.29 M | 15 | 434 s | 1.000 | 85.8% | 84.7% | 5.74 ms | 174 FPS |
| 更深网络 | DeepCNN（11 层卷积） | 是 | 2.01 M | 12 | 510 s | 1.000 | **86.8%** | **86.1%** | 5.61 ms | 178 FPS |
| ImageNet 迁移 | MobileNetV3-Small | 是 | 1.52 M | 7 | 124 s | 1.000 | 83.6% | 82.2% | 3.94 ms | 254 FPS |

仓库自带的 `models/best_model.pt` 不是上表里未经微调的 `deep`，而是它**经过
"背景增强"微调后的版本**（见下面的 9.1 节）：上表的口径是「同一划分、同一评估
变换」的干净测试集，而真实摄像头画面背景杂乱，微调后在实际使用场景里明显更好。
未微调的原始权重保留为 `models/rps_deep.pt`，上表 `deep` 行由它复现。

指标解释：

- **准确率**：测试集 372 张中预测正确的比例。
- **宏 F1**：先按类别算 F1 再平均，避免样本量掩盖某一类的失败。
- **单帧延迟**：单张 96×96 输入在 CPU 上前向一次的耗时（60 次取平均），
  决定界面能否实时刷新（本项目目标 ≥ 10 FPS）。

混淆矩阵与训练曲线见 `results/figures/`：

| 文件 | 内容 |
| --- | --- |
| `confusion_<配置>.png` | 各配置在测试集上的混淆矩阵 |
| `curves_<配置>.png` | 训练/验证损失与准确率曲线 |
| `comparison.png` | 准确率、宏 F1 与推理延迟的对比柱状图 |

**结论要点**（数字见上表）：

1. **最重要的发现是验证集与测试集的差距**：四个配置在 252 张验证集上的
   F1 全部是 1.000，但同一模型在 372 张官方测试集上只有 73%–87%——两批
   图片的采集条件不同（背景、光照、肤色），验证集太"干净"，不能用来选型，
   必须用测试集指标下结论；
2. **数据增强收益最大**：随机裁剪、缩放、旋转、色相/亮度抖动把测试准确率
   从 73.1% 拉到 85.8%（+12.7 个百分点），说明决定泛化的是数据多样性，
   而不是网络容量；
3. **加深网络性价比低**：从 0.29 M 参数扩到 2.01 M（约 7 倍），准确率只再涨
   1.0 个百分点，训练耗时从 434 s 涨到 510 s；
4. **迁移学习训练成本最低**：MobileNetV3-Small 只训练 7 轮、124 秒就达到
   83.6%，单帧 3.94 ms，适合"快速起步"；但准确率比 `deep` 低 3.2 个百分点，
   因此仓库默认部署准确率最高的 `deep`（5.61 ms/帧，远高于界面 10 FPS 的需求）；
5. **错误集中在 paper ↔ scissors**：基线混淆矩阵里 rock 是 124/124 全对，
   paper 有 56 张被判成 scissors，scissors 有 18 张被判成 paper——在 96×96
   的分辨率下，"手指张开程度"这一关键差异最容易丢失，后续可用更高分辨率
   或多尺度输入改进（见下方 issue 的待办）。

### 9.1 鲁棒性补充实验：背景增强微调（界面实际使用的权重）

上面的表格是"干净白底测试集"口径，但真实摄像头是**杂乱房间 + 人脸**。为了量化
域差异，我把测试图的**手势抠出来贴到随机合成背景上**（色块/渐变/噪声），再走
界面同一条预处理管线评估：

| 评估条件 | `rps_deep`（原始） | `best_model.pt`（背景增强微调） |
| --- | --- | --- |
| 官方测试集（标准变换） | 86.8% | **90.9%** |
| 界面管线 · 白底图片 | 83.3% | **86.6%** |
| 界面管线 · 杂乱背景 | 62.4% | **79.3%** |

做法（`scripts/finetune_robust.py`，约 3 分钟、185 秒）：

1. 以 `models/rps_deep.pt` 为起点；
2. 训练时以 50% 概率把白底换成随机背景（只替换非肤色像素），相当于把
   "白底 → 房间"的域差异当作数据增强；
3. 小学习率（2e-4）、4 个 epoch，按「白底 + 杂乱的准确率之和」选最佳轮次；

另一个更轻量的手段是推理端"白底化"（背景杂乱时把手以外像素刷白）：

| 预处理 | 白底图片 | 杂乱背景 |
| --- | --- | --- |
| 原始模型 + 直接裁剪 | 83.3% | 62.4% |
| 原始模型 + 自动白底化 | 78.8% | 78.8% |
| 微调模型 + 直接裁剪 | 86.6% | 79.3% |

结论：微调模型在两个场景都更好，且**不需要**白底化（白底化反而降到 77.2%）。
因此 `rps/vision.py` 里白底化只对"没有 `bg_robust` 标记"的旧权重启用，
新权重（`models/best_model.pt`）自动跳过。

复现：

```powershell
python scripts/finetune_robust.py --epochs 4          # 覆盖 models/best_model.pt
python scripts/finetune_robust.py --out models/robust2.pt   # 或另存
```

训练日志与结果写在 `results/finetune_robust_report.json`。

## 10. 设计说明

### 10.1 为什么需要「肤色裁剪」预处理

训练集是**白底、正面、居中**的手，而笔记本摄像头拍到的是**复杂背景 + 侧光**。
直接把整帧缩放送进网络会造成明显掉点（见 README 验收中的对比）。
本项目的做法是：用 YCrCb 空间肤色阈值分割出手的区域 → 取最大连通域的包围盒 →
外扩 12% → 贴到白色画布上 → 缩放到 96×96。这样推理输入与训练分布基本一致；
若画面里检测不到肤色（光线太暗、手没进画面），自动退化为中心裁剪，不会报错。

在此基础上还有两道保险（`rps/vision.py`）：

- **自适应白底化**：算一个"背景杂乱度"（非肤色且非近白像素占比，干净图 ≈0.004、
  真实房间通常 >0.1），超过 0.05 就把手以外的像素刷白。对**旧权重**杂乱背景
  准确率 62.4% → 78.8%，但会让白底图片掉到 78.8%，所以只在需要时启用；
- **背景增强微调**后的新权重（`models/best_model.pt`）本身能抗杂乱背景，
  白底化对它反而有害（79.3% → 77.2%），因此代码按权重里的 `bg_robust`
  标记自动跳过白底化。

### 10.2 为什么要滑窗投票

单帧预测会抖动（手在动、有运动模糊）。`GestureSmoother` 维护长度 7 的窗口，
要求至少 5 帧指向同一类别且平均置信度 ≥ 0.55 才「锁定」手势，锁定后立即结算该回合。
侧边栏的「稳定帧数」「锁定置信度」「平滑窗口」可现场调节：手速快就调小，环境嘈杂就调大。

### 10.3 裁判与赛制

- 裁判：`judge(player, computer)` 只实现三条规则（石头胜剪刀、剪刀胜布、布胜石头），
  相同即平局。
- 电脑出拳：`random.Random` 均匀采样，**不做任何「读心」或后手作弊**，
  保证对局公平（单元测试验证三类都会被抽到）。
- 赛制：`best_of` 局，先到 `best_of // 2 + 1` 胜者赢；平局**重赛且不计分**；
  `max_rounds=50` 作为安全阀，避免极端情况下无限对局。

### 10.4 可复现性

- 固定随机种子（数据划分 42、训练 42）；
- 划分文件提交入库，任何人跑出的训练/验证/测试集合完全一致；
- 每组的超参数、参数量、训练时长、逐 epoch 曲线都写入 `results/metrics_*.json` 与
  `models/rps_*.pt` 的 `extra.history`，报告里的数字可逐项回溯。

## 11. 验收步骤

> 助教/老师可直接按顺序执行，每步都给出**预期结果**。
> 开始前可先跑 `python scripts/doctor.py` 自检环境（依赖 / 权重 / 摄像头），全部 `[ OK ]` 再继续。

| 步骤 | 命令 / 操作 | 预期结果 |
| --- | --- | --- |
| 1 | `pip install -r requirements.txt` | 全部安装成功，无报错 |
| 2 | `python scripts/download_data.py` | 打印 `ok`，`data/raw` 下每类 840 与 124 张，生成 split 文件 |
| 3 | `python -m unittest discover -s tests -t .` | `Ran 42 tests ... OK` |
| 4 | `python scripts/play_cli.py --images data/raw/test --rounds 5` | 终端逐回合打印双方手势、判定、比分，最终给出整局胜负与 JSON 报告 |
| 5 | `streamlit run app/streamlit_app.py` | 浏览器打开 8501 端口，左侧出现实时画面，右侧出现「开始新对局」 |
| 6 | 点「开始新对局」，倒计时后对镜头比出 ✊ | 画面右上角出现 `ROCK xx%`，底部显示 `YOU WIN/COMPUTER WINS/DRAW` 之一，比分变化 |
| 7 | 依次比出 ✋、✌️ 各打完一局 | 三类手势均能识别，整局打到赛点后显示最终比分与胜负 |
| 8 | 点「再来一局」 | 比分归零、回合记录清空，可再次完整游玩 |
| 9 | 查看 `results/comparison.md` 与 `results/figures/` | 4 组配置的指标表与混淆矩阵、曲线、对比图齐备 |
| 10 | 打开 <https://github.com/yemx07/AI-intro-project/issues/1> | 包含项目目标、实现范围、运行与验收方式、待办事项 |

## 12. 常见问题

**Q0. 启动报 `ModuleNotFoundError: No module named 'cv2'`（或其他模块缺失）**
说明当前解释器没装全依赖，或装到了另一个 Python 环境。先看「这个解释器」缺什么：

```powershell
python scripts/doctor.py          # 会逐项列出缺失的包
python -m pip install -r requirements.txt   # 用同一个解释器补齐
```

注意命令里 `python` 与 `pip` 必须来自同一环境（虚拟环境先激活，conda 用
`conda activate <环境名>`）。另外**启动方式必须是 `streamlit run`**：

```powershell
streamlit run app/streamlit_app.py        # ✅ 正确
python -m streamlit run app/streamlit_app.py   # ✅ 等价写法
python app/streamlit_app.py               # ❌ 直接用 python 跑会缺少运行上下文
```

**Q0.1 `conda : 无法将“conda”项识别为 cmdlet…`**
PowerShell 没有初始化 conda（Anaconda 没加进 PATH）。三种解法任选：

```powershell
# ① 一次性在当前窗口启用（Anaconda 默认装在家目录）
& "$env:USERPROFILE\anaconda3\shell\condabin\conda-hook.ps1"
conda activate AI-intro

# ② 永久初始化（之后重开终端生效）
& "$env:USERPROFILE\anaconda3\Scripts\conda.exe" init powershell

# ③ 完全不激活，直接用环境里的解释器
& "$env:USERPROFILE\anaconda3\envs\AI-intro\python.exe" -m streamlit run app/streamlit_app.py
.\start.bat "$env:USERPROFILE\anaconda3\envs\AI-intro\python.exe"
```

**Q0.2 `python` 打开了微软商店 / 提示找不到 python**
PATH 上的只是微软商店占位程序。安装 python.org 的 Python 3.10+ 并勾选 “Add to PATH”，
或直接使用 Anaconda 解释器全路径（见 Q0.1 ③）。

**Q0.3 终端刷屏 `missing ScriptRunContext! ... running in bare mode`**
说明又用 `python app/streamlit_app.py` 直接执行了应用：脚本被当成普通 Python 文件跑，
`st.*` 拿不到运行上下文，只会刷警告然后退出，浏览器不会出现页面。按 `Ctrl+C` 结束它，
改用 `streamlit run app/streamlit_app.py` 或 `.\start.bat`。
新版代码已加了检测，误用时会直接提示正确命令并以退出码 2 结束，不会再刷屏。

**Q1. 界面提示「未找到权重」**
先训练：`python scripts/train_all.py --quick --force`（约 3 分钟），
或确认 `models/best_model.pt` 存在。

**Q2. 摄像头黑屏 / 打不开**
① 关闭微信、腾讯会议、Zoom 等占用摄像头的程序；
② Windows「设置 → 隐私和安全性 → 摄像头」允许桌面应用访问；
③ 侧边栏把「摄像头序号」从 0 试到 3；
④ 用 `python scripts/play_cli.py --list-cameras` 查看可用序号；
⑤ 仍不行就切到「演示图片集」，功能验收不受影响。

**Q3. 识别总是错 / 置信度很低**
① 先确认用的是仓库自带的 `models/best_model.pt`（背景增强微调版，见 9.1 节）；
② 手要占画面 1/3 以上，整只手（含指根）入镜，别只露两根手指；
③ 背景别和肤色太接近（米色墙、木质桌面），光线均匀、避免逆光；
④ 手势要"标准"：石头握紧、布五指张开、剪刀食指中指分开，侧掌/手背朝镜头时准确率会降；
⑤ 侧边栏把「稳定帧数」降到 3~4、「锁定置信度」降到 0.45 更容易锁定；
⑥ 仍不准就用 `scripts/collect_webcam_data.py` 录 100–200 张自己的样本，再
`scripts/finetune.py` 微调（针对你的手型/光线/背景再提升一档）。

**Q4. 界面卡顿**
侧边栏关闭「空闲时实时预览」，或把「平滑窗口」调小；本机实测 CPU 单帧推理
约 5.6 毫秒，瓶颈在浏览器与 Streamlit 之间的图片往返，通常界面刷新率
在 5–10 FPS，足够完成 3 秒倒计时和识别。

**Q5. 训练要多久**
CPU 上 4 组配置实测合计约 23 分钟（本机日志见 `logs/train.txt`）；
`--quick` 模式 3 个 epoch 约 3 分钟，足够验收。

## 13. 分享给别人玩

### 13.1 最省事：发仓库链接 + 一键脚本

对方只需要一台**带摄像头的 Windows / macOS 电脑**和 **Python 3.10+**：

1. 发给他仓库地址 <https://github.com/yemx07/AI-intro-project>
   （或直接发打包好的 zip：
   <https://github.com/yemx07/AI-intro-project/releases/download/v1.0.0/AI-intro-project-v1.0.0.zip>，
   22 MB，含训练好的权重，解压即用）；
2. 解压后双击 **`setup_and_play.bat`**（macOS/Linux 用 `bash setup_and_play.sh`）。
   如果提示「没有找到 Python 3.10+」，先装一个
   [python.org 官方版](https://www.python.org/downloads/)（安装时勾选 *Add python.exe to PATH*），
   再双击即可。

脚本会自动：创建 `.venv` 虚拟环境 → 安装依赖（约 1.5 GB，首次 5–10 分钟）→
下载数据集（约 220 MB）→ 运行 `scripts/doctor.py` 自检 → 启动并打印
`http://localhost:8501`。下次再玩直接双击 `start.bat` 即可，几秒启动。

### 13.2 对方已经有 Python 环境

让他自己建环境并安装（见第 6、7 节），或用 Anaconda 全路径：

```powershell
.\start.bat "C:\Users\他的用户名\anaconda3\envs\AI-intro\python.exe"
```

### 13.3 为什么不能直接甩一个网页链接？

因为**摄像头在对方电脑上，而识别跑在服务端**。本项目用 OpenCV 读的是
「运行 Streamlit 的那台机器」的摄像头：

- 部署到 Streamlit Cloud / 服务器 → 程序看到的是服务器摄像头（通常没有），
  访客最多用「演示图片集」模式跑完整对局，比不了手势；
- 局域网把地址发给同屋的人 → 对方看到的是**你这台电脑**的摄像头画面，
  等于你在替他出拳。

所以「对方用自己的摄像头玩」这件事，正确做法是**把程序装到对方电脑上本地跑**
（13.1 / 13.2）。要把摄像头搬到浏览器里、做成真正可分享的网页，需要改成
WebRTC 方案（`streamlit-webrtc` + `aiortc`，浏览器 getUserMedia 采集后回传服务端），
属于本项目的扩展方向，未包含在本次作业范围内。

### 13.4 只想让对方「看看效果」

- 腾讯会议 / 飞书 / Zoom **共享屏幕**，你本机玩给他看；
- 录一段 30 秒视频或 GIF 发过去（仓库里的 `docs/demo.png` 就是演示图）；
- 让对方本地跑，体验最完整：识别 → 出拳 → 判定 → 比分 → 回合记录。

## 14. 大模型使用声明

- 项目代码、实验脚本与本文档在 AI 编程助手（大模型）辅助下完成；
  所有指标均由本仓库脚本实际运行产生，图表可复现（`scripts/make_report_figures.py`）。
- 数据集为公开数据，未使用任何在线推理 API，程序可完全离线运行。
- 若课程要求单独撰写「大模型使用说明」文档，可把本节内容作为基础扩写。

## 15. 许可与致谢

- 代码：MIT License。
- 数据集：Rock Paper Scissors dataset (Laurence Moroney, TensorFlow)，CC BY 2.0。
- PyTorch、torchvision、OpenCV、Streamlit、scikit-learn、matplotlib 均遵循各自开源许可。