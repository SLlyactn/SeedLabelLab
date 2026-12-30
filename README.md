# SeedLabelLab | Offline pre-annotation

独立命令行项目，AI 辅助编写。主流程是人工种子 → 固定拆分 → 学习检测器 → 未标图候选 → 人工逐图确认 → YOLO 检测标签。默认不联网、不上传、不拉取权重、不弹出图片。演示用程序绘制的色块和已知框模拟人工种子。

## 一键试跑

先在独立 Python 3.11 环境中安装依赖，执行 `python -m pip install Pillow==10.1.0 numpy==1.26.2`。在项目目录用 PowerShell 执行 .\Start.cmd，每次创建新的 demo-随机数-随机数 目录。也可使用以下固定名称的例子，sample 必须尚不存在。

    python -B main.py demo sample
    python -B -m unittest -v

终端按 error、empty、low、check 排队，同组优先最低分。查看 sample/staging/report.json 和同目录的 s12.preview.png 等静态预览，框旁标明类别编号和分数。对照原图检查漏标、错类与位置，整图正确才接受。以下只针对演示数据。

    python -B main.py accept sample s12.png
    python -B main.py reject sample s13.png

接受后查看 sample/labels/s12.txt，行格式为 class_id cx cy width height，类别从 0 开始，坐标相对宽高归一化。分数、来源、图片摘要留在 report.json 和 decision.json 中。拒绝后人工重新标注。有错误或空结果只能拒绝并手工核对，不直接生成正式负样本。任何分数均不自动接受。

## 自有数据

仅在有权使用的独立工作副本执行。使用本地支持硬链接的文件系统（如 NTFS），可信普通文件，不用链接、同步盘或并行编辑。准备以下 UTF-8 文件与平铺目录，不要预建 staging。

    dataset/
      classes.txt    每行一个类别，锁定顺序
      seed.txt       每行一个人工种子图文件名，含后缀，大小写精确
      images/        PNG、JPG、JPEG、BMP，文件主名唯一
      labels/        与图片同主名的 .txt，人工确认无目标才用空文件

    python -B main.py run dataset

至少 3 张不同的人工种子。按文件名排序再以 42 洗牌，前 max(1, floor(N/5)) 张只做验证。CPU 训练部分需覆盖全部类别及背景。已有标签即使为空也不做推理，只有 seed.txt 明列的人工图用于拆分。与已标图片字节完全相同的未标副本跳过。近重复、视频相邻帧、类别代表性需人工检查。下一轮用新工作副本，保留原 seed.txt 可复现划分，不要把未经复核的预测加入种子。扩大种子会改变划分，跨轮比较需另留独立测试集。

程序拒绝复用已有 staging。审核时验证类别、图像、模型元数据及候选摘要，先以独占方式发布决定，再用独立文件硬链接原子创建目标，最后记录 done。若已记录接受决定但未完成，可执行下列恢复命令，已有不同内容会拒绝。已完成决定不能重放。记录用于人工追溯，无法抵御人为篡改整套文件或保证断电持久性。

    python -B main.py recover sample s12.png

## CPU 原型与实测

Python 3.11.4，已有 [Pillow 10.1.0](https://github.com/python-pillow/Pillow/blob/10.1.0/LICENSE)（HPND）和 [NumPy 1.26.2](https://github.com/numpy/numpy/blob/v1.26.2/LICENSE.txt)（BSD-3-Clause，发行包另含第三方声明）。每个框取 RGB 中位数，按类平均，背景从框外学习。逐像素取最近中心，四连通区域取外接框，忽略小于 6 像素的区域。分数为 exp(-平均颜色距离/90)，低于 0.75 优先复核，未经概率校准。单张上限 400 万像素，复杂背景、相邻同色物体、光照和纹理会明显影响结果。这是颜色基线，YOLO 指输出格式。

合成样本 10 张训练、2 张验证，按同类别 IoU ≥ 0.5 一对一贪心匹配，4 个真实框、4 个预测框、4 个匹配，精确率和召回率均为 1，匹配平均 IoU 为 1。另有 5 张候选含损坏和无目标样本。验证集极小且几何简单，不能据此预测现实图片效果。

## 可选 YOLO 路径（未实训）

可选 [Ultralytics](https://github.com/ultralytics/ultralytics) 8.x Python 接口，参阅 [AGPL-3.0 与商业许可](https://www.ultralytics.com/license)。需自行确认代码、数据、权重授权。只在隔离断网环境中使用可信本地检测 .pt 和已备齐依赖、字体等资源的环境。反序列化不可信权重有执行代码风险。此路径显式启用，脚本设置离线和禁自动安装环境变量，第三方版本行为无法保证，缺少资源请停止。默认 CPU 原型无需安装此库。

    python -B main.py run dataset --weights .\models\trusted.pt

适配器只复制人工训练与验证子集，在 staging/yolo 内写训练配置，CPU 训练 5 轮，检查 best.pt 类别映射与 classes.txt 逐项一致，再以 0.1 推理阈值生成候选，沿用同一审核流程。验证集参与最佳权重选择，指标不能当独立测试结果。未安装或启动该后端，测试只覆盖其类别映射检查。


## 许可与验证范围

本项目源码未另附开源许可证。公开供查看，未额外授予复制、修改或再分发许可。上文列出的许可证分别适用于对应的依赖。未随仓库提供任何训练数据、权重或第三方运行时。所有实测均使用程序生成的色块，未进行真实 YOLO 训练或验证。
