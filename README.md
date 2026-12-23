# 用 NumPy 实现 OpenCLIP 双向图文检索

输入一句话，返回图库里最匹配的图片。输入本地图片，返回匹配度最高的图注（caption）和新闻标题（headline）。两个编码器使用课程提供的微调版 ViT-B-32 权重，每次启动都重新计算默认图库的向量。教师参考向量只用于校验。

## 在本地运行

实测环境为 Windows x64、Python 3.12.16、NumPy 2.3.5、Pillow 13.0.0。模型推理只用基础 NumPy 和 Python 标准库，图像读取与缩放使用 Pillow。无需 GPU、PyTorch 或在线下载模型。

1. 在仓库根目录创建并激活环境。以下命令适用于 Windows PowerShell。

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

   macOS 或 Linux 可用 `python3 -m venv .venv` 和 `source .venv/bin/activate` 激活环境，再安装依赖。

2. 单独解压课程发放的 `Python_Final_Project.zip`。从其中的 `Python_Final_Project/` **只复制 `openclip.npz` 和整个 `demo_data/`** 到仓库根目录，保留本仓库已完成的 Python 文件。权重和课程数据未随 Git 分发。已放好这两项的本地工作目录可直接运行。

   ```text
   .
   ├── test.py
   ├── clip.py
   ├── image_encoder.py
   ├── text_encoder.py
   ├── preprocess_image.py
   ├── preprocess_text.py
   ├── checks/verify.py
   ├── requirements.txt
   ├── openclip.npz              # 与 clip.py 同级，包含 FP32 权重和 BPE 合并表
   └── demo_data/
       ├── cases.json
       ├── reference.npz         # 独立教师参考
       └── images/               # 10 张原始 JPG
   ```

   本次使用的 `openclip.npz` 共 613,030,292 字节。可用 `Get-FileHash .\openclip.npz -Algorithm SHA256` 核对下列摘要。

   ```text
   462e438871d75a33e1d98ad7c02101d1e6b31476214167fc79747f4030a964bd
   ```

3. 在仓库根目录运行原版测试和补充检查。不要用 `python -O`，这会跳过测试中的断言。

   ```powershell
   python test.py --check
   python -m checks.verify
   ```

## 检索示例

```powershell
python test.py --text "a giant panda" --output results
python test.py --image "demo_data/images/n24_0001e992-dc11-5150-88f8-950f63d314c1.jpg" --output results
python test.py --interactive
```

第一条返回成都大熊猫图片（文件名以 `n24_017ea726` 开头），余弦相似度为 0.757735。第二条以冰淇淋图片检索，返回 Island Pops 的冰淇淋图注和标题 *Celebrating America, Scoop by Frosty Scoop*，相似度为 0.793779。两次查询都在 10 个候选中进行。

命令行默认显示第一名的路径或图注和标题。`--output results` 将图片、文字和含分数的 `results.json` 保存到 `results/text/` 或 `results/image/`，同方向再次导出会覆盖上次结果。交互模式只加载一次模型和图库，输入文字或已有图片路径，输入 `q` 退出。也可显式使用 `text:` 和 `image:` 前缀。

## 实现要点

| 代码位置 | 实现内容 |
| --- | --- |
| `preprocess_image.py`、`preprocess_text.py` | 保留课程预处理。图像短边缩放、中心裁剪和标准化，文本采用原始 BPE，最长 77 个 token。 |
| `image_encoder.py`（01–06） | 将每张图像按行切成 49 个 32×32 图块，保留块内通道顺序。投影后拼接 CLS 和位置向量，经 12 层、12 头视觉 Transformer，取 CLS 投影并归一化。 |
| `text_encoder.py`（07） | 复用 Transformer 结构，使用文本塔自己的 12 层、8 头权重和因果掩码。逐行取首个 EOT（49407）并投影、归一化。 |
| `clip.py`（08–09） | 对单位向量计算 `images @ texts.T`，行对应图片，列对应文本。分别沿行和列计算对比交叉熵，再取平均。 |
| `test.py` | 保留课程测试、交互和结果导出逻辑。 |
| `checks/verify.py` | 补充误差统计、图像批处理、首个 EOT、截断、损失对照和查询前两名的分差。 |

两塔输出形状都是 `[B, 512]`。普通线性层权重按 `[out, in]` 存储，计算时转置。最终的 `visual.proj` 和 `text_projection` 已经是 `[in, out]`。注意力和交叉熵都先按行减最大值，防止指数溢出。

## 结果与边界

本次运行 `python test.py --check` 通过全部断言。教师测试的向量容差为 `rtol=5e-4`、`atol=5e-5`。不同平台的浮点运算次序可能导致末位差异。

| 检查项 | 本次实测 |
| --- | ---: |
| BPE token ID 逐项相同 | 770 / 770 |
| 图像向量最大绝对误差 | 3.78117 × 10⁻⁷ |
| 文本向量最大绝对误差 | 2.62633 × 10⁻⁷ |
| 两塔最大单位长度偏差 | 5.96046 × 10⁻⁸ |
| 10 对数据的对称 CLIP 损失 | 0.000012921942248535493 |
| 只交换前两条文本后的损失 | 4.72952036823 |
| 课程精选的文搜图 / 图搜文 Top-1 | 5 / 5 与 5 / 5 |

**这 10 个用例是预先挑选的成功样例，只用于验证实现。** 例如输入 `a basketball player` 时，默认图库没有对应照片，系统仍会把一辆老爷车排在第一位（0.547958）。该接口没有拒答阈值，余弦相似度也不能当作正确概率。

课程包根目录的 `data.csv` 有 20,000 条记录，默认测试不读取它。原版 `--full-gallery` 还需要仓库上一级的 `datasets/sources.csv`、`openclip_teacher/runs/current/gallery.npz` 和相应的图库文件。随附课程包缺少这些文件，本次未运行全量检索，也未估计全量准确率。

如需恢复默认样例，请从原压缩包重新复制 `demo_data/`。包内的 `demo_data/rebuild.py` 依赖未附带的 `demo_data/data.csv` 和教师端 `demo_reference.npz`。不要用本程序生成的向量覆盖独立参考。
