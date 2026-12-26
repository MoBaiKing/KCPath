# KCPath · Knowledge-Concept Path

KCPath 为图文题目预测一个知识点。它用训练题的类中心和标签名称构建四层语义编码，再沿前缀树生成知识点路径。

- [Path Generator 与 Evidence Masker](sid/model.py) 共用 Qwen3-VL-8B 主干，各有一套 LoRA。先进行监督训练，再用 [GRPO](sid/train.py) 联合优化，路径奖励由粗到细依次为 0.1、0.2、0.3、0.4。
- [Frozen Verifier](rtc/reader.py) 在训练前核验候选遮法。推理时，[决策模块](sid/decide.py) 融合原题、遮挡题与 [3B 分类器](base/model.py) 的分数，在验证集确定的分差范围内交由核验器比较前两名。

## 环境和输入

使用 Linux 和支持 BF16 的 CUDA GPU。核验服务需要足够显存运行 FP8 模型。下表列出两个独立环境的主要依赖版本。

| 环境 | Python | 依赖 |
| --- | --- | --- |
| 主方法与核验服务 | 3.12 | torch 2.14.0、torchvision 0.29.0、transformers 5.22.2、peft 0.21.3、accelerate 1.16.0、vllm 0.34.0、numpy 2.3.5、scipy 1.18.1、scikit-learn 1.9.1、Pillow 13.0.0 |
| 3B 分类器 | 3.10 | torch 2.2.2+cu121、torchvision 0.17.2+cu121、transformers 4.57.1、peft 0.17.1、accelerate 0.34.2、numpy 1.26.4、Pillow 12.3.0 |

将三个模型的完整权重与处理器文件置于以下目录，或通过相应环境变量指定本地目录。

| 环境变量 | 默认路径 |
| --- | --- |
| `KCPATH_BACKBONE` | `models/Qwen3-VL-8B-Instruct/` |
| `KCPATH_VERIFIER` | `models/Qwen3.6-35B-A3B-FP8/` |
| `KCPATH_CLASSIFIER` | `models/Qwen2.5-VL-3B-Instruct/` |

数据根目录默认为 `data/`，可通过 `KCPATH_DATA` 覆盖。每个学科（`Math`、`Biology` 或 `DeepVision`）使用独立子目录，内容如下。

| 文件 | 格式 |
| --- | --- |
| `train.csv`、`val.csv`、`test.csv` | UTF-8，含 `index,content,kn_id,label`，题号在各划分内唯一 |
| `label_mapping.csv` | `kn_id,label`，编号从 0 开始连续，名称与各划分一致 |
| `images/` | 图片名为 `<index>_<序号>.<扩展名>`，无图题可省略对应文件 |
| `SHA256SUMS` | 在学科目录运行 `sha256sum train.csv val.csv test.csv label_mapping.csv > SHA256SUMS` |

## 运行

从仓库根目录启动，默认已激活主方法环境。以下示例在 GPU 0 启动本机核验服务，在另一终端用 GPU 1 训练和预测。请按设备情况调整卡号。

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn python rtc/reader.py --ready runs/reader.json
```

在另一终端执行以下命令。将 `BASE_PY` 指向分类器环境的 Python。

```bash
set -e
export CUDA_VISIBLE_DEVICES=1 TOKENIZERS_PARALLELISM=false
BASE_PY=.venv-classifier/bin/python
subject=Math
seed=200404
ready=runs/reader.json

python sid/tree.py "$subject"
if [ "$subject" != DeepVision ]; then
    python sid/judge.py "$subject" --ready "$ready"
fi
python sid/check.py "$subject" --ready "$ready"

"$BASE_PY" base/train.py "$subject" "$seed" --stage train
python sid/train.py "$subject" "$seed" --stage sft
python sid/train.py "$subject" "$seed" --stage rl

python sid/predict.py val "$subject" "$seed"
python sid/decide.py pick "$subject" "$seed"
python sid/verify.py val "$subject" "$seed" --ready "$ready"
python sid/decide.py freeze "$subject" "$seed"

"$BASE_PY" base/train.py "$subject" "$seed" --stage predict
python sid/predict.py test "$subject" "$seed"
python sid/verify.py test "$subject" "$seed" --ready "$ready"
python sid/decide.py test "$subject" "$seed"
```

多卡训练时，将两次 `python sid/train.py` 换成 `torchrun --standalone --nproc_per_node=N sid/train.py`，并为训练进程指定 N 张可用卡。训练默认共 10 轮，前 3 轮为监督训练，早停耐心值为 4。

整个验证集用于选择模型和阈值。冻结文件与分开的 `metrics_val.json`、`metrics_test.json` 保存在 `runs/sid/<subject>/seed<seed>/`。终端按百分制显示 ACC 和 Weighted-F1，JSON 保存 0–1 数值。
