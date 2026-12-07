# HARD 场景级视觉问答

[首页](../README.md) · [实验复现](../REPRODUCIBILITY.md) · [数据](../docs/DATA.md)

HARD 的 Level 3 包含 **1,565 条多项选择问答、八种题型**，覆盖单帧感知、区域理解和时序目标推理。构建过程结合边界框与实例轨迹监督、GPT-5.5 辅助生成，以及四位专家对视觉可回答性、选项可区分性和标注一致性的审核。

## 题型与构建代码

| 题型 / 处理 | 脚本 | 内容 |
|---|---|---|
| Classification | `prompt_code/classification.py` | 框内目标分类 |
| 分类选项生成 | `prompt_code/classification_renew.py` | 图像依据下的选项构建 |
| Counting | `prompt_code/counting.py` | 全图目标计数 |
| Counting 文本处理 | `prompt_code/replace_counting_car_with_sedan.py` | 计数题术语处理 |
| Property | `prompt_code/property.py` | 目标颜色、形状等属性 |
| Spatial relation | `prompt_code/spatial_relation.py` | 单图目标间的空间关系 |
| Special detection | `prompt_code/task1_specialdetect.py` | 跨帧运动异常目标 |
| Region understanding | `prompt_code/task3_region_single.py` | 区域状态与场景理解 |
| FindIt | `prompt_code/task4_findit_copy.py` | 两图目标匹配与近邻候选框 |
| FindIt 候选构建 | `prompt_code/task4_findit.py` | 两图目标匹配候选 |
| Relocate | `prompt_code/task_2_relocate.py` | 三图目标消失与重现 |
| 问题合并 | `final/code/merge_all_final_json.py` | 全局 ID 与 task_type |

分类、计数、属性和空间关系评价单帧感知；区域题评价场景状态理解；Special detection、FindIt 和 Relocate 评价跨帧身份与运动推理。

## 配置

将图像与标签组织为 [数据说明](../docs/DATA.md) 中的目录结构，在相应脚本的数据设置中指定本地路径，并通过输入、输出参数指定任务文件。

API 辅助构建使用环境变量配置服务：

```bash
export OPENAI_API_KEY='your-own-key'
export OPENAI_BASE_URL='https://your-api-provider.example/v1'
```

通过 `--model` 指定服务中的模型名称，其他生成设置通过各程序的命令行参数指定。

## 运行入口

在仓库根目录查看参数：

```bash
python vqa/prompt_code/task_2_relocate.py --help
python vqa/prompt_code/task4_findit_copy.py --help
python vqa/check/code/validate_classification_jsonl.py --help
```

预览 Relocate 构建结果：

```bash
python vqa/prompt_code/task_2_relocate.py \
  --dataset_root /path/to/vqa_dataset --limit 10 --dry_run
```

将八个逐题型文件放入输入目录，合并结果写入单独的输出目录：

```bash
python vqa/final/code/merge_all_final_json.py \
  --input-dir /path/to/per_task_json \
  --output /path/to/merged/all_questions_merged.jsonl
```

## 校验与可视化

`check/code/` 提供分类标注校验，以及 Counting、Spatial relation、FindIt、Relocate 的图像可视化。示例：

```bash
python vqa/check/code/visualize_counting_random_samples.py \
  --input-jsonl /path/to/counting_questions.jsonl \
  --output-dir /path/to/visualizations/counting --sample-size 10
```

## 评测

论文采用零样本评测，报告逐题型与总体多项选择准确率。评测模型包括 EarthDial，六个开源通用模型，以及 GPT-4o、GPT-5.5、Claude Sonnet 4.5、Grok-4、Gemini 3.1 Pro。完整列表见 [实验复现](../REPRODUCIBILITY.md)。

模型输入保持各题的图像顺序；缩放图像时同步缩放相关像素框。Qwen3-VL 的分辨率评测入口见 [Qwen3-VL 文档](evaluation/qwen3vl_2x4x/README.md)，数据构建与发布见 [data_tools](data_tools/README.md)。
