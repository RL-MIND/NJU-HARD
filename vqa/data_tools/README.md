# VQA 数据打包、发布与校验

[VQA](../README.md) · [数据入口](../../docs/DATA.md)

## 工具

| 程序 | 功能 |
|---|---|
| `build_deduplicated.py` | 构建问题表、去重原图表、Parquet 分片与溯源清单 |
| `upload_deduplicated.py` | 发布 Hugging Face 和 ModelScope 数据包 |
| `check_public_loading.py` | 检查公开数据的匿名加载与结构 |
| `independent_validation.py` | 校验 Parquet、原图哈希及 datasets 版本兼容性 |

## 数据组织

问题表通过有序 image_ids 引用原图，每个唯一 JPEG 在图像表中保存一次。image_id 使用完整 JPEG 字节的 SHA-256。多图题的图像引用顺序与问题中的 Image 1/2/3 一致。

数据包包含问题表、原图表、缩略图 preview、统计文件与 provenance 清单。原图保持原始字节，preview 提供独立的浏览缩略图。

## 使用流程

1. 在构建工具的数据路径设置中指定源问题、原图和清单。
2. 构建 Parquet 问题表和图像分片，生成统计与校验信息。
3. 校验图像 SHA-256、问题引用顺序、表结构和加载结果。
4. 使用相应平台的认证配置发布数据包。
5. 通过公开加载检查验证发布入口。

公开数据地址见 [DATA.md](../../docs/DATA.md)，模型评测和题目构建见 [VQA 文档](../README.md)。
