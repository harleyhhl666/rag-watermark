# 无密钥 RAG 文本水印
本科生科研项目的检索增强生成实验。研究问题是，能否以检索到的文档作为水印条件，并通过统计检验从模型回答中识别该信号。

## 从输入到检测
1. [scripts](scripts/) 负责构造问答数据与向量索引。实验输入位于 data/，路径配置见 config.py。
2. [rag](rag/) 实现检索、提示拼接、生成和文档条件检测。[watermark_method](watermark_method/) 与 config/ 给出水印实现和参数。
3. 从仓库根目录阅读或调用 python -m experiment.single_query_watermark_flow，可跟踪单条查询的检索、生成和检测过程。
4. [experiment](experiment/) 包含批量对照、改写、质量分析与指标计算。[results](results/) 保存已有实验表格，供对照分析脚本使用。

Python 依赖列于 requirements.txt。模型权重和向量索引需在实验环境准备。
