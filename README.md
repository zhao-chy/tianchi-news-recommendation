# 新闻推荐项目

零基础入门推荐系统，新闻推荐赛题 Top2 复现与扩展版本。

比赛地址：https://tianchi.aliyun.com/competition/entrance/531842/introduction

参考源码：https://github.com/LogicJake/tianchi-news-recommendation

当前整理的是 2026.04 可运行版本，新增了 `youtubeDNN` 和 `hot` 两路召回，并调整了部分实现细节。

## 快速开始

### 1. 环境

当前代码基于 `Python 3.7.7` 验证通过。

自行创建并激活虚拟环境后安装依赖：

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. 数据

在仓库同级目录下准备 `data` 文件夹，至少包含：

- `../data/train_click_log.csv`
- `../data/testA_click_log.csv`
- `../data/articles.csv`

### 3. 运行

数据处理：

```powershell
python data.py --mode offline
python data.py --mode online
```

召回：

```powershell
python recall_itemcf.py --mode offline
python recall_binetwork.py --mode offline
python recall_w2v.py --mode offline
python recall_youtubeDNN.py --mode offline

python recall_itemcf.py --mode online
python recall_binetwork.py --mode online
python recall_w2v.py --mode online
python recall_youtubeDNN.py --mode online
```

融合、特征、排序：

```powershell
python recall.py --mode offline
python rank_feature.py --mode offline
python rank_lgb.py --mode offline

python recall.py --mode online
python rank_feature.py --mode online
python rank_lgb.py --mode online
```

### 4. 输出

- 离线排序结果：
  - `user_data/offline/rank_lgb_summary.json`
- 线上提交结果：
  - `user_data/online/rank_lgb_result.csv`


## 数据处理

[data.py](./data.py)支持：

- `offline` 模式
- `online` 模式

### offline

- 从训练用户中抽取 `50000` 个验证用户
- 取这些用户按点击时间排序后的最后一条点击作为标签
- `query.pkl` 只保留这 `50000` 个验证用户
- `click.pkl` 保留训练历史加测试历史

### online

- `click.pkl` 使用训练点击历史和测试点击历史
- `query.pkl` 是测试用户及其未知目标

## 当前召回

### 1. itemcf

文件：
[recall_itemcf.py](./recall_itemcf.py)

特点：

- 基于共现的 i2i 召回
- 考虑位置距离
- 考虑点击先后方向
- 考虑用户序列长度
- 召回时对最近点击做指数衰减

### 2. binetwork

文件：
[recall_binetwork.py](./recall_binetwork.py)

特点：

- 也是 i2i 召回
- 相比 itemcf 更简单
- 不考虑距离衰减和方向权重
- 使用用户最后一个点击召回

### 3. w2v

文件：
[recall_w2v.py](./recall_w2v.py)

特点：

- 用用户点击序列训练 `Word2Vec`
- 学 item embedding
- 用最后一个 item 做向量检索
- 通过 `FAISS` 做 cosine 相似度召回

### 4. youtubeDNN

文件：
[recall_youtubeDNN.py](./recall_youtubeDNN.py)

特点：

- 用前缀序列预测下一次点击
- 训练方式是 `in-batch negatives`
- 用户塔是平均池化 + 小 MLP
- item 向量和 user 向量都做归一化
- 召回时用 `FAISS` 做检索

### 5. hot

文件：
[recall_hot.py](./recall_hot.py)

特点：

- 基于热门新闻做召回
- 使用用户最近 `3` 次点击对应的类别分配召回名额
- 每个类别按出现次数分配热门新闻配额
- 不足部分用全局热门新闻补齐

## 当前主线召回融合

文件：
[recall.py](./recall.py)

当前主线融合了四路：

- `itemcf`
- `binetwork`
- `w2v`
- `youtubeDNN`

融合方式：

- 每一路分数先做用户内归一化
- 再按权重加权求和

当前主线默认权重：

- `itemcf = 1.0`
- `binetwork = 1.0`
- `w2v = 0.1`
- `youtubeDNN = 0.5`

## 当前排序特征

文件：
[rank_feature.py](./rank_feature.py)

当前主线特征包括：

- 召回分数：
  - `itemcf_score`
  - `binetwork_score`
  - `w2v_score`
  - `youtubeDNN_score`
  - `merge_score`
- 召回来源信息：
  - `rank`
  - `recall_cnt`
- 用户统计特征：
  - `user_click_count`
  - `user_unique_item_count`
- 物品统计特征：
  - `item_click_count`
  - `item_user_count`
- 文章属性特征：
  - `candidate_category_id`
  - `candidate_created_at_ts`
  - `candidate_words_count`
- 和最后点击的关系特征：
  - `candidate_is_same_cat_as_last`
  - `candidate_words_count_diff_last`
  - `candidate_created_at_diff_last`
  - `sim_last_1`
  - `itemcf_sim_last_1`
  - `binetwork_sim_last_1`
- 最近 3 次点击的 i2i 相似度聚合：
  - `itemcf_sim_last_3_max`
  - `itemcf_sim_last_3_mean`
  - `binetwork_sim_last_3_max`
  - `binetwork_sim_last_3_mean`

## 当前排序

文件：
[rank_lgb.py](./rank_lgb.py)

当前做法：

- LightGBM `lambdarank`
- 用户级 `5` 折交叉验证
- 线下保存 `OOF`
- 线上复用线下训练好的 `5` 个模型做平均

## 当前离线结果

这是当前配置下，离线排序后的结果：

- 验证集为 `50000` 个用户最后一次点击
- 排序阶段采用用户级 `5` 折交叉验证

- `hr@5 = 0.42380`
- `mrr@5 = 0.25959`
- `hr@10 = 0.55132`
- `mrr@10 = 0.27675`
- `hr@20 = 0.65950`
- `mrr@20 = 0.28435`
- `hr@50 = 0.74650`
- `mrr@50 = 0.28731`
- `hr@100 = 0.76062`
- `mrr@100 = 0.28754`

## 备注

- 这个项目目前是一个清晰、可继续迭代的 baseline，不是最终最优解
- `hot recall` 添加后指标不涨，故不在主线，保留以供后续优化
