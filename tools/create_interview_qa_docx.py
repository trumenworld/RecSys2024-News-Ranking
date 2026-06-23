from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


OUTPUT = Path("RecSys项目面试Q&A速记.docx")


SECTIONS = [
    (
        "一、项目总览",
        [
            ("你这个 RecSys 2024 项目整体在做什么？", "基于 EB-NeRD 新闻推荐数据集，先复现 DIN baseline，再构建 candidate-level 排序数据，用 CatBoostRanker 做强表格排序，最后加入 candidate-set Transformer reranker 和 z-score 融合。最终本地 50k/10k 验证集 NDCG@10 达到 0.7424。"),
            ("EB-NeRD 数据集的任务定义是什么？", "这是新闻推荐排序任务。给定一次曝光中的候选新闻列表，模型需要把用户会点击的新闻排到更靠前的位置。"),
            ("什么是 impression_id？为什么要按它分组？", "`impression_id` 表示一次曝光，也就是用户同一时刻看到的一组候选新闻。评估和训练都应关注同组候选的相对排序，所以 CatBoostRanker 用它作为 group_id。"),
            ("为什么要展开成 candidate-level 样本？", "原始日志一行是一组候选列表，模型需要给每篇候选新闻打分。因此要把 `article_ids_inview` 展开成多行，每行是一个候选 article，并用是否在 `article_ids_clicked` 中生成 target。"),
            ("完整 pipeline 是什么？", "原始 parquet -> 展开候选样本 -> 合并文章和历史特征 -> 训练 CatBoost/Transformer -> 输出 validation prediction -> 对多个模型分数做 z-score 融合 -> 按 impression 内排序计算指标。"),
            ("DIN、CatBoost、Transformer 分别承担什么角色？", "DIN 是 baseline，用 target-aware attention 建模用户历史；CatBoost 是主力排序模型，吃手工表格特征；Transformer 是 reranker，建模同一次曝光内候选之间的交互。"),
            ("最终结果是多少？", "CatBoost top3 ensemble 在本地 50k/10k 验证集上 NDCG@10 为 0.7329，融合两个 Transformer checkpoint 后提升到 0.7424。"),
            ("本地结果和官方榜单怎么对比？", "本地 NDCG@10 0.7424 接近官方论文披露的 Top Academic Team FeatureSalad nDCG@10 0.7466；官方 Top1 hidden-test nDCG@10 为 0.7985。由于评测集不同，不能声称官方排名。"),
            ("项目最核心的工作量是什么？", "核心是 candidate-level 特征工程和排序框架：包括新鲜度、趋势、用户历史兴趣、候选集内 rank/ratio，以及 CatBoost 和 Transformer 的互补融合。"),
            ("1 分钟怎么讲这个项目？", "这是一个新闻推荐组内排序项目。我把曝光日志展开成候选新闻级样本，构造新闻时效、热度趋势和用户兴趣匹配特征，用 CatBoostRanker 做主排序；再用 Transformer 建模同一候选集内部交互，最终通过 z-score blending 提升 NDCG@10。"),
        ],
    ),
    (
        "二、数据集与文件结构",
        [
            ("EB-NeRD 是什么数据集？", "EB-NeRD 是 Ekstra Bladet News Recommendation Dataset，用于新闻推荐排序。数据记录用户在一次曝光中看到的候选新闻、点击行为、历史阅读序列和文章内容元信息。"),
            ("这个数据集解决的核心问题是什么？", "核心是 impression-level 新闻排序：给定一个用户和一组候选新闻，模型要预测哪些新闻更可能被点击，并在同一组候选里排到前面。"),
            ("项目里主要用到哪些原始数据？", "主要用 `behaviors.parquet`、`history.parquet`、`articles.parquet`。此外可选使用 `contrastive_vector.parquet` 和 `image_embeddings.parquet` 做文章 embedding 相似度特征。"),
            ("behaviors.parquet 存什么？", "它是曝光日志。每一行表示一次 impression，包含 `impression_id`、`impression_time`、`user_id`、`article_ids_inview`、`article_ids_clicked`、设备、用户画像、阅读时长和滚动比例等。"),
            ("history.parquet 存什么？", "它是用户历史阅读序列，包含 `user_id`、历史阅读文章 `article_id_fixed`、历史曝光时间 `impression_time_fixed`、历史阅读时长和滚动比例等，用来构造用户兴趣特征。"),
            ("articles.parquet 存什么？", "它是文章元数据，包含 `article_id`、标题、正文、发布时间、类别、子类别、topics、实体、情感、是否 premium、全局浏览/曝光/阅读统计等。"),
            ("contrastive_vector 和 image_embeddings 是什么？", "它们是文章级预训练向量。`contrastive_vector` 偏文本/语义表示，`image_embeddings` 偏图片表示；项目里可用来计算候选文章与用户历史文章 embedding 的 cosine similarity。"),
            ("train、validation、test 分别有什么区别？", "train 用于训练，validation 有 label 可用于本地评估和调参；官方 test/hidden test 没有公开 label，只能提交预测到平台评估。"),
            ("demo 数据和 large 数据有什么区别？", "demo 数据规模小，适合跑通流程和调试；large 数据更接近正式任务规模，适合做主实验和指标对比。"),
            ("data/catboost_* 目录是什么？", "这些不是原始数据，而是 `build_catboost_dataset.py` 生成的 candidate-level 特征数据，通常包含 `train_ds.parquet`、`valid_ds.parquet` 和 `data_info.json`。"),
            ("data_info.json 有什么用？", "它记录训练脚本需要的 `feature_columns`、`categorical_columns`、`meta_columns`、`target_column` 以及构建参数，保证 CatBoost/Transformer 读取一致的特征集合。"),
            ("原始数据和建模数据最大的区别是什么？", "原始 `behaviors` 是一次曝光一行，里面候选文章是 list；建模数据是 candidate-level，一篇候选新闻一行，带 target 和大量特征。"),
            ("项目里的本地主实验数据规模是多少？", "主实验使用 50,000 个 train impressions 和 10,000 个 validation impressions，展开后约 550,966 条 train candidate rows 和 112,096 条 valid candidate rows。"),
            ("官方 testset 规模怎么讲？", "官方 testset 是千万级 impressions、约两亿级 candidate rows，远大于本地实验规模。因此本地结果用于可复现实验和方案验证，不能直接等同官方榜单排名。"),
            ("数据集中 label 是什么？", "展开到 candidate-level 后，`target=1` 表示该候选文章在本次 impression 中被点击，`target=0` 表示展示但未点击。"),
            ("为什么说这是排序数据而不是普通分类数据？", "因为用户是在同一个候选集合里选择点击，模型真正要优化的是组内相对顺序，而不是全局孤立判断一篇文章是否点击。"),
        ],
    ),
    (
        "三、数据与样本构建",
        [
            ("behaviors、history、articles 分别存什么？", "`behaviors` 是曝光日志，含候选和点击列表；`history` 是用户历史阅读序列；`articles` 是文章元数据，如标题、发布时间、类别、topics、热度统计等。"),
            ("article_ids_inview 和 article_ids_clicked 是什么？", "`article_ids_inview` 是一次曝光展示给用户的候选文章列表；`article_ids_clicked` 是用户在这些候选中实际点击的文章。"),
            ("target 怎么生成？", "展开每个候选 article 后，如果该 article 出现在 `article_ids_clicked` 中，target=1，否则 target=0。"),
            ("为什么候选数量不一样？", "不同页面、设备、推荐场景或召回结果会展示不同数量的候选新闻，所以每个 impression 下的候选列表天然是变长的。"),
            ("展开后会不会样本不均衡？", "会。一个 impression 通常只有少量点击，大部分候选是负样本，所以这是典型的排序/CTR 不均衡问题。"),
            ("训练集和验证集怎么切？", "项目使用 EB-NeRD 原始 train/validation split，并在本地固定抽取 50k train impressions 和 10k validation impressions 做可复现实验。"),
            ("哪些特征可能有 future information？", "如全局 `total_inviews`、`total_pageviews`、`total_read_time`，以及某些 future rolling trend 特征，可能包含当前曝光之后的信息。"),
            ("--drop-future-info 是干什么的？", "用于去掉可能带未来信息的文章全局热度特征，方便做更严格的消融对照。"),
            ("为什么保留 meta columns？", "`impression_id/article/user_id/impression_time` 等用于分组、排序、对齐预测和分析，不作为普通模型特征直接训练。"),
            ("test 没有 label 怎么评估？", "官方 test 只能提交预测到平台评估。本地开发阶段用 validation label 计算 AUC、avgAUC、MRR、NDCG 等指标。"),
        ],
    ),
    (
        "四、CatBoost / GBDT 排序模型",
        [
            ("为什么新闻推荐里 CatBoostRanker 有效？", "新闻推荐有强时效、冷启动和大量结构化统计信号。CatBoost 很擅长利用新鲜度、热度、位置、历史兴趣匹配等表格特征。"),
            ("为什么不用 CatBoostClassifier？", "Classifier 主要做点级点击预测，而任务核心是同一个 impression 内的组内排序；CatBoostRanker 可以利用 group_id 优化排序。"),
            ("group_id=impression_id 的作用是什么？", "它告诉模型哪些候选属于同一次曝光，排序 loss 会在组内比较候选新闻。"),
            ("YetiRank 是什么？", "YetiRank 是 CatBoost 的排序目标，用于学习组内相对顺序，比普通 logloss 更贴合推荐排序指标。"),
            ("CatBoost 怎么处理 categorical feature？", "CatBoost 原生支持类别特征，会使用目标统计等方式编码类别，不需要像神经网络那样手动 embedding。"),
            ("CatBoost 相比 LightGBM/XGBoost 有什么优势？", "CatBoost 对类别特征处理更方便，并且排序任务支持成熟；LightGBM 也可作为互补模型，后续可以加入 ensemble。"),
            ("CatBoost top3 是哪三个？", "分别是 sprint、user、rolling 三个 CatBoostRanker 分支，对应综合 sprint 特征包、用户-文章趋势、文章级 rolling trend。"),
            ("三者差异是什么？", "sprint 是最强综合特征包；user 更强调用户-文章重复曝光；rolling 更强调文章级多时间窗热度趋势。"),
            ("为什么 top3 融合能提升？", "它们特征侧重点不同，预测误差不完全一致，z-score 加权后能利用模型多样性提升组内排序。"),
            ("如果加 LightGBM 预期如何？", "可能有提升，因为 LightGBM 和 CatBoost 的树结构、类别处理和分数分布不同，可增加 ensemble 差异性。"),
        ],
    ),
    (
        "五、特征工程",
        [
            ("文章侧特征有哪些？", "包括文章发布时间、新鲜度、title/body 长度、图片数、topics 数、category/subcategory、sentiment、全局热度统计等。"),
            ("article_age_hours 为什么强？", "新闻价值高度依赖时效性。用户通常更偏好新近发布、正在变热的内容。"),
            ("如何平衡新鲜度和热度？", "通过同时构造文章年龄、全局热度、小时/5分钟趋势、rolling trend 和候选集内 rank/ratio，让模型自动学习权衡。"),
            ("in-view trend 是什么？", "统计文章在当前数据窗口内被曝光、被多少用户看到、阅读时长和候选位置等趋势信号。"),
            ("rolling trend 是什么？", "按时间窗统计文章过去/未来一定时间内的曝光和阅读趋势，如 5min、1h、24h。它捕捉新闻热度变化。"),
            ("user-article trend 是什么？", "统计同一用户是否多次看到同一篇文章，以及对应阅读时长、曝光次数和时间窗口趋势。"),
            ("history interest 怎么构造？", "从用户历史阅读文章聚合类别、topics、entity、阅读时长、scroll、最近窗口等，形成用户兴趣画像。"),
            ("hist_top_category_match 和 hist_last_category_match 区别？", "前者看候选类别是否等于用户历史最多类别，偏长期兴趣；后者看是否等于最近一次阅读类别，偏短期兴趣。"),
            ("Jaccard 相似度怎么计算？", "对候选文章 topics/subcategory/entity set 和用户历史 set 计算交集除以并集，衡量内容重合度。"),
            ("候选集内 rank/ratio 为什么有效？", "排序任务关心同组相对强弱。把特征转成组内排名和占比，可以直接提供候选之间的相对比较信息。"),
            ("position 特征为什么强？", "原始展示位置影响点击概率，也反映上游召回/排序系统的先验，模型可以学习位置偏差和候选质量信号。"),
            ("click prior 有什么风险？", "它统计历史阅读/点击先验，能提升文章/类别热度感知，但如果统计窗口不严格，可能有未来信息泄漏。"),
            ("TF-IDF/SVD 内容相似度为什么能提升？", "它们补充了候选文章内容与用户历史内容的匹配程度，尤其对冷启动文章有帮助。"),
            ("embedding cosine 为什么可能没提升？", "简单平均历史 embedding 可能过粗，且和已有 topics/category 特征重叠；缺少更强的序列或 item2item 建模时收益有限。"),
            ("继续提升特征会加什么？", "可以加更严格的时间窗统计、item2item 共现、OOF target encoding、文本语义向量、用户长期/短期兴趣分离和更多交叉特征。"),
        ],
    ),
    (
        "六、Transformer Reranker",
        [
            ("为什么 CatBoost 后还要加 Transformer？", "CatBoost 强在单行表格特征，但不会显式让同一候选集内的文章互相 attention。Transformer 可以建模候选之间的组内交互。"),
            ("这里的 token 是什么？", "一个 token 是同一次 impression 下的一篇候选新闻，而不是 NLP 中的词。"),
            ("为什么一个 impression 是一个 sequence？", "因为用户实际是在一次曝光的一组候选中选择点击，组内候选之间存在相对竞争关系。"),
            ("collate_impressions 做了什么？", "把不同长度的 impression 候选列表 padding 到 batch 内最长长度，并生成 mask 标记真实候选和 padding。"),
            ("padding 和 mask 的作用是什么？", "padding 让 batch 张量形状一致；mask 告诉 Transformer 和 loss 忽略补出来的空位置。"),
            ("numeric feature 怎么进入 Transformer？", "数值特征先做 LayerNorm，再通过 Linear 投影到 d_model 维，经过 GELU 和 Dropout 得到 numeric hidden。"),
            ("categorical embedding 怎么做？", "每个类别字段单独建 embedding 表，把字段 id 查成 d_model 向量，多字段 embedding 相加并 LayerNorm。"),
            ("为什么相加不是拼接？", "numeric、categorical、position 都描述同一个候选 token。相加符合经典 Transformer embedding 设计，保持维度固定且参数更少。"),
            ("d_model、n_heads、n_layers 是什么？", "默认 d_model=128，n_heads=4，所以每个 head_dim=32；n_layers=2 表示堆叠两层 TransformerEncoderLayer。"),
            ("Multi-Head Self-Attention 学什么？", "它学习同一 impression 内候选新闻之间的相互参考和相对强弱，比如兴趣匹配、热度、新鲜度和位置关系。"),
            ("Q/K/V 是什么？", "Query 表示当前 token 想找什么，Key 表示每个 token 是否值得被关注，Value 表示被关注时贡献的信息。生成 Q/K/V 的投影参数训练中学习。"),
            ("为什么 Q @ K^T 是 (B,H,L,L)？", "Q 是 (B,H,L,D)，K 转置最后两维后是 (B,H,D,L)，最后两维相乘得到每个 head 内的 token-to-token 矩阵 (L,L)。"),
            ("Residual Connection 有什么用？", "残差连接保留候选自身原始特征，同时叠加 attention/FFN 学到的新信息，使训练更稳定。"),
            ("LayerNorm、GELU、Dropout 分别干什么？", "LayerNorm 稳定尺度，GELU 提供非线性表达，Dropout 随机丢部分信号防过拟合。"),
            ("TransformerEncoderLayer 里有什么？", "主要包括 Multi-Head Self-Attention、Feed Forward Network、Residual Connection、LayerNorm 和 Dropout。"),
            ("listwise loss 怎么算？", "对同一 impression 内候选 scores 做 softmax，把点击候选的 label 归一化成 target distribution，最小化交叉熵。"),
            ("多个点击时 target distribution 怎么算？", "如果两个候选被点击，labels=[0,1,0,1]，positive_counts=2，则 target_distribution=[0,0.5,0,0.5]。"),
            ("BCE loss 是什么？", "Binary Cross Entropy 是点级二分类损失，对每个候选单独判断是否点击；这里作为辅助 loss，默认权重 0.15。"),
            ("为什么 Transformer 单模型不如 CatBoost，但融合更强？", "Transformer 单模型缺少树模型对手工趋势特征的强利用，但它提供候选集内部交互和不同分数分布，和 CatBoost 互补。"),
            ("候选数很长有什么问题？", "Self-Attention 复杂度是 O(L^2)，候选数越长计算和显存开销越大，需要截断、分块或更轻量 attention。"),
        ],
    ),
    (
        "七、Ensemble / 融合",
        [
            ("最终 ensemble 在哪里做？", "在 `tools/blend_catboost_predictions.py` 中做 prediction-level blending，而不是模型结构级融合。"),
            ("为什么做 prediction-level blending？", "实现简单，能融合 CatBoost 和 Transformer 这类异构模型，只需要它们输出对齐的 validation predictions。"),
            ("oldbest、tr5、tr10 是什么？", "oldbest 是 CatBoost top3 ensemble；tr5 是 5-epoch Transformer checkpoint；tr10 是 10-epoch Transformer checkpoint。"),
            ("为什么要 z-score 标准化？", "不同模型 prediction_score 尺度不同，直接相加不公平。z-score 把每个模型分数转成均值 0、标准差 1 的可比尺度。"),
            ("raw、rank、z-score 融合区别？", "raw 直接用原分数；rank 用组内/全局排名形式；z-score 保留分数相对幅度但消除尺度差异。最终使用 z-score。"),
            ("网格搜索权重怎么做？步长是多少？", "脚本枚举权重和为 1 的组合，最终 CatBoost+Transformer 融合使用 step=0.01，也就是 1% 粒度。"),
            ("为什么按 NDCG@10 选权重？", "任务目标是组内 top-k 排序，NDCG@10 直接衡量点击新闻在前 10 的排序质量，比 logloss 更贴近目标。"),
            ("最终融合权重是多少？", "oldbest=0.57，tr5=0.01，tr10=0.42。最终本地 NDCG@10 为 0.7424。"),
            ("为什么 tr5 权重很小？", "权重是 validation 网格搜索出来的，说明 5-epoch checkpoint 对最优融合贡献有限，10-epoch checkpoint 更互补。"),
            ("test 没有 label 时融合权重怎么定？", "先在 validation 上搜索并固定权重，再把同样权重应用到 test predictions，不能用 test label 调权。"),
        ],
    ),
    (
        "八、指标与评估",
        [
            ("AUC 和 avgAUC 区别？", "AUC 把所有 candidate 混在一起算全局正负排序；avgAUC 先按 impression 分组算 AUC，再对组取平均，更贴近推荐排序。"),
            ("为什么 AUC 比 avgAUC 高？", "全局 AUC 能利用跨 impression 的容易比较，而 avgAUC 只看组内排序，更严格也更贴近业务。"),
            ("MRR 表示什么？", "MRR 看第一个点击候选排在第几位，排名越靠前 MRR 越高。"),
            ("NDCG@5/@10 怎么算？", "按模型分数排序后，对前 K 位点击收益按位置折损求 DCG，再除以理想排序的 IDCG。"),
            ("为什么更关注 NDCG/MRR 而不是 logloss？", "新闻推荐最终关心点击文章是否排在前面；ranker score 也不是校准概率，所以 logloss 只是参考。"),
            ("CatBoostRanker score 能当点击概率吗？", "不能严格当概率。它是 ranking score，可过 sigmoid 做粗略诊断，但主要用于排序。"),
            ("local validation 和 hidden test 为什么不能直接比较？", "数据规模、采样、时间分布、候选集和 label 可见性不同，只能作为外部目标线对标，不能声称官方排名。"),
            ("0.7424 和 FeatureSalad 0.7466 怎么表述？", "应说本地验证 NDCG@10 0.7424，接近官方论文披露的 Top Academic Team hidden-test nDCG@10 0.7466，但不是同一评测集直接排名。"),
            ("线上 AUC 提升但 NDCG 下降怎么办？", "推荐场景优先看 top-k 排序和业务指标。若 NDCG 下降，需要分析组内排序、位置收益和线上 CTR/转化变化。"),
            ("离线和线上不一致怎么办？", "检查数据分布、曝光偏差、延迟、特征一致性和探索流量；最终以 A/B test 的 CTR、停留、留存等线上指标为准。"),
        ],
    ),
    (
        "九、DIN 与深度 CTR 模型延伸",
        [
            ("DIN 是什么？", "DIN 是 Deep Interest Network，用 target-aware attention 根据当前候选 item 动态聚合用户历史兴趣。"),
            ("target-aware attention 是什么？", "不是平均历史行为，而是用当前候选文章作为 query，关注历史中与它更相关的行为。"),
            ("DIN 为什么适合推荐？", "用户兴趣多样，DIN 能针对不同候选激活不同历史兴趣，比静态用户向量更灵活。"),
            ("为什么新闻冷启动下 DIN 可能不如 CatBoost 稳？", "新闻生命周期短，新 article_id 样本少，纯 ID embedding 难学充分；CatBoost 可直接利用新鲜度、类别、热度等结构化信号。"),
            ("DIN 和 DIEN 区别？", "DIN 建模候选相关的历史注意力；DIEN 进一步用序列模型刻画兴趣演化，更关注用户兴趣随时间变化。"),
            ("DeepFM 解决什么问题？", "DeepFM 同时学习 FM 的低阶特征交叉和 DNN 的高阶非线性交互，常用于 CTR 预估。"),
            ("Wide&Deep、DeepFM、DCN 区别？", "Wide&Deep 结合记忆和泛化；DeepFM 用 FM 自动学二阶交叉；DCN 用 Cross Network 显式建模特征交叉。"),
            ("FM 为什么能建模二阶交叉？", "FM 为每个特征学习隐向量，通过隐向量内积表示两个特征同时出现的交互强度。"),
            ("双塔模型适合召回还是排序？", "主要适合召回，因为用户塔和 item 塔可离线向量化并做 ANN 检索；精排通常会用更复杂交叉模型。"),
            ("如果把 DIN 加进 ensemble 怎么做？", "训练 DIN 或其他深度 CTR 模型输出 validation/test prediction，再和 CatBoost/Transformer 一样做 z-score 或 stacking 融合。"),
        ],
    ),
    (
        "十、搜广推系统设计",
        [
            ("完整推荐系统链路怎么设计？", "一般包括召回、粗排、精排、重排、规则/多样性控制、在线实验和监控。"),
            ("召回、粗排、精排、重排分别做什么？", "召回从海量内容取候选；粗排快速过滤；精排用复杂模型精细打分；重排处理多样性、规则和业务约束。"),
            ("你这个项目属于精排还是重排？", "CatBoostRanker 更像精排；candidate-set Transformer 由于建模同组候选交互，更接近重排/rerank。"),
            ("小红书内容推荐如何处理新笔记冷启动？", "利用内容理解特征、作者画像、主题标签、发布时间、相似内容、探索流量和实时反馈来补充缺少历史点击的问题。"),
            ("用户冷启动怎么做？", "用注册信息、设备/地域、主动选择兴趣、热门内容、探索策略和短期行为快速建立用户画像。"),
            ("如何做多样性和去重？", "重排阶段加入类目、作者、主题、相似内容去重和多样性约束，避免列表被单一主题占满。"),
            ("如何平衡相关性、新鲜度、热门度和探索？", "可在排序分中加入多目标特征和后处理约束，也可通过 bandit/探索流量动态平衡。"),
            ("搜索和推荐排序区别？", "搜索有显式 query，相关性更强；推荐无显式 query，更依赖用户兴趣、内容理解和上下文。"),
            ("广告 CTR/CVR 和内容推荐区别？", "广告更关注商业目标、预算、转化和约束；内容推荐更关注消费体验、停留、互动和多样性。"),
            ("高 QPS 下怎么压缩延迟？", "分层排序、特征缓存、模型蒸馏、批量推理、ANN 召回、轻量模型和异步特征更新。"),
        ],
    ),
    (
        "十一、风险、反思和优化方向",
        [
            ("项目最大不足是什么？", "本地训练规模和特征复杂度有限，没有做官方 hidden test 全量提交，也没有多折 OOF stacking 和更多异构模型。"),
            ("哪些特征可能泄漏？", "全局热度、future rolling trend、用验证窗口统计出的先验都可能包含未来信息，需要严格按时间构造。"),
            ("为什么没有全量训练？", "受本地算力、时间和内存限制，项目采用固定 50k/10k 本地样本做可复现实验。"),
            ("为什么没有多折 OOF stacking？", "OOF stacking 工程量更大，需要多折训练和严格避免泄漏；当前采用 validation blending 先验证模型互补性。"),
            ("为什么没引入 LightGBM？", "当前重点是 CatBoost 特征工程和 Transformer 互补。LightGBM 是后续很自然的异构 ensemble 方向。"),
            ("下一步怎么提升？", "全量数据训练、LightGBM/CatBoost 多模型融合、多折 OOF stacking、更强文本/图像 embedding、严格时间窗特征和在线 A/B 验证。"),
            ("上线怎么做 A/B test？", "将新模型与线上 baseline 随机分流，对比 CTR、阅读时长、互动率、留存、多样性和负反馈，并监控延迟和稳定性。"),
            ("如何监控模型漂移？", "监控特征分布、score 分布、点击率、类别流量、校准误差、线上指标和数据缺失率。"),
            ("某类新闻被过度推荐怎么办？", "在重排阶段加多样性和配额约束，或对重复类别/作者/主题做惩罚。"),
            ("最大的经验是什么？", "新闻推荐中，强表格特征和时效趋势非常关键；神经模型单独未必最强，但与树模型互补后能显著提升 top-k 排序。"),
        ],
    ),
    (
        "十二、Future Information / 数据泄漏追问",
        [
            ("这个项目有没有 future information 风险？", "有，需要诚实说明。文章全局热度、future rolling trend、整段 split 统计出的 prior 都可能包含当前曝光之后才知道的信息；它们适合离线方案复现和特征有效性验证，但不能原样用于严格线上实时推荐。"),
            ("哪些特征最容易被质疑为 future information？", "`total_inviews`、`total_pageviews`、`total_read_time`、`future_popularity_score` 属于文章全局热度统计；`article_roll_*_future_*` 和 `past_future_*` 明确包含未来窗口；click prior 或 exposure prior 若用整段 validation 统计，也可能穿越时间。"),
            ("哪些特征相对安全？", "文章发布时间、文章内容 metadata、候选位置、用户历史中当前样本之前的行为、以及严格只用 `impression_time` 之前数据构造的 past window trend 相对安全。"),
            ("--drop-future-info 是什么？", "它是数据构建脚本里的消融开关，用于去掉文章全局未来热度统计，如 `total_inviews/pageviews/read_time` 和 `future_popularity_score`，验证模型不依赖这类特征时的效果。"),
            ("future rolling trend 为什么有风险？", "因为它统计当前 impression 时间之后同一文章的曝光或阅读情况。线上实时预测时，模型不可能知道未来几分钟或几小时发生了什么。"),
            ("如果线上部署，趋势特征应该怎么改？", "所有 trend/prior 都要按 `impression_time` 做时间截断，只使用当前曝光之前的累计统计或 past rolling window；线上可通过 streaming counter 或 feature store 实时维护。"),
            ("click prior 怎么避免泄漏？", "不能用包含当前验证时刻之后的数据统计 prior。应在训练窗口内预先统计，或按时间顺序滚动累计，只把当前 impression 之前发生过的点击/阅读计入特征。"),
            ("validation 应该怎么设计更严格？", "采用 time-based split，并在构造验证特征时只使用验证样本时间点之前的数据；不能用整段 validation 反过来统计每个 article/category 的整体热度。"),
            ("如果面试官问 0.7424 是否有水分，怎么答？", "可以说：这个是固定本地离线验证指标，确实包含部分 transductive/future-style 热度信号，所以我不会把它包装成严格线上实时效果。这个实验主要验证特征工程、排序框架和模型融合思路；线上版需要改成时间因果特征，指标可能下降。"),
            ("怎么把这个风险讲成加分点？", "强调自己区分了离线复现增强特征和线上可用特征，做过 `drop-future-info` 消融，并明确知道生产系统要改成只用 past window、time-based validation 和实时特征统计。"),
        ],
    ),
]


def set_east_asia_font(obj, font_name: str = "Microsoft YaHei") -> None:
    element = obj._element
    r_pr = element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:eastAsia"), font_name)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in [("top", top), ("start", start), ("bottom", bottom), ("end", end)]:
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_table_width(table, widths_inches) -> None:
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), "9360")
    grid = tbl.find(qn("w:tblGrid"))
    if grid is None:
        grid = OxmlElement("w:tblGrid")
        tbl.insert(1, grid)
    for child in list(grid):
        grid.remove(child)
    for width in widths_inches:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(int(width * 1440)))
        grid.append(col)
    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            cell.width = Inches(widths_inches[idx])
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.first_child_found_in("w:tcW")
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:type"), "dxa")
            tc_w.set(qn("w:w"), str(int(widths_inches[idx] * 1440)))


def style_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    set_east_asia_font(normal)
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    for style_name, size, color, before, after in [
        ("Heading 1", 16, "2E74B5", 18, 10),
        ("Heading 2", 13, "2E74B5", 14, 7),
        ("Heading 3", 12, "1F4D78", 10, 5),
    ]:
        style = doc.styles[style_name]
        style.font.name = "Calibri"
        set_east_asia_font(style)
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True


def add_title(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("RecSys 2024 新闻推荐项目面试 Q&A 速记")
    run.bold = True
    run.font.size = Pt(20)
    run.font.color.rgb = RGBColor.from_string("0B2545")
    run.font.name = "Calibri"
    set_east_asia_font(run)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(10)
    r = subtitle.add_run("覆盖项目总览、CatBoost、特征工程、Transformer、融合、指标与搜广推延伸")
    r.font.size = Pt(10)
    r.font.color.rgb = RGBColor.from_string("555555")
    set_east_asia_font(r)


def add_overview(doc: Document) -> None:
    doc.add_heading("使用方式", level=1)
    items = [
        "每题按 1-3 句短答准备，面试时先给结论，再按追问展开。",
        "核心数字：CatBoost top3 NDCG@10 0.7329；CatBoost + Transformer blend NDCG@10 0.7424。",
        "对标口径：本地 50k/10k 验证结果接近官方披露 Top Academic Team FeatureSalad nDCG@10 0.7466，但不是官方 hidden-test 排名。",
    ]
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(4)
        p.add_run(item)


def add_section(doc: Document, title: str, qa_items: list[tuple[str, str]]) -> None:
    doc.add_heading(title, level=1)
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.autofit = False
    hdr = table.rows[0].cells
    hdr[0].text = "问题"
    hdr[1].text = "短答"
    for cell in hdr:
        set_cell_shading(cell, "E8EEF5")
        set_cell_margins(cell)
        for p in cell.paragraphs:
            for run in p.runs:
                run.bold = True
                run.font.color.rgb = RGBColor.from_string("0B2545")
                set_east_asia_font(run)
    for question, answer in qa_items:
        row = table.add_row().cells
        row[0].text = question
        row[1].text = answer
        for cell in row:
            set_cell_margins(cell)
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.line_spacing = 1.2
                for run in p.runs:
                    run.font.size = Pt(9.5)
                    set_east_asia_font(run)
        for p in row[0].paragraphs:
            for run in p.runs:
                run.bold = True
                run.font.color.rgb = RGBColor.from_string("1F4D78")
    set_table_width(table, [2.05, 4.45])


def add_footer(doc: Document) -> None:
    section = doc.sections[0]
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.text = "RecSys 2024 EB-NeRD 项目复习稿"
    for run in footer.runs:
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor.from_string("777777")


def main() -> None:
    doc = Document()
    style_document(doc)
    add_title(doc)
    add_overview(doc)
    for title, items in SECTIONS:
        add_section(doc, title, items)
    add_footer(doc)
    doc.save(OUTPUT)
    print(f"Wrote {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
