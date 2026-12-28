"""意图分类和对比学习的公开教学样本。不同划分不共享主题或问题模板。"""

LABELS = ("解释概念", "比较方法", "运行实验", "练习自测")
TOPICS = {
    "train": [
        ("词袋模型","词向量"), ("精确率","召回率"), ("交叉熵","均方误差"),
        ("词干提取","词形还原"), ("字级切分","词级切分"), ("实体识别","文本分类"),
        ("训练集","验证集"), ("贪心解码","束搜索"), ("余弦相似度","欧氏距离"),
        ("卷积网络","循环网络"), ("梯度下降","随机梯度下降"), ("正则化","早停"),
    ],
    "valid": [
        ("F1 分数","准确率"), ("稀疏检索","稠密检索"), ("最大池化","平均池化"),
        ("主成分分析","线性判别分析")
    ],
    "test": [
        ("子词分词","字符分词"), ("自注意力","交叉注意力"), ("检索增强生成","微调"),
        ("提示学习","上下文学习"), ("语义匹配","关键词匹配"), ("对比学习","监督学习")
    ]
}
TEMPLATES = {
    "train": (
        ["什么是{a}？", "请解释一下{a}的原理", "{a}是怎么工作的，举个例子", "我不懂{a}，能从直觉讲到公式吗？",
         "我听说了{a}和{b}，先给我讲讲前者。", "能用通俗的语言说明{a}吗？"],
        ["{a}和{b}有什么区别？", "比较{a}和{b}", "在{a}和{b}之间应该怎么选？", "{a}相比其他做法的优缺点是什么？",
         "请对比{a}与{b}的适用场景", "把{a}和{b}放在一起分析异同。"],
        ["请运行{a}实验给我看", "拿一组数据演示一下{a}", "帮我算一个{a}的具体例子", "把{a}和{b}跑一遍，展示输出",
         "我想动手试试{a}，现在开始实验", "执行一次{a}，观察真实结果"],
        ["出一道{a}练习题", "考考我{a}掌握得怎么样", "针对{a}和{b}做个测验", "我想自测一下{a}，别告诉我答案",
         "给我一个关于{a}的训练题", "我学完{a}了，现在想做题"]
    ),
    "valid": (
        ["介绍一下{a}", "我想弄清楚{a}的定义。", "解释{a}，不用写代码。"],
        ["{a}与{b}有何不同？", "哪种方法更合适，{a}还是{b}？", "分析一下{a}的利弊。"],
        ["实际操作一次{a}吧", "用数据展示{a}的效果", "帮我做一个{a}实验。"],
        ["给我两道{a}题目。", "检查一下我对{a}的理解", "开始{a}测试，先不要给出解答"]
    ),
    "test": (
        ["{a}为什么有用？", "请把{a}的机制讲清楚。", "阅读论文碰到了{a}，这个概念是什么意思？"],
        ["{a}跟{b}差别在哪？", "怎样区分{b}与{a}？", "选择{a}而放弃{b}有什么取舍？"],
        ["能否现场演示{a}？", "我希望看到{a}在小样本上的运行结果。", "用手头的数据跑一次{a}。"],
        ["我来尝试解一道{a}的题。", "请用一个问题检验我对{a}的掌握程度。", "关于{a}，你出题我回答。"]
    ),
}


def examples(split):
    return [
        (template.format(a=a,b=b),label,topic)
        for topic,(a,b) in enumerate(TOPICS[split])
        for label,patterns in enumerate(TEMPLATES[split])
        for template in patterns
    ]


def validate_splits():
    texts, concepts, templates = set(),set(),set()
    for split in TOPICS:
        new = {item[0] for item in examples(split)}
        new_concepts = {t for pair in TOPICS[split] for t in pair}
        new_templates = {t for group in TEMPLATES[split] for t in group}
        if (texts & new or concepts & new_concepts or templates & new_templates or
                len(new) != len(examples(split))):
            raise ValueError("训练、验证或测试样本重复。")
        texts |= new
        concepts |= new_concepts
        templates |= new_templates
