"""
首次启动时会自动下载 `openai/gsm8k`，并使用本地 Hugging Face 缓存。

原始 GSM8K：
{    "question": "...",    "answer": "推理过程...\n#### 72"}



不同训练方法需要不同的数据组织形式。
方法	需要的数据结构	GSM8K 转换方式
SFT	Prompt + Completion	Question + Answer
DPO	Prompt + Chosen + Rejected	构造回答偏好对
PPO	Prompt + Reward	Question + 模型生成回答 + Reward
GRPO	Prompt + Group Responses + Rewards	Question + 多次采样 + 奖励
RLVR	Prompt + Verifiable Reward	Question + 答案验证器

例如，SFT 可以这样转换：
def process_sft(sample):    return {        "prompt": sample["question"],        "completion": sample["answer"]    }sft_dataset = train_dataset.map(process_sft)print(sft_dataset[0])



GRPO 则不需要把原始答案直接作为模型的监督 Completion，而是将问题作为 Prompt：
def process_grpo(sample):    return {        "prompt": sample["question"]    }grpo_dataset = train_dataset.map(process_grpo)



之后由模型针对每个 Prompt 生成多条回答，再由 Reward Function 进行评分。
"""

from datasets import load_dataset


# 1. Load
dataset = load_dataset("openai/gsm8k", "main")


# 2. Split
print("=== Dataset Overview ===")
# 查看有哪些 Split
print(dataset.keys())
# 查看每个 Split 的样本数量
for split, ds in dataset.items():
    print(split, len(ds))


# 3. Features
train = dataset["train"]
print("\n=== Features ===")
# 查看基本信息
print(train)
# 查看每个字段的数据类型
print(train.features)
# 查看字段名称
print(train.column_names)


# 4. Sample
print("\n=== Sample ===")
# 查看第一条数据
sample = train[0]
print(sample)
# 查看前 10 条
print(train.select(range(10)))


# 5. Extract final answer
answer = sample["answer"]
reasoning, final_answer = answer.rsplit("####", 1)

print("\n=== Parsed Answer ===")
print("Reasoning:", reasoning.strip())
print("Final Answer:", final_answer.strip())


# 6. Dataset statistics
print("\n=== Statistics ===")
print("Rows:", train.num_rows)
print("Columns:", train.num_columns)


# 7. 转成 Pandas DataFrame
df = train.to_pandas()

print(df.head())
print(df.info())