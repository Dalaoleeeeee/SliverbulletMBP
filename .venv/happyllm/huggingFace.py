# ======================================================================
# 依赖导入
# ======================================================================
import os
import sys
import json
import logging
import torch
import transformers
import datasets
from dataclasses import dataclass, field
from typing import Optional, List, Dict
from itertools import chain

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    TrainingArguments,
    Trainer,
    default_data_collator,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint
from datasets import load_dataset
from torch.utils.data import Dataset
from tqdm import tqdm

# swanlab 是可选的实验追踪工具，没安装也不影响训练
try:
    import swanlab
except ImportError:
    swanlab = None

logger = logging.getLogger(__name__)


# ======================================================================
# Part 1: 简单预训练演示（CLM，直接续写文本，无对话格式）
# 这里展示了最基础的语言模型训练流程，数据不需要对话格式。
# ======================================================================

# model_path = "/Users/dalaolee/SliverBullet/data/Qwen2.5-1.5B"

# tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# # MPS（Apple Silicon）在 PyTorch < 2.4 不支持 bf16，只能用 float32
# # CUDA 用 bf16 节省显存，CPU/MPS 兜底用 float32
# _device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
# _dtype = torch.bfloat16 if _device == "cuda" else torch.bfloat16

# model = AutoModelForCausalLM.from_pretrained(
#     model_path, trust_remote_code=True, torch_dtype=_dtype
# )

# ds = load_dataset(
#     "json", data_files="/Users/dalaolee/SliverBullet/data/seq_monkey_datawhale.jsonl"
# )

# # 只取前 3000 条，加快调试速度
# ds["train"] = ds["train"].select(range(3000))
# print(ds["train"][0])

# column_names = ds["train"].column_names


# def tokenize_function(examples):
#     """把原始文本转成 token id，batched=True 时 examples["text"] 是一个列表。"""
#     output = tokenizer([item for item in examples["text"]])
#     return output


# tokenized_datasets = ds.map(
#     tokenize_function,
#     batched=True,
#     num_proc=1,
#     remove_columns=column_names,
#     load_from_cache_file=False,
#     desc="Running tokenizer on dataset",
# )

# # 把所有 token 拼成长序列后按 block_size 切块，充分利用每条样本
# block_size = 512


# def group_texts(examples):
#     """将多条文本拼接后均匀切块，避免短文本浪费计算。"""
#     concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
#     total_length = len(concatenated_examples[list(examples.keys())[0]])
#     if total_length >= block_size:
#         total_length = (total_length // block_size) * block_size
#     result = {
#         k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
#         for k, t in concatenated_examples.items()
#     }
#     # CLM 中 labels 与 input_ids 相同，模型预测下一个 token
#     result["labels"] = result["input_ids"].copy()
#     return result


# lm_datasets = tokenized_datasets.map(
#     group_texts,
#     batched=True,
#     num_proc=1,
#     load_from_cache_file=False,
#     desc=f"Grouping texts in chunks of {block_size}",
# )
# train_dataset = lm_datasets["train"]

# training_args_simple = TrainingArguments(
#     output_dir="output",
#     per_device_train_batch_size=1,
#     gradient_accumulation_steps=4,   # 累积 4 步等效 batch_size=4
#     optim="adafactor",
#     logging_steps=5,
#     num_train_epochs=1,
#     max_steps=80,                    # 调试时只跑 80 步
#     save_steps=9999,
#     learning_rate=1e-4,
#     gradient_checkpointing=True,     # 以重算换显存
# )

# trainer_simple = Trainer(
#     model=model,
#     args=training_args_simple,
#     train_dataset=train_dataset,
#     eval_dataset=None,
#     processing_class=tokenizer,
#     data_collator=default_data_collator,
# )

# trainer_simple.train()  # 取消注释即可运行 Part 1 的预训练演示


# ======================================================================
# Part 2: SFT 有监督微调核心逻辑
#
# SFT 与预训练的本质区别：
#   - 数据格式：多轮对话（system / human / assistant 交替）
#   - Loss 掩码：只对 assistant 的回复计算 loss，user/system 部分用 -100 填充
#   - 目的：让模型学会按照指令给出回答，而不是随机续写
#
# ChatML 对话格式示例：
#   <|im_start|>system
#   You are a helpful assistant.<|im_end|>
#   <|im_start|>human
#   你好<|im_end|>
#   <|im_start|>assistant
#   你好！有什么可以帮你的？<|im_end|>
# ======================================================================

# system 提示词，告知模型扮演的角色
SYSTEM_MESSAGE = "You are a helpful assistant."

# 角色名 -> ChatML 开头 token 的映射
# MiniMind 数据格式用 "user"，而非旧版的 "human"
ROLES = {
    "user":      "<|im_start|>user",
    "assistant": "<|im_start|>assistant",
}

# CrossEntropyLoss 默认对 label=-100 的位置不计算 loss
IGNORE_TOKEN_ID = -100


def preprocess(
    sources: List[List[Dict]], tokenizer: AutoTokenizer, max_len: int
) -> Dict:
    """
    将原始对话列表转换为训练张量。

    参数：
        sources   : 每条样本是一个对话列表，格式 [{"from": "human", "value": "..."}, ...]
        tokenizer : 用于编码文本的 tokenizer
        max_len   : 最大序列长度，超出截断，不足 pad

    返回：
        {
            "input_ids":      (N, max_len) 完整对话的 token id
            "labels":         (N, max_len) 只有 assistant 回复处有真实 id，其余为 -100
            "attention_mask": (N, max_len) 非 pad 位置为 1
        }
    """
    # 获取特殊 token 的 id 列表（注意是列表，不是单个整数）
    im_start   = tokenizer("<|im_start|>").input_ids   # 消息开始
    im_end     = tokenizer("<|im_end|>").input_ids     # 消息结束
    nl_tokens  = tokenizer("\n").input_ids             # 换行
    _system    = tokenizer("system").input_ids + nl_tokens

    input_ids_list, targets_list = [], []

    for i in tqdm(range(len(sources))):
        source = sources[i]

        # 过滤掉不以 user 开头的对话（格式异常）
        # MiniMind 格式字段名：role / content（旧版是 from / value）
        if source[0]["role"] != "user":
            source = source[1:]

        input_id, target = [], []

        # ── system 消息 ──────────────────────────────────────────────
        # 格式：<|im_start|>system\n{SYSTEM_MESSAGE}<|im_end|>\n
        system_tokens = (
            im_start
            + _system
            + tokenizer(SYSTEM_MESSAGE).input_ids
            + im_end
            + nl_tokens
        )
        input_id += system_tokens
        # system 部分全部 mask，不计算 loss
        target += im_start + [IGNORE_TOKEN_ID] * (len(system_tokens) - 3) + im_end + nl_tokens
        assert len(input_id) == len(target)

        # ── 逐句处理对话轮次 ─────────────────────────────────────────
        for sentence in source:
            role = ROLES[sentence["role"]]      # "role" 字段（MiniMind 格式）

            # 每条消息格式：{role}\n{内容}<|im_end|>\n
            _input_id = (
                tokenizer(role).input_ids
                + nl_tokens
                + tokenizer(sentence["content"]).input_ids   # "content" 字段（MiniMind 格式）
                + im_end
                + nl_tokens
            )
            input_id += _input_id

            if sentence["role"] == "user":
                # user 消息：全部 mask，模型不需要学习如何提问
                _target = (
                    im_start
                    + [IGNORE_TOKEN_ID] * (len(_input_id) - 3)
                    + im_end
                    + nl_tokens
                )
            elif sentence["role"] == "assistant":
                # assistant 消息：role token 仍 mask，只有回复正文参与 loss
                role_len = len(tokenizer(role).input_ids)
                _target = (
                    im_start
                    + [IGNORE_TOKEN_ID] * role_len
                    + _input_id[role_len + 1 : -2]   # 正文部分（跳过 nl，去掉末尾 im_end+nl）
                    + im_end
                    + nl_tokens
                )
            else:
                raise NotImplementedError(f"未知角色: {role}")

            target += _target

        assert len(input_id) == len(target)

        # ── Padding / 截断到 max_len ─────────────────────────────────
        input_id += [tokenizer.pad_token_id] * (max_len - len(input_id))
        target   += [IGNORE_TOKEN_ID]        * (max_len - len(target))
        input_ids_list.append(input_id[:max_len])
        targets_list.append(target[:max_len])

    input_ids_tensor = torch.tensor(input_ids_list)
    targets_tensor   = torch.tensor(targets_list)

    return dict(
        input_ids=input_ids_tensor,
        labels=targets_tensor,
        # pad token 处 attention mask 为 0，模型不关注这些位置
        attention_mask=input_ids_tensor.ne(tokenizer.pad_token_id),
    )


class SupervisedDataset(Dataset):
    """封装预处理后的 SFT 数据，供 Trainer 读取。"""

    def __init__(self, raw_data: List[Dict], tokenizer: AutoTokenizer, max_len: int):
        super(SupervisedDataset, self).__init__()
        # 每条样本的 conversations 字段是一个对话列表
        sources = [example["conversations"] for example in raw_data]
        data_dict = preprocess(sources, tokenizer, max_len)

        self.input_ids      = data_dict["input_ids"]
        self.labels         = data_dict["labels"]
        self.attention_mask = data_dict["attention_mask"]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        return dict(
            input_ids=self.input_ids[i],
            labels=self.labels[i],
            attention_mask=self.attention_mask[i],
        )


# ======================================================================
# Part 3: 超参数类（用 @dataclass + HfArgumentParser 从命令行解析参数）
# ======================================================================

@dataclass
class ModelArguments:
    """模型路径与格式相关参数。"""

    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "后训练使用，为预训练模型参数地址"},
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "预训练使用，Config 文件地址"}
    )
    tokenizer_name: Optional[str] = field(
        default=None, metadata={"help": "预训练 Tokenizer 地址"}
    )
    torch_dtype: Optional[str] = field(
        default=None,
        metadata={
            "help": "模型训练使用的数据类型，推荐 bfloat16",
            "choices": ["auto", "bfloat16", "float16", "float32"],
        },
    )


@dataclass
class DataTrainingArguments:
    """训练数据路径与处理参数。"""

    train_files: Optional[List[str]] = field(
        default=None, metadata={"help": "训练数据路径"}
    )
    block_size: Optional[int] = field(
        default=None,
        metadata={"help": "设置的文本块长度"},
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "预处理使用线程数"},
    )


# ======================================================================
# Part 4: SFT 训练主流程
# ======================================================================

# 从命令行解析三类参数：模型 / 数据 / 训练
parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
model_args, data_args, training_args = parser.parse_args_into_dataclasses()

# 初始化实验追踪（可选）
if swanlab is not None:
    swanlab.init(project="sft", experiment_name="qwen-1.5b")
else:
    print("SwanLab 未安装，跳过 swanlab.init()")

# 配置日志格式
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
transformers.utils.logging.set_verbosity_info()
log_level = training_args.get_process_log_level()
logger.setLevel(log_level)
datasets.utils.logging.set_verbosity(log_level)
transformers.utils.logging.set_verbosity(log_level)
transformers.utils.logging.enable_default_handler()
transformers.utils.logging.enable_explicit_format()

logger.warning(
    f"Process rank: {training_args.local_rank}, device: {training_args.device}, "
    f"n_gpu: {training_args.n_gpu}, "
    f"distributed training: {bool(training_args.local_rank != -1)}, "
    f"16-bits training: {training_args.fp16}"
)
logger.info(f"Training/evaluation parameters {training_args}")

# 检查是否存在可以续训的 checkpoint
last_checkpoint = None
if os.path.isdir(training_args.output_dir):
    last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
        raise ValueError(f"输出路径 ({training_args.output_dir}) 已有文件但无 checkpoint，请清空或换路径")
    elif last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"从 {last_checkpoint} 恢复训练")

# 固定随机数种子，保证实验可复现
set_seed(training_args.seed)

# 加载预训练模型
logger.warning("加载预训练模型")
logger.info(f"模型参数地址：{model_args.model_name_or_path}")
# MPS (Apple Silicon) 从 PyTorch 2.4 起支持 bf16，CPU 只能 float32
_dtype = torch.bfloat16 if torch.cuda.is_available() or torch.backends.mps.is_available() else torch.float32
model = AutoModelForCausalLM.from_pretrained(
    model_args.model_name_or_path, trust_remote_code=True, torch_dtype=_dtype
)
n_params = sum({p.data_ptr(): p.numel() for p in model.parameters()}.values())
logger.info(f"模型参数量 = {n_params / 2**20:.2f}M")

# 加载 tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
logger.info("完成 tokenizer 加载")

# 加载微调数据（MiniMind sft_mini_512.jsonl）
# 每行格式：{"conversations": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
# 兼容 HfArgumentParser 可能返回的 str / list[str]
train_file_path = data_args.train_files[0] if isinstance(data_args.train_files, list) else data_args.train_files
with open(train_file_path) as f:
    lst = [json.loads(line) for line in f.readlines()[:10000]]
logger.info(f"训练集地址：{train_file_path}")
logger.info(f"训练样本总数：{len(lst)}")

# 构建 SFT 数据集（内部调用 preprocess 进行 token 化和 label 掩码）
train_dataset = SupervisedDataset(lst, tokenizer=tokenizer, max_len=512)

logger.info("初始化 Trainer")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    tokenizer=tokenizer,
)

# 判断是否从 checkpoint 续训
checkpoint = None
if training_args.resume_from_checkpoint is not None:
    checkpoint = training_args.resume_from_checkpoint
elif last_checkpoint is not None:
    checkpoint = last_checkpoint

logger.info("开始训练")
train_result = trainer.train(resume_from_checkpoint=checkpoint)
trainer.save_model()
