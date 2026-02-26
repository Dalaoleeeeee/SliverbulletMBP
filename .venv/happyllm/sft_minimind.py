"""
SFT 有监督微调 — MiniMind 数据集 × Transformers Trainer 风格
=============================================================

数据集   : MiniMind sft_mini_512.jsonl
           {"conversations": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
模型     : MiniMind2-small (26M, 推荐，Mac 可完整跑通)
           或 Qwen2.5-1.5B（已下载，改 MODEL_PATH 即可）
运行方式 :
    python sft_minimind.py               # 普通 SFT
    python sft_minimind.py --use_lora 1  # LoRA 微调

数据集下载（择一）:
    # ModelScope（国内推荐）
    pip install modelscope
    python -c "from modelscope.hub.file_download import model_file_download; \
        model_file_download('gongjy/minimind_dataset', 'sft_mini_512.jsonl', \
        local_dir='./data/minimind')"

    # HuggingFace
    huggingface-cli download jingyaogong/minimind_dataset sft_mini_512.jsonl \
        --local-dir ./data/minimind

MiniMind2 模型下载（26M，Mac 首选）:
    git clone https://huggingface.co/jingyaogong/MiniMind2 ./data/MiniMind2
    # 或 ModelScope
    git clone https://www.modelscope.cn/models/gongjy/MiniMind2 ./data/MiniMind2
"""

import os
import sys
import argparse
import logging
import torch
from typing import Dict, List, Optional

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from datasets import load_dataset
from torch.utils.data import Dataset

try:
    from peft import LoraConfig, get_peft_model, TaskType
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

try:
    import swanlab
except ImportError:
    swanlab = None

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ======================================================================
# 路径配置（按需修改）
# ======================================================================

# 已下载的 Qwen2.5-1.5B
MODEL_PATH = "./data/Qwen2.5-1.5B"

DATA_PATH  = "./data/minimind/sft_mini_512.jsonl"
OUTPUT_DIR = "./output/sft_minimind"


# ======================================================================
# SFT 数据集
#
# 核心思路（对应 Happy-LLM 第六章的 label masking）：
#   1. 用 apply_chat_template 把对话列表渲染成模型能理解的文本
#      例：<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\nHi<|im_end|>\n
#   2. 对整段文本做 tokenize，得到 input_ids
#   3. 构造 labels：只有 assistant 回复的 token 保留真实 id，
#      其余位置（user/system/padding）全部填 -100
#      → CrossEntropyLoss 只对 -100 以外的位置计算梯度
# ======================================================================

class MiniMindSFTDataset(Dataset):
    """
    加载 MiniMind sft_mini_512.jsonl，按 ChatML 格式 tokenize，
    并生成只在 assistant 回复处有效的 labels。
    """

    def __init__(self, jsonl_path: str, tokenizer, max_length: int = 512):
        super().__init__()
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.samples    = load_dataset("json", data_files=jsonl_path, split="train")

        # MiniMind/Qwen 的 assistant 块以 <bos>assistant\n 开头、<eos>\n 结尾
        # 找到这两个序列的 token id 后，就能在 input_ids 里定位 assistant 回复位置
        bos = tokenizer.bos_token or "<|im_start|>"
        eos = tokenizer.eos_token or "<|im_end|>"
        self.bos_ids = tokenizer(f"{bos}assistant\n",  add_special_tokens=False).input_ids
        self.eos_ids = tokenizer(f"{eos}\n",            add_special_tokens=False).input_ids

        logger.info(f"数据集加载完成，共 {len(self.samples)} 条样本")
        logger.info(f"assistant bos token ids: {self.bos_ids}")
        logger.info(f"assistant eos token ids: {self.eos_ids}")

    def __len__(self) -> int:
        return len(self.samples)

    def _generate_labels(self, input_ids: List[int]) -> List[int]:
        """
        在 input_ids 里扫描 assistant 块，把那部分的 label 设为真实 token id，
        其余全设为 -100。

        示例（简化版 token 序列）：
            [user_tok, ..., bos, assistant, \\n, "Hi", eos, \\n, pad, pad]
                                 ↑ bos_ids                ↑ eos_ids
            labels:         [-100, ..., -100, -100, -100, "Hi", eos, \\n, -100, -100]
                                                                ↑ 这部分才算 loss
        """
        labels = [-100] * len(input_ids)
        i = 0
        while i < len(input_ids):
            # 匹配 bos_ids
            if input_ids[i : i + len(self.bos_ids)] == self.bos_ids:
                start = i + len(self.bos_ids)   # assistant 正文起始位置
                end   = start
                # 向后找 eos_ids
                while end < len(input_ids):
                    if input_ids[end : end + len(self.eos_ids)] == self.eos_ids:
                        break
                    end += 1
                # [start, end + len(eos_ids)) 范围内的 token 参与 loss
                for j in range(start, min(end + len(self.eos_ids), self.max_length)):
                    labels[j] = input_ids[j]
                i = end + len(self.eos_ids)
            else:
                i += 1
        return labels

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        conversations = self.samples[index]["conversations"]

        # apply_chat_template：tokenizer 内置的模板，把对话列表渲染成文本
        # add_generation_prompt=False → 不在末尾加 assistant 开头（训练时不需要）
        prompt = self.tokenizer.apply_chat_template(
            conversations,
            tokenize=False,
            add_generation_prompt=False,
        )

        # tokenize，超长截断
        input_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        input_ids = input_ids[: self.max_length]

        # padding 到 max_length
        pad_len   = self.max_length - len(input_ids)
        input_ids = input_ids + [self.tokenizer.pad_token_id] * pad_len

        # 生成 labels（只有 assistant 回复处有效）
        labels = self._generate_labels(input_ids)

        return {
            "input_ids":      torch.tensor(input_ids, dtype=torch.long),
            "labels":         torch.tensor(labels,    dtype=torch.long),
            # attention_mask：pad 位置为 0
            "attention_mask": torch.tensor(
                [0 if t == self.tokenizer.pad_token_id else 1 for t in input_ids],
                dtype=torch.long,
            ),
        }


# ======================================================================
# LoRA 配置（可选，需要 pip install peft）
# ======================================================================

def apply_lora(model, rank: int = 8):
    """
    在模型的 q_proj / v_proj 上挂 LoRA adapter。
    只训练这两个低秩矩阵，其余参数冻结，大幅减少显存和计算量。

    参数量对比（以 MiniMind2 26M 为例）：
        全参 SFT  → 训练 26M 参数
        LoRA r=8  → 只训练 ~0.1M 参数（约 0.4%）
    """
    if not PEFT_AVAILABLE:
        raise ImportError("请先安装 peft：pip install peft")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,                          # LoRA 秩，越大容量越强但参数越多
        lora_alpha=rank * 2,             # 缩放系数，通常设为 r 的 2 倍
        target_modules=["q_proj", "v_proj"],  # 只改 attention 的 Q/V 投影
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()   # 打印可训练参数比例
    return model


# ======================================================================
# 主流程
# ======================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path",  default=MODEL_PATH)
    parser.add_argument("--data_path",   default=DATA_PATH)
    parser.add_argument("--output_dir",  default=OUTPUT_DIR)
    parser.add_argument("--max_seq_len", type=int,   default=256,   help="Qwen2.5 压缩率高，sft_mini_512 数据 256 token 已足够")
    parser.add_argument("--batch_size",  type=int,   default=1,     help="Mac CPU 内存有限，设 1")
    parser.add_argument("--grad_accum",  type=int,   default=8,     help="梯度累积步数，等效 batch = 1×8 = 8")
    parser.add_argument("--epochs",      type=int,   default=2)
    parser.add_argument("--max_steps",   type=int,   default=-1,    help="调试时设为 100，快速验证流程")
    parser.add_argument("--lr",          type=float, default=1e-5,  help="SFT 学习率通常比预训练小 10 倍")
    parser.add_argument("--use_lora",    type=int,   default=0,     help="1=LoRA 微调，0=全参 SFT")
    parser.add_argument("--lora_rank",   type=int,   default=8)
    parser.add_argument("--max_samples", type=int,   default=-1,    help="调试时只取前 N 条，-1=全部")
    args = parser.parse_args()

    # ── 设备检测 ─────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"       # Apple Silicon GPU
    else:
        device = "cpu"
    logger.info(f"使用设备: {device}")

    # ── 加载模型和 tokenizer ──────────────────────────────────────────
    logger.info(f"加载模型: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    # 确保 pad_token 存在（部分模型没有，用 eos 代替）
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=dtype,
    )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"模型参数量: {n_params / 1e6:.1f}M")

    # ── 可选：LoRA ───────────────────────────────────────────────────
    mode_tag = "lora" if args.use_lora else "sft"
    if args.use_lora:
        logger.info(f"启用 LoRA (rank={args.lora_rank})")
        model = apply_lora(model, rank=args.lora_rank)

    # ── 数据集 ────────────────────────────────────────────────────────
    logger.info(f"加载数据集: {args.data_path}")
    train_dataset = MiniMindSFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)

    # 调试模式：只取前 N 条
    if args.max_samples > 0:
        from torch.utils.data import Subset
        train_dataset = Subset(train_dataset, range(min(args.max_samples, len(train_dataset))))
        logger.info(f"调试模式：只使用前 {len(train_dataset)} 条数据")

    # ── 实验追踪（可选）─────────────────────────────────────────────
    if swanlab is not None:
        swanlab.init(
            project="minimind-sft",
            experiment_name=f"{mode_tag}-{n_params/1e6:.0f}M",
        )

    # ── TrainingArguments ────────────────────────────────────────────
    # Mac 上的注意事项：
    #   - fp16=False（Mac MPS 不稳定支持 fp16）
    #   - bf16=True 仅 Apple Silicon 支持
    #   - gradient_checkpointing 能省内存，代价是速度稍慢
    use_bf16 = (device in ("cuda", "mps"))
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,                       # -1 = 不限制
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,    # 等效 batch = 2×4 = 8
        learning_rate=args.lr,
        lr_scheduler_type="cosine",                     # 余弦退火，SFT 常用
        warmup_ratio=0.05,                              # 前 5% 步做 warmup
        bf16=use_bf16,
        fp16=False,
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",                               # 不上报到 wandb 等
        dataloader_num_workers=0,                       # Mac 多进程有时有 bug，设 0
    )

    # ── Trainer ──────────────────────────────────────────────────────
    # DataCollatorWithPadding 负责把一个 batch 内长度不一的样本 pad 到相同长度
    # 这里我们在 Dataset 里已经做了 padding，所以用默认 collator 也可以
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )

    # ── 开始训练 ─────────────────────────────────────────────────────
    logger.info(f"开始 {mode_tag.upper()} 训练")
    trainer.train()

    # ── 保存 ─────────────────────────────────────────────────────────
    save_path = os.path.join(args.output_dir, "final")
    if args.use_lora:
        # LoRA 只保存 adapter 权重（几 MB），不保存完整模型
        model.save_pretrained(save_path)
        logger.info(f"LoRA adapter 已保存到: {save_path}")
        logger.info("推理时需要同时加载 base model + adapter")
    else:
        trainer.save_model(save_path)
        tokenizer.save_pretrained(save_path)
        logger.info(f"完整模型已保存到: {save_path}")


if __name__ == "__main__":
    main()
