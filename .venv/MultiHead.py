import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class multiHeadAttention(nn.Module):

    def __init__(self, args : ModelArgs, is_causal=False):
        super().__init__()
        #隐藏层的维度是头数的整数倍
        assert args.dim % args.n_head == 0
        self.head_dim = args.dim // args.n_heads
        self.n_heads = args.n_heads

        #build  qkv matrix 
        self.wq = nn.Linear(args.n_embd, self.n_heads * self.head_dim, bias = False)
        self.wk = nn.Linear(args.n_embd, self.n_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.n_embd, self.n_heads * self.head_dim, bias=False)

        #build output matrix
        self.wo = nn.Linear(self.n_heads * self.head_dim, args.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        #是否可以读到因果
        self.is_causal = is_causal

        if is_causal:
            mask = torch.full((1,1,self.max_seq_length,self.max_seq_length), float("-inf"))
            mask = torch.triu(mask, diagonal= 1)
            self.register_buffer("mask", mask)
    
    def forward(self, q:torch.Tensor, k:torch.Tensor, v:torch.Tensor):

        bsz, seqlen, _ = q.shape
        xq, xk, xv = self.wq(q), self.wk(k), self.wv(v)

        xq = xq.view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_heads, self.head_dim)
        xq = xq.transpose(1,2)
        xk = xk.transpose(1,2)
        xv = xv.transpose(1,2)

        #caculate Attention 
        scores = torch.matmul(xq, xk.transpose(2,3)) / math.sqrt(self.head_dim)
        if self.is_causal:
            scores = scores  + self.mask[:,:,:seqlen,:seqlen]

        scores = F.softmax(scores.float(), dim =-1).type_as(xq)

        scores = self.attn_dropout(scores)

        output = torch.matmul(scores, xv)

        output = output.transpose(1,2).contiguous().view(bsz, seqlen, -1)

        output = self.wo(output)
        output = self.resid_dropout(output)

        return output




