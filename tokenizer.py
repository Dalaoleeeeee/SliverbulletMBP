from importlib.metadata import version
import tiktoken 
import torch
print(version("tiktoken"))


tokenizer = tiktoken.get_encoding("gpt2")
# text = "Hello, do you like tea? <|endoftext|> In the sunlit terraces of someunknownPlace."
# token_code = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
# print(token_code)

text2 = "someunknownPlace"
token_code2 = tokenizer.encode(text2, allowed_special={"<|endoftext|>"})
print(token_code2)
print(tokenizer.decode([11246]))


input_ids = torch.tensor([2,3,5,1])
vocab_size = 6
outpur_dim = 3
torch.manual_seed(123)
