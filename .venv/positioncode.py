import numpy as np

def PositionCoding(seq_len, d_model=None, n=1000):
    """
    生成标准 sinusoidal positional encoding。

    - 支持 PositionCoding(seq_len, d_model, n)
    - 也支持 PositionCoding((seq_len, d_model), n=...)
    """
    if d_model is None:
        # 兼容 PositionCoding(s) 其中 s=(seq_len, d_model)
        seq_len, d_model = seq_len

    P = np.zeros((seq_len, d_model), dtype=float)

    for k in range(seq_len):
        for i in np.arange(int(d_model / 2)):
            index = np.power(n, 2 * i / d_model)
            P[k, 2 * i] = np.sin(k / index)
            P[k, 2 * i + 1] = np.cos(k / index)
    return P


if __name__ == "__main__":
    s = (4, 4)
    P = PositionCoding(s, n=100)
    print(P)
