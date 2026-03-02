import hashlib
import random


class HyperLogLog:
    def __init__(self, b=12, seed=0):
        self.b = b
        self.m = 1 << b
        self.seed = seed
        self.registers = [0] * self.m

    def _hash(self, x):
        h = hashlib.sha1(f"{self.seed}_{x}".encode()).hexdigest()
        h = int(h, 16)
        return h & ((1 << 64) - 1)

    def _leading_zeros(self, x):
        if x == 0:
            return 64 - self.b
        return (64 - self.b) - x.bit_length() + 1

    def add(self, x):
        h = self._hash(x)
        idx = h & (self.m - 1)   # 低 b 位选择寄存器
        w = h >> self.b          # 剩余位用于前导零统计
        self.registers[idx] = max(
            self.registers[idx],
            self._leading_zeros(w)
        )

    def estimate(self):
        # 调和平均估计基数
        Z = sum(2.0 ** -r for r in self.registers)
        alpha = 0.7213 / (1 + 1.079 / self.m)
        return alpha * self.m * self.m / Z


def experiment(n=100000, b=12, seed=0):
    # 单次实验函数：
    hll = HyperLogLog(b, seed)
    data = list(range(n))
    random.shuffle(data)

    for x in data:
        hll.add(x)

    est = hll.estimate()
    err = abs(est - n) / n
    return est, err


if __name__ == "__main__":
    n = 100000

    for b in [8, 10, 12, 14]:          # 测试不同寄存器数量
        print(f"\nb={b}, m={2**b}")
        for seed in range(3):           # 不同随机哈希函数
            est, err = experiment(n, b, seed)
            print(f"  seed={seed}, estimate={int(est)}, error={err:.4f}")
