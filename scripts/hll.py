import hashlib
import random
import math


class HyperLogLog:
    def __init__(self, b=10, seed=0):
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
        idx = h & (self.m - 1)   # 低 b 位选寄存器
        w = h >> self.b
        self.registers[idx] = max(
            self.registers[idx],
            self._leading_zeros(w)
        )

    def estimate_raw(self):
        """原始 HLL 估计"""
        Z = sum(2.0 ** -r for r in self.registers)
        alpha = 0.7213 / (1 + 1.079 / self.m)
        return alpha * self.m * self.m / Z

    def estimate_with_linear_counting(self):
        """带 Linear Counting 的 HLL 估计"""
        raw_est = self.estimate_raw()
        V = self.registers.count(0)  # 空寄存器数量

        if raw_est <= 2.5 * self.m and V > 0:
            return self.m * math.log(self.m / V)
        else:
            return raw_est


def run_small_cardinality_experiment(
    n_values=(50, 100, 200, 500, 1000),
    b=10,
    seed=0
):
    print(f"Small Cardinality Experiment (b={b}, m={2**b})")
    print("-" * 60)
    print(f"{'n':>6} | {'Raw HLL':>12} | {'With LC':>12} | {'Raw Err':>9} | {'LC Err':>9}")
    print("-" * 60)

    for n in n_values:
        hll = HyperLogLog(b=b, seed=seed)

        data = list(range(n))
        random.shuffle(data)

        for x in data:
            hll.add(x)

        est_raw = hll.estimate_raw()
        est_lc = hll.estimate_with_linear_counting()

        err_raw = abs(est_raw - n) / n
        err_lc = abs(est_lc - n) / n

        print(f"{n:6d} | {int(est_raw):12d} | {int(est_lc):12d} | {err_raw:9.4f} | {err_lc:9.4f}")


if __name__ == "__main__":
    run_small_cardinality_experiment()
