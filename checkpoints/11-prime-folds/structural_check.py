"""Independently check necklace enumeration against binary words."""
from itertools import product
import json

from prime_folds import check_product, primitive_cycles


def brute(period):
    representatives = set()
    for letters in product("LR", repeat=period):
        word = "".join(letters)
        rotations = {word[i:] + word[:i] for i in range(period)}
        if len(rotations) == period:
            representatives.add(min(rotations))
    return representatives


def main():
    counts = {}
    for period in range(1, 11):
        generated = list(primitive_cycles(period))
        observed = set(generated)
        if observed != brute(period) or len(observed) != len(generated):
            raise ValueError(f"Enumeration mismatch at period {period}.")
        counts[period] = len(observed)
    print(json.dumps({"brute_force_verified_through": 10, "counts": counts,
                      "product_coefficients": check_product(counts)}, indent=2))


if __name__ == "__main__":
    main()
