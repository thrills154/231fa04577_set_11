"""Task 1 - dataset generation script.  Usage: python generate_data.py"""
from slapipe.data import generate_all
from slapipe import config as C

if __name__ == "__main__":
    v1, v2 = generate_all(write=True)
    print(f"V1 -> {C.RAW_V1}  shape={v1.shape}  breach_rate={v1.sla_breach.mean():.3f}")
    print(f"V2 -> {C.RAW_V2}  shape={v2.shape}  breach_rate={v2.sla_breach.mean():.3f}")
