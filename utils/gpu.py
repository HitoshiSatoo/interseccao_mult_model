"""Nivel 1 (I/O): escolhe uma GPU em servidor compartilhado."""
import os
import subprocess


def pick_free_gpu():
    """Retorna o indice da GPU com mais memoria livre (respeita CUDA_VISIBLE_DEVICES)."""
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return os.environ["CUDA_VISIBLE_DEVICES"]
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    rows = [line.split(",") for line in out.strip().splitlines()]
    free = {idx.strip(): int(mem) for idx, mem in rows if mem.strip().isdigit()}
    if not free:
        raise RuntimeError("nenhuma GPU com memoria legivel; defina CUDA_VISIBLE_DEVICES")
    return max(free, key=free.get)
