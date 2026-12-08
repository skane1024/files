import numpy as np


def transform_file(input_file: str, output_file: str, seed: bytes):
    data = np.fromfile(input_file, dtype=np.int8)
    s = np.frombuffer(seed, dtype=np.uint8)
    u = data.view(np.uint8)
    u = ((u >> 5) | (u << 3)) & 0xFF
    u = (u ^ np.resize(s, u.size)).astype(np.int8)
    u.tofile(output_file)


def recover_file(input_file: str, output_file: str, seed: bytes):
    u = np.fromfile(input_file, dtype=np.uint8)
    s = np.frombuffer(seed, dtype=np.uint8)
    u = u ^ np.resize(s, u.size)
    u = (((u << 5) | (u >> 3)) & 0xFF).astype(np.int8)
    u.tofile(output_file)


if __name__ == "__main__":
    seed = b"test.bin"
    transform_file("input.bin", "input_transform.bin", seed)
    recover_file("input_transform.bin", "input_recovered.bin", seed)
    assert np.array_equal(
        np.fromfile("input.bin", dtype=np.int8),
        np.fromfile("input_recovered.bin", dtype=np.int8),
    )
    print("PASS")
