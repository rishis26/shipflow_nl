
import platform
from importlib.metadata import version

import mlx.core as mx
import mlx_lm


def main():
    print("=" * 45)
    print("       SHIPFLOW NL - MLX SYSTEM CHECK")
    print("=" * 45)

    print("\n[1] SYSTEM INFORMATION")
    print("Architecture:", platform.machine())
    print("Python:", platform.python_version())

    print("\n[2] INSTALLED PACKAGES")
    print("MLX:", version("mlx"))
    print("MLX-LM:", version("mlx-lm"))

    print("\n[3] MLX DEVICE")
    device = mx.default_device()
    print("Default device:", device)

    print("\n[4] COMPUTATION TEST")

    a = mx.array([1.0, 2.0, 3.0])
    b = mx.array([4.0, 5.0, 6.0])

    result = a + b
    mx.eval(result)

    print("Input A:", a.tolist())
    print("Input B:", b.tolist())
    print("Result:", result.tolist())

    assert result.tolist() == [5.0, 7.0, 9.0]

    print("\n[5] RESULT")
    print("SUCCESS: MLX computation completed!")

    print("\n" + "=" * 45)
    print("       SHIPFLOW NL - CHECK COMPLETE")
    print("=" * 45)


if __name__ == "__main__":
    main()
