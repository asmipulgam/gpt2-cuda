"""Every test on the real GPU, then one live with/without comparison.

Runs as the Cloud Run job "gpt2-cuda-check" (see main.tf). Fails if the CUDA
kernels can't be used, so skipped GPU tests can't pass unnoticed.
"""
import subprocess
import sys

import app as demo


def main():
    if demo.COMPARE not in demo.available_modes():
        sys.exit("The CUDA kernels are not available in this container.")
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "tests"], check=True)

    demo.prepare()
    output, rows, note = demo.run("The future of GPU computing is", demo.COMPARE, 64)
    print(output)
    for row in [demo.HEADERS, *rows]:
        print(" | ".join(map(str, row)))
    print(note)


if __name__ == "__main__":
    main()
