# Lark

An experimental video codec: encoder, decoder and command line tool, about 2,700 lines of C++17 with no dependencies.

## Build and use

    ./build.sh                      # needs g++ or clang++; set CXXFLAGS to override

    ffmpeg -i in.mp4 -an -pix_fmt yuv420p -f yuv4mpegpipe - | ./lark enc -q 28 - out.lark
    ./lark dec out.lark - | ffplay -
    ./lark dec out.lark - | ffmpeg -i - out.mp4

    tools/test.sh                   # quick self-test

`-q` 1 to 51, lower is better quality (about the same scale as x264's CRF, but not identical).
`-s` 0 slow, 1 normal, 2 fast. `-t` threads. `-k` key frame distance. `-v` per-picture log.

## How it works

- Blocks from 64x64 down to 8x8, split in four or in halves; transforms from 32x32 to 4x4 (DCT-2, DST-7, DCT-8).
- 35 intra directions, chroma predicted from luma, quarter-pixel motion with 8-tap filters, two-way prediction,
  motion inherited from neighbours in space and time.
- Arithmetic coding where three adaptive models vote on each coefficient flag through a small online-trained mixer.
- Trellis-coded quantisation on key frames.
- Pyramid of B pictures, 16 per group. Encoder looks 48 pictures ahead to see which areas get reused and spends bits
  there, and removes noise from the most-reused pictures.
- Decoding uses integers only, so output is identical on every machine, compiler and thread count.

Uses AVX2 when the compiler offers it; the plain C++ path gives the same picture at about half the encoding speed.

## Limits

- 8-bit 4:2:0 video only. No audio, no MP4/MKV, no seeking, no hardware decoding.
- Constant quality only; there is no target-bitrate mode and no low-latency mode.
- Streams made by one version may not decode in the next: the format is not frozen.
- Many of the techniques are related to ones in H.265 and H.266, which are covered by patents.
  Get legal advice before using this in a product.

## Files

`common.*` format and reconstruction, `decoder.cpp`, `encoder.cpp`, `sched.hpp` threading, `init.inc` trained starting
probabilities, `tools/train.py` rebuilds them, `tools/fuzz.cpp` corrupt-stream test, `tools/wasm.cpp` browser decoder,
`tools/bench.py` the benchmark against x264.

## Measured results

BD-rate against x264 `veryslow -tune psnr`, 8 held-out clips (640x360 mostly, one 720p, one 176x144), about 100-120 frames each:

| | luma PSNR | all planes 6:1:1 | SSIM | speed, 2 cores, 640x360 |
|---|---|---|---|---|
| Lark normal | -33.1% | -36.1% | -36.6% | 12 fps |
| Lark fast | -24.4% | -28.3% | -29.2% | 24 fps |
| x265 veryslow | -17.4% | -17.7% | -17.2% | 7 fps |
| x264 veryslow | 0 | 0 | 0 | 52 fps |

The clips were scaled-down web videos, not studio masters, and short; larger formats and long films are untested.
A separate test with two hard scene cuts in 85 frames saved 21%.

## License

MIT, see `LICENSE`. It covers this code only, not patents held by others.
