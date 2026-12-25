#!/bin/sh
# Round-trip test: encodes a generated clip at every speed, checks that output does not depend on thread count,
# and that every picture comes back. Needs only the built ./lark and python3.
set -e
cd "$(dirname "$0")/.."
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
python3 - "$D/in.y4m" <<'P'
import sys
w, h, n = 175, 143, 21
with open(sys.argv[1], 'wb') as f:
    f.write(b'YUV4MPEG2 W%d H%d F25:1 Ip A1:1 C420jpeg\n' % (w, h))
    for t in range(n):
        f.write(b'FRAME\n' + bytes((((x + 3 * t) * y >> 5) + x) & 255 for y in range(h) for x in range(w)))
        for c in (1, 2): f.write(bytes((128 + (x * c + y + t) % 40) & 255 for y in range((h + 1) // 2) for x in range((w + 1) // 2)))
P
for s in 0 1 2; do
  ./lark enc -s $s -t 1 "$D/in.y4m" "$D/a.lark" 2>/dev/null; ./lark enc -s $s -t 4 "$D/in.y4m" "$D/b.lark" 2>/dev/null
  cmp "$D/a.lark" "$D/b.lark"
  ./lark dec -t 1 "$D/a.lark" "$D/a.y4m" 2>/dev/null; ./lark dec -t 4 "$D/a.lark" "$D/b.y4m" 2>/dev/null
  cmp "$D/a.y4m" "$D/b.y4m"
  python3 - "$D/in.y4m" "$D/a.y4m" $s <<'P'
import sys, math
a, b = open(sys.argv[1], 'rb').read(), open(sys.argv[2], 'rb').read()
assert len(a) == len(b), 'pictures are missing'
p = 10 * math.log10(65025 * len(a) / max(1, sum((x - y) ** 2 for x, y in zip(a, b))))
assert p > 28, 'quality too low: %.1f dB' % p
print('speed %s ok, %.1f dB' % (sys.argv[3], p))
P
done
