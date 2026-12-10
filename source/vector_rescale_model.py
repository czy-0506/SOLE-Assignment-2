"""Readable model of the three reduction paths. Runs on any CPU with Python 3."""
import math
import struct

WORKGROUP = 256
MAX_GROUPS = 1024

def f32(value):
    """Round a finite Python floating-point value to IEEE binary32."""
    try:
        return struct.unpack('<f', struct.pack('<f', value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)

def squared_norm(pixel, mixed):
    if not mixed:
        return sum(x*x for x in pixel)
    q = 0.0
    for x in pixel:
        v = f32(x)
        q = f32(q + f32(v * v))
    return q

def rescale(pixels, mode, target=1.0):
    """Return (grid shape, max squared norm, multiplier, mapped components)."""
    if not pixels or target < 0 or mode not in ('cpu','off','on'):
        raise ValueError('expected a nonempty input, nonnegative target and cpu/off/on mode')
    if mode == 'cpu':
        groups = 1
        maxima = [max(squared_norm(pixel, False) for pixel in pixels)]
    else:
        groups = min(MAX_GROUPS, math.ceil(len(pixels)/WORKGROUP)) if mode == 'on' else 1
        maxima = [0.0]*groups
        for i, pixel in enumerate(pixels):
            group = (i // WORKGROUP) % groups
            maxima[group] = max(maxima[group], squared_norm(pixel, mode == 'on'))
    maximum = max(maxima)
    # The DCU code guards Q=0. The upstream float CPU formula directly divides by Q's root.
    if not maximum and mode == 'cpu':
        return groups, maximum, math.inf if target else math.nan, [tuple(math.nan for _ in p) for p in pixels]
    factor = target/math.sqrt(maximum) if maximum else 0.0
    return groups, maximum, factor, [tuple(f32(x*factor) for x in pixel) for pixel in pixels]

def demo():
    pixels = [(3.0, 1.5), (4.0, 2.0)] * 256
    for mode in ('cpu','off','on'):
        groups, q, factor, result = rescale(pixels,mode)
        print(f'{mode.upper():3} groups={groups} Q={q:.2f} alpha={factor:.10f} first_two={result[:2]}')
    extreme = [(1e20, 0.0), (0.0, 1e19)]
    for mode in ('off','on'):
        _, q, _, result = rescale(extreme,mode)
        print(f'{mode.upper()} large-input diagnostic: Q={q}, first={result[0]}')
    print('Host model only. No DCU or performance measurement was used.')

if __name__ == '__main__':
    demo()
