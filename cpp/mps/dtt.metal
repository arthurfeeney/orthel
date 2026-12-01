// Fast DCT/DST on Apple GPUs: the radix-2 recursions of cpp/cpu/dtt.hpp, run
// on float32 MPS tensors through torch.mps.compile_shader
// (python/orthel/transforms/_metal.py).
//
// Metal kernels cannot recurse, so the host flattens a transform's split tree
// into a list of steps: one "pre" step per tree level from the root down
// (split each node's input into its children's inputs), one step for the
// direct sums at the leaves, and one "post" step per level back up (combine
// the children's outputs). Positions no node of a step touches are copied
// through. A step is a few groups, each a run of adjacent nodes of the same
// length: a thread works out its node and value from its item number, so the
// only per-node data it reads is the node's kernel (one byte).
//
// One threadgroup transforms one line: it loads the line (applying the
// recipe's flips and factors), runs the steps between two buffers with a
// barrier after each, and stores the result. The buffers are threadgroup
// memory for lines up to the instantiated length, device memory above.
//
// The step kernels handle every length and kernel, but each step is a pass
// over the line. Power-of-two dct2, idct2 and dct4, which cover 12 of the 16
// transforms, instead run as:
//
//   - codelets (up to 32 points): a whole line in one thread's registers,
//     at about the speed of a copy;
//   - team kernels (64 to 1024 points): a line shared by a team of threads,
//     mostly in registers, at about 1.2 to 3 times a copy.
//
// Both come after the step kernels in this file.

#include <metal_stdlib>
using namespace metal;

// Keep in sync with python/orthel/transforms/_metal.py.
enum Phase : int { kCopyPhase = 0, kLeafPhase = 1, kPrePhase = 2, kPostPhase = 3 };

// What one item does, from its group's phase and its node's kernel.
enum Code : int {
  kCopy = 0,
  kLeaf = 1,
  kPreDct2 = 2,
  kPostDct2 = 3,
  kPreIdct2 = 4,
  kPostIdct2 = 5,
  kPreDct4 = 6,
  kPostDct4 = 7,
  kPreDct1 = 8,
  kPostDct1 = 9,
  kPreDst1 = 10,
  kPostDst1 = 11,
};
enum Kind : int { kDct1 = 0, kDst1 = 1, kDct2 = 2, kIdct2 = 3, kDct4 = 4 };

// One run of `nodes` adjacent nodes of `length` points, `stride` apart from
// `first`, in a step. Each node has `per_node` items; `item_end` counts the
// step's items up to the end of this group. The nodes' kernels start at
// `kinds` in the kinds table, and `coefficients[kind]` is where a kernel's
// dct4 rotation or direct-sum table starts (-1: compute the entries).
struct Group {
  int phase;
  int length;
  int first;
  int stride;
  int nodes;
  int per_node;
  int item_end;
  int kinds;
  int coefficients[5];
};

// One unit of work: `code` applied at value `index` of the node at `offset`
// with `length` points.
struct Item {
  int code;
  int offset;
  int length;
  int index;
  int coefficients;
  int kind;
};

// cos(pi numerator / denominator) and sin(...), with the numerator reduced
// exactly modulo 2 denominator first.
static float cos_pi(long numerator, long denominator) {
  const long reduced = numerator % (2 * denominator);
  return precise::cospi(float(reduced) / float(denominator));
}
static float sin_pi(long numerator, long denominator) {
  const long reduced = numerator % (2 * denominator);
  return precise::sinpi(float(reduced) / float(denominator));
}

// Where line `line` starts in the input and output: its index over the other
// dimensions, last varying fastest. 64-bit integer division is slow on the
// GPU, so a single other dimension (the usual case) needs none.
static void line_bases(long line, int other_dims, constant long* sizes, constant long* in_strides,
                       constant long* out_strides, thread long& in_base, thread long& out_base) {
  if (other_dims == 1) {
    in_base = line * in_strides[0];
    out_base = line * out_strides[0];
    return;
  }
  long remaining = line;
  in_base = out_base = 0;
  for (int dim = other_dims - 1; dim >= 0; --dim) {
    const long position = remaining % sizes[dim];
    remaining /= sizes[dim];
    in_base += position * in_strides[dim];
    out_base += position * out_strides[dim];
  }
}

// Entry (row, col) of a kernel's length x length matrix, as in dtt.hpp.
static float entry(int kind, int length, int row, int col) {
  switch (kind) {
    case kDct2:
      return cos_pi(long(row) * (2 * col + 1), 2 * length);
    case kIdct2:
      return (col == 0 ? 1.0f : 2.0f) / float(length) * cos_pi(long(col) * (2 * row + 1), 2 * length);
    case kDct4:
      return cos_pi(long(2 * row + 1) * (2 * col + 1), 4 * length);
    case kDct1:
      return (col == 0 || col == length - 1 ? 0.5f : 1.0f) * cos_pi(long(row) * col, length - 1);
    default:  // kDst1
      return sin_pi(long(row + 1) * (col + 1), length + 1);
  }
}

template <typename Buffer>
static void apply_item(Item item, Buffer source, Buffer destination,
                       device const float* coefficients) {
  const int offset = item.offset, length = item.length, index = item.index;
  switch (item.code) {
    case kCopy:  // offset is the position
      destination[offset] = source[offset];
      break;
    case kLeaf: {  // output row `index` of a direct sum
      float sum = 0.0f;
      if (item.coefficients >= 0) {
        device const float* row = coefficients + item.coefficients + index * length;
        for (int col = 0; col < length; ++col) sum = fma(row[col], source[offset + col], sum);
      } else {
        for (int col = 0; col < length; ++col)
          sum = fma(entry(item.kind, length, index, col), source[offset + col], sum);
      }
      destination[offset + index] = sum;
      break;
    }
    case kPreDct2: {  // sums and differences of mirrored pairs
      const int half_length = length / 2;
      const float low = source[offset + index], high = source[offset + length - 1 - index];
      destination[offset + index] = low + high;
      destination[offset + half_length + index] = low - high;
      break;
    }
    case kPostDct2: {  // interleave: even outputs from the sums, odd from the differences
      const int half_length = length / 2;
      destination[offset + 2 * index] = source[offset + index];
      destination[offset + 2 * index + 1] = source[offset + half_length + index];
      break;
    }
    case kPreIdct2: {  // even inputs, then odd
      const int half_length = length / 2;
      destination[offset + index] = source[offset + 2 * index];
      destination[offset + half_length + index] = source[offset + 2 * index + 1];
      break;
    }
    case kPostIdct2: {  // x_j = (u_j + v_j) / 2, x_{n-1-j} = (u_j - v_j) / 2, v = (2 / half) dct4
      const int half_length = length / 2;
      const float even = 0.5f * source[offset + index];
      const float odd = (1.0f / float(half_length)) * source[offset + half_length + index];
      destination[offset + index] = even + odd;
      destination[offset + length - 1 - index] = even - odd;
      break;
    }
    case kPreDct4: {  // rotate mirrored pairs; the second half negated on odd rows
      const int half_length = length / 2;
      const float cosine = coefficients[item.coefficients + index];
      const float sine = coefficients[item.coefficients + half_length + index];
      const float sign = (index % 2) ? -1.0f : 1.0f;
      const float low = source[offset + index], high = source[offset + length - 1 - index];
      destination[offset + index] = fma(cosine, low, sine * high);
      destination[offset + half_length + index] = fma(sign * cosine, high, -(sign * sine) * low);
      break;
    }
    case kPostDct4: {  // X_{2q} = C_q + D_{half-q}, X_{n-1-2q} = C_{half-q} - D_q
      const int half_length = length / 2;
      if (index == 0) {
        destination[offset] = source[offset];
        destination[offset + length - 1] = -source[offset + half_length];
      } else {
        destination[offset + 2 * index] = source[offset + index] + source[offset + 2 * half_length - index];
        destination[offset + length - 1 - 2 * index] =
            source[offset + half_length - index] - source[offset + half_length + index];
      }
      break;
    }
    case kPreDct1: {  // length = 2 half + 1: symmetric part, then antisymmetric
      const int half_length = (length - 1) / 2;
      if (index < half_length) {
        const float low = source[offset + index], high = source[offset + 2 * half_length - index];
        destination[offset + index] = low + high;
        destination[offset + half_length + 1 + index] = low - high;
      } else {
        const float middle = source[offset + half_length];
        destination[offset + half_length] = middle + middle;
      }
      break;
    }
    case kPostDct1: {  // even outputs from dct1(half + 1), odd from (half / 2) idct2(half)
      const int half_length = (length - 1) / 2;
      destination[offset + 2 * index] = source[offset + index];
      if (index < half_length)
        destination[offset + 2 * index + 1] =
            (float(half_length) / 2.0f) * source[offset + half_length + 1 + index];
      break;
    }
    case kPreDst1: {  // length = 2 half - 1: symmetric part reversed, then antisymmetric
      const int half_length = (length + 1) / 2;
      destination[offset + index] =
          source[offset + half_length - 1 - index] + source[offset + half_length - 1 + index];
      if (index < half_length - 1)
        destination[offset + half_length + index] =
            source[offset + index] - source[offset + length - 1 - index];
      break;
    }
    case kPostDst1: {  // even outputs: alternating (half / 2) idct2; odd: dst1(half - 1)
      const int half_length = (length + 1) / 2;
      const float scale = float(half_length) / 2.0f;
      destination[offset + 2 * index] = ((index % 2) ? -scale : scale) * source[offset + index];
      if (index < half_length - 1) destination[offset + 2 * index + 1] = source[offset + half_length + index];
      break;
    }
  }
}

// layout: length, in_step, out_step, load_flip, store_flip, steps, then the
// number of other dimensions followed by their sizes, input strides and
// output strides (all in elements). factors: the load factors, then the
// store factors, one per point.
constant int kPreCode[5] = {kPreDct1, kPreDst1, kPreDct2, kPreIdct2, kPreDct4};
constant int kPostCode[5] = {kPostDct1, kPostDst1, kPostDct2, kPostIdct2, kPostDct4};

// The item `item` of a step, given the group it falls in, which starts at
// item `start`.
static Item group_item(Group group, int start, int item, device const uchar* kinds) {
  const int relative = item - start;
  const int node = relative / group.per_node;
  const int offset = group.first + node * group.stride;
  if (group.phase == kCopyPhase) return Item{kCopy, offset, 1, 0, -1, 0};
  const int kind = kinds[group.kinds + node];
  const int code = group.phase == kLeafPhase  ? int(kLeaf)
                   : group.phase == kPrePhase ? kPreCode[kind]
                                              : kPostCode[kind];
  return Item{code, offset, group.length, relative - node * group.per_node,
              group.coefficients[kind], kind};
}

template <typename Buffer>
static void transform_line(Buffer first, Buffer second, device float* out, device const float* in,
                           constant long* layout, device const Group* groups,
                           device const int* group_ends, device const uchar* kinds,
                           device const float* coefficients, device const float* factors,
                           uint line, uint thread_index, uint thread_count) {
  const long length = layout[0], in_step = layout[1], out_step = layout[2];
  const bool load_flip = layout[3] != 0, store_flip = layout[4] != 0;
  const int steps = int(layout[5]), other_dims = int(layout[6]);
  constant long* sizes = layout + 7;
  constant long* in_strides = sizes + other_dims;
  constant long* out_strides = in_strides + other_dims;

  long in_base, out_base;
  line_bases(long(line), other_dims, sizes, in_strides, out_strides, in_base, out_base);

  device const float* load = factors;
  device const float* store = factors + length;
  for (long point = thread_index; point < length; point += thread_count)
    first[point] = load[point] * in[in_base + (load_flip ? length - 1 - point : point) * in_step];
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

  Buffer source = first, destination = second;
  for (int step = 0; step < steps; ++step) {
    // Items only increase, so each thread moves through the groups once.
    int group_index = group_ends[step];
    const int items = groups[group_ends[step + 1] - 1].item_end;
    Group group = groups[group_index];
    int start = 0;
    for (int item = int(thread_index); item < items; item += int(thread_count)) {
      while (item >= group.item_end) {
        start = group.item_end;
        group = groups[++group_index];
      }
      apply_item(group_item(group, start, item, kinds), source, destination, coefficients);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const Buffer swap = source;
    source = destination;
    destination = swap;
  }

  for (long point = thread_index; point < length; point += thread_count)
    out[out_base + (store_flip ? length - 1 - point : point) * out_step] =
        store[point] * source[point];
}

// Lines of up to MaxLength points, in threadgroup memory.
template <int MaxLength>
kernel void dtt_threadgroup(device float* out [[buffer(0)]], device const float* in [[buffer(1)]],
                            constant long* layout [[buffer(2)]],
                            device const Group* groups [[buffer(3)]],
                            device const int* group_ends [[buffer(4)]],
                            device const uchar* kinds [[buffer(5)]],
                            device const float* coefficients [[buffer(6)]],
                            device const float* factors [[buffer(7)]],
                            uint line [[threadgroup_position_in_grid]],
                            uint thread_index [[thread_index_in_threadgroup]],
                            uint thread_count [[threads_per_threadgroup]]) {
  threadgroup float first[MaxLength], second[MaxLength];
  transform_line(&first[0], &second[0], out, in, layout, groups, group_ends, kinds, coefficients,
                 factors, line, thread_index, thread_count);
}

#define ORTHEL_THREADGROUP_KERNEL(MaxLength)                                                    \
  template [[host_name("dtt_threadgroup_" #MaxLength)]] kernel void dtt_threadgroup<MaxLength>( \
      device float*, device const float*, constant long*, device const Group*,                 \
      device const int*, device const uchar*, device const float*, device const float*, uint,  \
      uint, uint);

ORTHEL_THREADGROUP_KERNEL(256)
ORTHEL_THREADGROUP_KERNEL(1024)
ORTHEL_THREADGROUP_KERNEL(2048)

// Lines of any length, with `scratch` holding two buffers of `length` points
// per line.
kernel void dtt_device(device float* out [[buffer(0)]], device const float* in [[buffer(1)]],
                       constant long* layout [[buffer(2)]],
                       device const Group* groups [[buffer(3)]],
                       device const int* group_ends [[buffer(4)]],
                       device const uchar* kinds [[buffer(5)]],
                       device const float* coefficients [[buffer(6)]],
                       device const float* factors [[buffer(7)]],
                       device float* scratch [[buffer(8)]],
                       uint line [[threadgroup_position_in_grid]],
                       uint thread_index [[thread_index_in_threadgroup]],
                       uint thread_count [[threads_per_threadgroup]]) {
  device float* first = scratch + long(line) * 2 * layout[0];
  device float* second = first + layout[0];
  transform_line(first, second, out, in, layout, groups, group_ends, kinds, coefficients, factors,
                 line, thread_index, thread_count);
}

// Codelets: power-of-two dct2, idct2 and dct4 of 2 to 32 points, each line in
// one thread's registers, as the recursions of cpp/cpu/dtt_codelets.hpp. The
// length is a template parameter, so the recursion compiles into
// straight-line code, and each thread reads and writes its own line directly:
// a whole transform is one pass over memory, at about the speed of a copy.
// (A tile in threadgroup memory, to coalesce the accesses, measured slower:
// the caches serve contiguous lines well, and adjacent strided lines are read
// coalesced as they are.)

// `rotations` holds, for each codelet length L = 2, 4, ..., 32 from L - 2,
// the cosines then the sines of pi (2j + 1) / 4L for j < L / 2.

template <int Length>
static void codelet_dct4(thread float* x, constant float* rotations);

template <int Length>
static void codelet_dct2(thread float* x, constant float* rotations) {
  if constexpr (Length > 1) {
    constexpr int kHalf = Length / 2;
    float sums[kHalf], differences[kHalf];
    for (int j = 0; j < kHalf; ++j) {
      sums[j] = x[j] + x[Length - 1 - j];
      differences[j] = x[j] - x[Length - 1 - j];
    }
    codelet_dct2<kHalf>(sums, rotations);
    codelet_dct4<kHalf>(differences, rotations);
    for (int j = 0; j < kHalf; ++j) {
      x[2 * j] = sums[j];
      x[2 * j + 1] = differences[j];
    }
  }
}

template <int Length>
static void codelet_idct2(thread float* x, constant float* rotations) {
  if constexpr (Length > 1) {
    constexpr int kHalf = Length / 2;
    float evens[kHalf], odds[kHalf];
    for (int j = 0; j < kHalf; ++j) {
      evens[j] = x[2 * j];
      odds[j] = x[2 * j + 1];
    }
    codelet_idct2<kHalf>(evens, rotations);
    codelet_dct4<kHalf>(odds, rotations);
    for (int j = 0; j < kHalf; ++j) {
      const float even = 0.5f * evens[j];
      const float odd = (1.0f / float(kHalf)) * odds[j];
      x[j] = even + odd;
      x[Length - 1 - j] = even - odd;
    }
  }
}

template <int Length>
static void codelet_dct4(thread float* x, constant float* rotations) {
  if constexpr (Length == 1) {
    x[0] *= M_SQRT1_2_F;  // cos(pi / 4)
  } else {
    constexpr int kHalf = Length / 2;
    constant float* cosines = rotations + (Length - 2);
    constant float* sines = cosines + kHalf;
    float first[kHalf], second[kHalf];
    for (int j = 0; j < kHalf; ++j) {
      const float sign = (j % 2) ? -1.0f : 1.0f;
      const float low = x[j], high = x[Length - 1 - j];
      first[j] = fma(cosines[j], low, sines[j] * high);
      second[j] = fma(sign * cosines[j], high, -(sign * sines[j]) * low);
    }
    codelet_dct2<kHalf>(first, rotations);
    codelet_dct2<kHalf>(second, rotations);
    x[0] = first[0];
    x[Length - 1] = -second[0];
    for (int j = 1; j < kHalf; ++j) {
      x[2 * j] = first[j] + second[kHalf - j];
      x[Length - 1 - 2 * j] = first[kHalf - j] - second[j];
    }
  }
}

// Load a line into registers, applying the load flip and factors. Contiguous
// lines on a 16-byte boundary are read four values at a time.
template <int Length>
static void codelet_load(thread float* x, device const float* line, long step, bool flip,
                         device const float* factors) {
  if (Length >= 4 && step == 1 && (ulong(line) & 15) == 0) {
    for (int j = 0; j < Length; j += 4) {
      const float4 values = *reinterpret_cast<device const float4*>(line + j);
      x[j] = values.x;
      x[j + 1] = values.y;
      x[j + 2] = values.z;
      x[j + 3] = values.w;
    }
    if (flip)
      for (int j = 0; j < Length / 2; ++j) {
        const float swap = x[j];
        x[j] = x[Length - 1 - j];
        x[Length - 1 - j] = swap;
      }
  } else {
    for (int j = 0; j < Length; ++j) x[j] = line[(flip ? Length - 1 - j : j) * step];
  }
  for (int j = 0; j < Length; ++j) x[j] *= factors[j];
}

// Store a line from registers, applying the store factors and flip.
template <int Length>
static void codelet_store(thread float* x, device float* line, long step, bool flip,
                          device const float* factors) {
  for (int j = 0; j < Length; ++j) x[j] *= factors[Length + j];
  if (Length >= 4 && step == 1 && (ulong(line) & 15) == 0) {
    if (flip)
      for (int j = 0; j < Length / 2; ++j) {
        const float swap = x[j];
        x[j] = x[Length - 1 - j];
        x[Length - 1 - j] = swap;
      }
    for (int j = 0; j < Length; j += 4)
      *reinterpret_cast<device float4*>(line + j) = float4(x[j], x[j + 1], x[j + 2], x[j + 3]);
  } else {
    for (int j = 0; j < Length; ++j) line[(flip ? Length - 1 - j : j) * step] = x[j];
  }
}

// One thread per line. layout: as for the step kernels, with the number of
// lines in place of the number of steps. kind: kDct2, kIdct2 or kDct4.
template <int Length>
kernel void dtt_codelet(device float* out [[buffer(0)]], device const float* in [[buffer(1)]],
                        constant long* layout [[buffer(2)]],
                        constant float* rotations [[buffer(3)]],
                        device const float* factors [[buffer(4)]],
                        constant int& kind [[buffer(5)]],
                        uint line [[thread_position_in_grid]]) {
  const long in_step = layout[1], out_step = layout[2];
  const bool load_flip = layout[3] != 0, store_flip = layout[4] != 0;
  const long lines = layout[5];
  if (long(line) >= lines) return;
  const int other_dims = int(layout[6]);
  constant long* sizes = layout + 7;
  constant long* in_strides = sizes + other_dims;
  constant long* out_strides = in_strides + other_dims;

  long in_base, out_base;
  line_bases(long(line), other_dims, sizes, in_strides, out_strides, in_base, out_base);

  float x[Length];
  codelet_load<Length>(x, in + in_base, in_step, load_flip, factors);
  if (kind == kDct2)
    codelet_dct2<Length>(x, rotations);
  else if (kind == kIdct2)
    codelet_idct2<Length>(x, rotations);
  else
    codelet_dct4<Length>(x, rotations);
  codelet_store<Length>(x, out + out_base, out_step, store_flip, factors);
}

#define ORTHEL_CODELET_KERNEL(Length)                                                        \
  template [[host_name("dtt_codelet_" #Length)]] kernel void dtt_codelet<Length>(            \
      device float*, device const float*, constant long*, constant float*, device const float*, \
      constant int&, uint);

ORTHEL_CODELET_KERNEL(2)
ORTHEL_CODELET_KERNEL(4)
ORTHEL_CODELET_KERNEL(8)
ORTHEL_CODELET_KERNEL(16)
ORTHEL_CODELET_KERNEL(32)

// Team kernels: power-of-two dct2, idct2 and dct4 of 64 to 1024 points. A line
// is held by a team of Length / 32 threads with 32 values each (a SIMD group
// holds 32 / team lines):
//
//   1. Load: thread `member` reads the points member + team * i of its line
//      into registers ("column layout"), so a team reads contiguously.
//   2. The top log2(team) tree levels run in registers. In column layout a
//      node covers consecutive registers, so its kernel is known at compile
//      time, and the mirror image of a point (L - 1 - j in its node) sits on
//      the lane member ^ (team - 1) at a register known at compile time: a
//      dct2 or dct4 level is one shuffle per pair. The idct2 nodes, which
//      only split their points into even and odd ones, all lie down the left
//      edge of the tree on nested regions: for an idct2 root, the load does
//      all of those splits at once, as a gather through threadgroup memory.
//   3. One pass through threadgroup memory transposes the line into
//      segments, and thread t transforms the 32-point segment t in registers
//      with a codelet (the bottom five levels).
//   4. The levels combine back up. The lowest, which pairs neighbouring
//      segments, runs in registers: neighbours are adjacent lanes, so one
//      fixed-pattern shuffle per value brings in the other segment. The rest
//      run as passes over threadgroup memory, where interleaving the
//      children's outputs is a gather, and the team stores its line from
//      there.
//
// Everything but the data is known at compile time, which is what keeps this
// close to the speed of a copy: the root kernel is a template parameter, the
// team is never wider than a node's half, so each round of a pass stays
// inside one node whose kernel is a constant, and loops have constant trip
// counts, so a thread's loads are all in flight at once. Shuffles cost
// almost nothing next to the memory traffic; a pass through threadgroup
// memory costs about a tenth of a copy. (Measured on Apple GPUs: combining
// the levels in registers too needs shuffles from per-thread lanes, which
// cost more than the passes, and stores fed from registers ran slower than
// stores fed from threadgroup memory.)

constant int kSegment = 32;     // points per thread, transformed by one codelet
constant int kTeamGroups = 4;   // SIMD groups per threadgroup

constexpr int log2_of(int value) { return value <= 1 ? 0 : 1 + log2_of(value / 2); }

// The kernel of node `node` at `depth` below a root of kernel `root`: dct2
// splits into dct2 and dct4, idct2 into idct2 and dct4, dct4 into two dct2.
constexpr int kind_of(int root, int depth, int node) {
  int kind = root;
  for (int level = depth - 1; level >= 0; --level) {
    const bool second = (node >> level) & 1;
    kind = kind == kDct4 ? int(kDct2) : (second ? int(kDct4) : kind);
  }
  return kind;
}

// Where point `point` of a line sits in its slice: one pad after every
// segment, so the threads reading their own segments hit different banks.
static int padded(int point) { return point + point / kSegment; }

// Where the value at point `point` comes from once every idct2 node down the
// left edge of the tree (depths 0 to Levels - 1) has split its points into
// even and odd ones. If the point stays in the first half for k levels and
// then lands in a second half, it was odd at depth k: point
// 2 (point - half) + 1 there, scaled by 2^k for the levels above.
template <int Length, int Levels>
static int spine_source(int point) {
  int depth = 0;
  while (depth < Levels && point < (Length >> (depth + 1))) ++depth;
  if (depth == Levels) return point << Levels;
  return (2 * (point - (Length >> (depth + 1))) + 1) << depth;
}

// Split each node at `Depth` into its children's inputs, in registers (column
// layout).
template <int Length, int Root, int Depth>
static void team_pre(thread float* x, int member, constant float* rotations) {
  constexpr int kTeam = Length / kSegment;
  constexpr int kNodeLength = Length >> Depth, kHalf = kNodeLength / 2;
  constexpr int kBlock = kSegment >> Depth;  // a node's registers
  float y[kSegment];
#pragma unroll
  for (int node = 0; node < (1 << Depth); ++node) {
    const int kind = kind_of(Root, Depth, node);
    const int first = node * kBlock;
#pragma unroll
    for (int r = 0; r < kBlock / 2; ++r) {
      // Register first + r holds the node's point j; first + kBlock / 2 + r
      // holds point half + j, as do the children's outputs.
      const int j = member + kTeam * r;
      float child_first, child_second;
      if (kind == kIdct2) {  // split by the load already (spine_source)
        child_first = x[first + r];
        child_second = x[first + kBlock / 2 + r];
      } else {
        const float low = x[first + r];
        const float high = simd_shuffle_xor(x[first + kBlock - 1 - r], ushort(kTeam - 1));
        if (kind == kDct2) {  // sums and differences of mirrored pairs
          child_first = low + high;
          child_second = low - high;
        } else {  // dct4: rotate, the second half negated on odd rows
          const float cosine = rotations[kNodeLength - 2 + j];
          const float sine = rotations[kNodeLength - 2 + kHalf + j];
          const float sign = (j % 2) ? -1.0f : 1.0f;
          child_first = fma(cosine, low, sine * high);
          child_second = fma(sign * cosine, high, -(sign * sine) * low);
        }
      }
      y[first + r] = child_first;
      y[first + kBlock / 2 + r] = child_second;
    }
  }
#pragma unroll
  for (int i = 0; i < kSegment; ++i) x[i] = y[i];
}

// Whether some node at `depth` below a root of kernel `root` has kernel `kind`.
constexpr bool has_kind(int root, int depth, int kind) {
  for (int node = 0; node < (1 << depth); ++node)
    if (kind_of(root, depth, node) == kind) return true;
  return false;
}

// Combine pairs of neighbouring segments in registers: the lowest level above
// the codelets, whose nodes are 64 points on the adjacent lanes 2a (holding
// the first child's outputs, C) and 2a + 1 (the second's, D). Afterwards the
// first lane holds the node's outputs X_0..X_31 and the second X_32..X_63.
//
// For each output register k, the first lane needs one value from the second
// and the second one from the first, generally at different registers: both
// are sent with a fixed-pattern shuffle and each lane keeps its own. Every
// register index is a constant once the loop unrolls. Neighbouring nodes can
// have different kernels, so each kernel present is computed and the node's
// selected.
template <int Root, int Depth>
static void combine_neighbours(thread float* x, int member) {
  constexpr int kHalf = kSegment / 2;
  const bool second = member & 1;
  const int kind = kind_of(Root, Depth, member >> 1);
  float y[kSegment];
  // One loop per kernel, so the compiler keeps only one kernel's values live
  // at a time: with all three in one loop they no longer fit in registers.
  if constexpr (has_kind(Root, Depth, kDct2)) {
#pragma unroll
    for (int k = 0; k < kSegment; ++k) {
      // X_{2q} = C_q and X_{2q+1} = D_q. The first lane's X_k is C_{k/2}
      // (its own) or D_{(k-1)/2}; the second lane's X_{32+k} is
      // C_{16+k/2} or D_{16+(k-1)/2} (its own).
      const bool even = k % 2 == 0;
      const float other = simd_shuffle_xor(x[even ? kHalf + k / 2 : (k - 1) / 2], ushort(1));
      const float interleaved = second ? (even ? other : x[kHalf + (k - 1) / 2])
                                       : (even ? x[k / 2] : other);
      if (kind == kDct2) y[k] = interleaved;
    }
  }
  if constexpr (has_kind(Root, Depth, kDct4)) {
#pragma unroll
    for (int k = 0; k < kSegment; ++k) {
      // X_{2q} = C_q + D_{32-q} and X_{63-2q} = C_{32-q} - D_q, without the
      // missing term at q = 0. The first lane's X_k: even k has q = k / 2,
      // odd k has q = (63 - k) / 2. The second lane's X_{32+k}: even k has
      // q = 16 + k / 2, odd k has q = (31 - k) / 2.
      const bool even = k % 2 == 0;
      const int first_c = even ? k / 2 : kSegment - (63 - k) / 2;           // own
      const int first_d = even ? kSegment - k / 2 : (63 - k) / 2;           // from the second lane
      const int second_c = even ? kHalf + k / 2 : kSegment - (31 - k) / 2;  // from the first lane
      const int second_d = even ? kHalf - k / 2 : (31 - k) / 2;             // own
      const float d_from_second =
          first_d < kSegment ? simd_shuffle_xor(x[first_d % kSegment], ushort(1)) : 0.0f;
      const float c_from_first =
          second_c < kSegment ? simd_shuffle_xor(x[second_c % kSegment], ushort(1)) : 0.0f;
      const float c_value = second ? c_from_first : x[first_c];
      const float d_value = second ? x[second_d] : d_from_second;
      const float rotated = even ? c_value + d_value : c_value - d_value;
      if (kind == kDct4) y[k] = rotated;
    }
  }
  if constexpr (has_kind(Root, Depth, kIdct2)) {
#pragma unroll
    for (int k = 0; k < kSegment; ++k) {
      // X_j = C_j / 2 + D_j / 32 for j < 32 (the first lane, j = k) and
      // X_{63-j} = C_j / 2 - D_j / 32 (the second lane, j = 31 - k).
      const float d_from_second = simd_shuffle_xor(x[k], ushort(1));
      const float c_from_first = simd_shuffle_xor(x[kSegment - 1 - k], ushort(1));
      const float c_value = second ? c_from_first : x[k];
      const float d_value = second ? x[kSegment - 1 - k] : d_from_second;
      const float even_part = 0.5f * c_value, odd_part = (1.0f / float(kSegment)) * d_value;
      const float combined = second ? even_part - odd_part : even_part + odd_part;
      if (kind == kIdct2) y[k] = combined;
    }
  }
#pragma unroll
  for (int k = 0; k < kSegment; ++k) x[k] = y[k];
}

// Combine each node at `Depth` from its children's outputs, in a pass over the
// line's slice of threadgroup memory: each thread reads its outputs' inputs
// into registers, the SIMD group synchronises, and each thread writes.
template <int Length, int Root, int Depth>
static void team_post(threadgroup float* line, int member) {
  constexpr int kTeam = Length / kSegment;
  constexpr int kItems = kSegment / 2;  // output pairs per thread
  constexpr int kNodeLength = Length >> Depth, kHalf = kNodeLength / 2;
  float firsts[kItems], seconds[kItems];
#pragma unroll
  for (int round = 0; round < kItems; ++round) {
    const int node = kTeam * round / kHalf;  // the same for the whole team
    const int index = kTeam * round - node * kHalf + member;
    const int offset = node * kNodeLength;
    const int kind = kind_of(Root, Depth, node);
    const float child_first = line[padded(offset + index)];
    const float child_second = line[padded(offset + kHalf + index)];
    if (kind == kDct2) {  // interleave
      firsts[round] = child_first;
      seconds[round] = child_second;
    } else if (kind == kIdct2) {  // x_j = (u_j + v_j) / 2, x_{n-1-j} = (u_j - v_j) / 2
      const float even = 0.5f * child_first;
      const float odd = (1.0f / float(kHalf)) * child_second;
      firsts[round] = even + odd;
      seconds[round] = even - odd;
    } else {  // dct4: X_{2q} = C_q + D_{half-q}, X_{n-1-2q} = C_{half-q} - D_q
      // With C_half = D_half = 0 standing in for the missing terms at q = 0.
      const int mirror = index == 0 ? 0 : kHalf - index;
      const float first_mirror = index == 0 ? 0.0f : line[padded(offset + mirror)];
      const float second_mirror = index == 0 ? 0.0f : line[padded(offset + kHalf + mirror)];
      firsts[round] = child_first + second_mirror;
      seconds[round] = first_mirror - child_second;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (int round = 0; round < kItems; ++round) {
    const int node = kTeam * round / kHalf;
    const int index = kTeam * round - node * kHalf + member;
    const int offset = node * kNodeLength;
    const int kind = kind_of(Root, Depth, node);
    const int first_point = offset + (kind == kIdct2 ? index : 2 * index);
    const int second_point = offset + (kind == kDct2    ? 2 * index + 1
                                       : kind == kIdct2 ? kNodeLength - 1 - index
                                                        : kNodeLength - 1 - 2 * index);
    line[padded(first_point)] = firsts[round];
    line[padded(second_point)] = seconds[round];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
}

// The top log2(team) levels, unrolled so each level's sizes and kernels are
// constants.
template <int Length, int Root, int Depth = 0>
static void team_pre_levels(thread float* x, int member, constant float* rotations) {
  if constexpr (Depth < log2_of(Length / kSegment)) {
    team_pre<Length, Root, Depth>(x, member, rotations);
    team_pre_levels<Length, Root, Depth + 1>(x, member, rotations);
  }
}

// The passes above the lowest level, which combine_neighbours does.
template <int Length, int Root, int Depth = log2_of(Length / kSegment) - 2>
static void team_post_levels(threadgroup float* line, int member) {
  if constexpr (Depth >= 0) {
    team_post<Length, Root, Depth>(line, member);
    team_post_levels<Length, Root, Depth - 1>(line, member);
  }
}

// layout: as for the codelets.
template <int Length, int Root>
kernel void dtt_team(device float* out [[buffer(0)]], device const float* in [[buffer(1)]],
                     constant long* layout [[buffer(2)]], constant float* rotations [[buffer(3)]],
                     device const float* factors [[buffer(4)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint simd_group [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  constexpr int kTeam = Length / kSegment;
  constexpr int kTeamsPerGroup = 32 / kTeam;  // lines per SIMD group
  constexpr int kSlice = Length + Length / kSegment;
  threadgroup float slices[kTeamGroups * kTeamsPerGroup * kSlice];

  const int team = int(simd_group) * kTeamsPerGroup + int(lane) / kTeam;
  const int member = int(lane) % kTeam;
  const long lines = layout[5];
  const long wanted = long(group) * kTeamGroups * kTeamsPerGroup + team;
  // A team past the last line transforms the last line again without
  // storing it, so every thread reaches the SIMD-group barriers.
  const bool active = wanted < lines;
  const long line_index = active ? wanted : lines - 1;
  const long in_step = layout[1], out_step = layout[2];
  const bool load_flip = layout[3] != 0, store_flip = layout[4] != 0;
  const int other_dims = int(layout[6]);
  constant long* sizes = layout + 7;
  long in_base, out_base;
  line_bases(line_index, other_dims, sizes, sizes + other_dims, sizes + 2 * other_dims, in_base,
             out_base);
  threadgroup float* line = slices + team * kSlice;

  float x[kSegment];
  if constexpr (Root == kIdct2) {
    // Load through threadgroup memory, gathering each point from where the
    // idct2 nodes' even and odd splits take it from.
#pragma unroll
    for (int i = 0; i < kSegment; ++i) {
      const int point = member + kTeam * i;
      line[padded(point)] =
          factors[point] * in[in_base + (load_flip ? Length - 1 - point : point) * in_step];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int i = 0; i < kSegment; ++i)
      x[i] = line[padded(spine_source<Length, log2_of(kTeam)>(member + kTeam * i))];
    simdgroup_barrier(mem_flags::mem_threadgroup);  // before the transpose reuses the slice
  } else {
#pragma unroll
    for (int i = 0; i < kSegment; ++i) {
      const int point = member + kTeam * i;
      x[i] = factors[point] * in[in_base + (load_flip ? Length - 1 - point : point) * in_step];
    }
  }

  team_pre_levels<Length, Root>(x, member, rotations);

  // Transpose from column layout into segments.
#pragma unroll
  for (int i = 0; i < kSegment; ++i) line[padded(member + kTeam * i)] = x[i];
  simdgroup_barrier(mem_flags::mem_threadgroup);
  {
    const int offset = member * kSegment;
#pragma unroll
    for (int j = 0; j < kSegment; ++j) x[j] = line[padded(offset + j)];
    const int kind = kind_of(Root, log2_of(kTeam), member);
    if (kind == kDct2)
      codelet_dct2<kSegment>(x, rotations);
    else if (kind == kIdct2)
      codelet_idct2<kSegment>(x, rotations);
    else
      codelet_dct4<kSegment>(x, rotations);
    combine_neighbours<Root, log2_of(kTeam) - 1>(x, member);
#pragma unroll
    for (int j = 0; j < kSegment; ++j) line[padded(offset + j)] = x[j];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  team_post_levels<Length, Root>(line, member);

  if (!active) return;
#pragma unroll
  for (int i = 0; i < kSegment; ++i) {
    const int point = member + kTeam * i;
    out[out_base + (store_flip ? Length - 1 - point : point) * out_step] =
        factors[Length + point] * line[padded(point)];
  }
}

#define ORTHEL_TEAM_KERNEL(Length, Root, Name)                                                \
  template [[host_name("dtt_team_" #Length "_" Name)]] kernel void dtt_team<Length, Root>(     \
      device float*, device const float*, constant long*, constant float*, device const float*, \
      uint, uint, uint);
#define ORTHEL_TEAM_KERNELS(Length)          \
  ORTHEL_TEAM_KERNEL(Length, kDct2, "dct2")   \
  ORTHEL_TEAM_KERNEL(Length, kIdct2, "idct2") \
  ORTHEL_TEAM_KERNEL(Length, kDct4, "dct4")

ORTHEL_TEAM_KERNELS(64)
ORTHEL_TEAM_KERNELS(128)
ORTHEL_TEAM_KERNELS(256)
ORTHEL_TEAM_KERNELS(512)
ORTHEL_TEAM_KERNELS(1024)
