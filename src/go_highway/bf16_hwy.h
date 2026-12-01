// bf16_hwy.h -- BF16 helpers for the Highway kernels (kernels_hwy.c, spmv_hwy.c).
//
// Highway has a bfloat16_t lane type with LoadU/StoreU, PromoteTo and
// DemoteTo, but DemoteTo(float -> bfloat16_t) truncates in Highway 1.0.x (it
// rounds to nearest only from later versions on), and the machines here use
// different versions.  So the conversions are done with integer operations,
// exactly as single_to_bf16.m / bf16_to_single.m and the other backends:
//   BF16 -> FP32  zero-extend the 16-bit pattern and shift it left by 16 (exact)
//   FP32 -> BF16  add 0x7FFF plus the lowest kept bit, keep the upper 16 bits
//                 (round to nearest, ties to even)
//   FP64 -> BF16  round_to_bf16.m on the 64-bit pattern (one rounding), then
//                 FP64 -> FP32 and FP32 -> BF16, both exact for those values
// The results are the same with every Highway version and on every target.
//
// GatherBF16 loads x(cols) of a BF16 vector with aligned 32-bit gathers: for
// each element it gathers the aligned 32-bit word that holds it and keeps
// the right half (little endian: even elements in the low half).  This needs
// no padding, works for any 2-byte-aligned x, and never makes a misaligned
// 32-bit access (some RISC-V cores trap on those).  A word that holds an
// element of x never crosses a page, so the half outside x is harmless.
#ifndef CG_BF16_HWY_H
#define CG_BF16_HWY_H

#include <cstdint>

#include <hwy/highway.h>

static_assert(HWY_IS_LITTLE_ENDIAN, "GatherBF16 assumes little endian");

namespace cg_bf16_hwy {

namespace hn = hwy::HWY_NAMESPACE;

// Lanes(df) BF16 patterns at p -> floats (exact).  df: float tag.
template <class DF>
HWY_INLINE hn::VFromD<DF> LoadBF16(DF df, const uint16_t *p)
{
  const hn::RebindToUnsigned<DF>   du32;
  const hn::Rebind<uint16_t, DF>   du16;
  return hn::BitCast(df, hn::ShiftLeft<16>(hn::PromoteTo(du32, hn::LoadU(du16, p))));
}

// floats -> BF16 patterns stored at p, round to nearest, ties to even
template <class DF>
HWY_INLINE void StoreBF16(DF df, hn::VFromD<DF> v, uint16_t *p)
{
  const hn::RebindToUnsigned<DF>   du32;
  const hn::Rebind<uint16_t, DF>   du16;
  auto       u   = hn::BitCast(du32, v);
  const auto lsb = hn::And(hn::ShiftRight<16>(u), hn::Set(du32, 1u));
  u = hn::Add(hn::Add(u, hn::Set(du32, 0x7FFFu)), lsb);
  hn::StoreU(hn::TruncateTo(du16, hn::ShiftRight<16>(u)), du16, p);
}

// doubles rounded to BF16 precision (round_to_bf16.m), still doubles
template <class DD>
HWY_INLINE hn::VFromD<DD> RoundToBF16(DD dd, hn::VFromD<DD> v)
{
  const hn::RebindToUnsigned<DD> du64;
  auto       u   = hn::BitCast(du64, v);
  const auto lsb = hn::And(hn::ShiftRight<45>(u), hn::Set(du64, uint64_t{1}));
  u = hn::Add(hn::Add(u, hn::Set(du64, (uint64_t{1} << 44) - 1)), lsb);
  u = hn::And(u, hn::Set(du64, ~((uint64_t{1} << 45) - 1)));
  return hn::BitCast(dd, u);
}

// x(idx) of a BF16 vector as floats (exact).  df: float tag; idx: int32
// lanes of RebindToSigned<DF> (column indices).
template <class DF, class VI>
HWY_INLINE hn::VFromD<DF> GatherBF16(DF df, const uint16_t *x, VI idx)
{
  const hn::RebindToUnsigned<DF> du32;
  const hn::RebindToSigned<DF>   di32;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(x);
  const uint32_t *base = reinterpret_cast<const uint32_t *>(addr & ~uintptr_t{3});
  const auto e  = hn::Add(idx, hn::Set(di32, static_cast<int32_t>((addr >> 1) & 1)));
  const auto w  = hn::GatherIndex(du32, base, hn::ShiftRight<1>(e));          // word of each element
  const auto sh = hn::BitCast(du32, hn::ShiftLeft<4>(hn::And(e, hn::Set(di32, 1))));  // 0 or 16
  return hn::BitCast(df, hn::ShiftLeft<16>(hn::Shr(w, sh)));                   // element -> upper half
}

}  // namespace cg_bf16_hwy

#endif
