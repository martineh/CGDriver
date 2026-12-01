function h = double_to_bf16(x)
  % Convert double values to BF16 bit patterns (uint16), with one rounding
  % (to nearest, ties to even) as round_to_bf16.m.  For values in the FP32
  % range, single() and single_to_bf16() are then exact.
  h = single_to_bf16(single(round_to_bf16(x)));
end
