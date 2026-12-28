#ifndef AXIOM_GTC_H
#define AXIOM_GTC_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* ABI 10. Caller supplies valid readable arrays and NUL-terminated strings;
   rank-zero shape/axes may be NULL. Results are owned by this library.
   Status: 0 success, 1 invalid input/budget, 2 internal failure,
   3 joint planner search budget exhausted (not an infeasibility result).
   4 serialized output budget exceeded (no partial result).
   5 aggregate parsed coefficient input budget exceeded.
   On error, no result is published. Never pass untrusted raw pointers. */
uint32_t gtc_abi_version(void);
/* Set this thread's serialized output byte limit (excluding the final NUL).
   Default and maximum: 64 MiB. Valid range: 1..64 MiB. Returns previous
   limit, or 0 on invalid input without changing the limit. Callers must
   restore the previous limit when finished. Not a total-memory limit. */
size_t gtc_exchange_output_limit(size_t limit);
/* Set this thread's per-operation coefficient input byte budget, including
   one NUL per parsed string. Default/max 64 MiB; valid 1..64 MiB. Returns
   previous limit, or 0 on invalid input. Counts scalar and bulk strings,
   not dimensions, pointer arrays, GMP allocations or total memory. */
size_t gtc_exchange_input_limit(size_t limit);
/* Joint planner only. Thread-local candidate-pair and retained-state limits;
   state limit also bounds temporary peak keys in each cell. Valid ranges
   1..2000000 and 1..100000 respectively; defaults are their maxima.
   Return previous limit, or zero on invalid input without changing it.
   Status 3 on exhaustion; no partial plan. These are counts, not bytes. */
size_t gtc_exchange_candidate_limit(size_t limit);
size_t gtc_exchange_state_limit(size_t limit);
/* Optional ABI 10 extension. Packed little-endian (left, right, output)
   records use (u16,u16,u32) or (u32,u32,u32). Coefficients and scratch
   use host int64_t. Buffers must not alias. Status 6 requests an exact
   fallback after signed overflow. Scratch is unspecified on any error. */
int gtc_projected_terms_i64(const uint8_t *terms, size_t term_bytes, int compact,
                            const int64_t *a, size_t an, const int64_t *b, size_t bn,
                            int64_t *scratch, size_t outputs);
/* Optional ABI 10 extension for reusable signed integer dot operands.
   Each input starts with width bytes of maximum magnitude, then count
   width-byte magnitudes, all little-endian, followed by count sign bytes (0 or 1).
   Scratch is a sign byte plus minimal little-endian magnitude (zero has just
   the sign byte). All buffers must not alias. On failure *written is zero.
   Limits count products, binary payload bytes, and the proved sum bound. */
int gtc_dot_binary(const uint8_t* a, size_t an, size_t aw,
                   const uint8_t* b, size_t bn, size_t bw, size_t count,
                   uint64_t work, uint8_t* scratch, size_t capacity, size_t* written);
/* Optional compact ABI 10 extension. The width-byte unsigned maximum is
   followed by nz canonical nonzero records: increasing LE u32 index (omitted
   when nz==count), LE u16 (negative flag in top bit, byte length in low
   bits), and minimal LE magnitude. Absent indices are zero. Same proved
   bound, result/scratch, and pointer contract as gtc_dot_binary. */
int gtc_dot_compact(const uint8_t* a, size_t an, size_t aw, size_t anz,
                    const uint8_t* b, size_t bn, size_t bw, size_t bnz, size_t count,
                    uint64_t work, uint8_t* scratch, size_t capacity, size_t* written);
/* Optional ABI 10 scalar extension. Canonical sign + minimal LE magnitude;
   zero is one zero byte. max_bits bounds both inputs and exact product,
   1..16777216. Nonoverlapping caller buffers; *written=0 on failure.
   Input/output transport limits apply; not a physical RAM/CPU budget. */
int gtc_mul_integer(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
                    size_t max_bits,uint8_t* out,size_t capacity,size_t* written);
/* Optional ABI 10 immutable scalar handle. Creation copies canonical bytes;
   on failure *out is NULL. Free exactly once; no concurrent destruction.
   Prepared multiplication charges both original logical input sizes and
   the same bit/output budgets as gtc_mul_integer. Trusted valid handles
   from this library only, nonoverlapping output, *written=0 on failure. */
int gtc_integer_prepare(const uint8_t* data,size_t n,size_t max_bits,void** out);
void gtc_integer_free(void* value);
int gtc_mul_prepared_integer(const void* a,const void* b,size_t max_bits,
                             uint8_t* out,size_t capacity,size_t* written);
/* Optional ABI 10 scalar calls with explicit transport limits (1..64 MiB).
   Override the calling thread's limits for this call and restore them on
   every return. Read-only input operands may alias each other; output and
   written must not alias inputs or each other. Existing scalar semantics. */
int gtc_mul_integer_limited(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t capacity,size_t* written);
int gtc_integer_prepare_limited(const uint8_t* data,size_t n,size_t max_bits,
    size_t max_input,void** out);
int gtc_mul_prepared_integer_limited(const void* a,const void* b,size_t max_bits,
    size_t max_input,size_t max_output,uint8_t* out,size_t capacity,size_t* written);
/* Optional ABI 10 scalar product tree: up to 100000 canonical signed
   binary factors. Empty product is one. Validate all factors including
   after zero. max_bits bounds each input and the exact final result;
   byte ceilings count encoded input/output, not physical allocations.
   Pointer arrays and each input must be readable, output disjoint.
   No partial publication; written zero on failure. TLS restored. */
int gtc_product_integers_limited(const uint8_t* const* data,const size_t* sizes,
    size_t count,size_t max_bits,size_t max_input,size_t max_output,
    uint8_t* out,size_t capacity,size_t* written);
/* Same product contract, opt-in 1..4 total workers per call (including
   caller). Read-only buffers remain valid until all workers join.
   This is not a process-wide thread or physical memory quota. */
int gtc_product_integers_parallel_limited(const uint8_t* const* data,const size_t* sizes,
    size_t count,size_t max_bits,size_t max_input,size_t max_output,size_t workers,
    uint8_t* out,size_t capacity,size_t* written);
/* Optional ABI 10 packed signed-int64 product. Exactly count*8 bytes
   of little-endian two's-complement words; count <= 100000. Each factor
   and final result must fit max_bits. Input budget charges actual 8*count
   bytes; final result uses canonical sign/magnitude encoding. All words
   validated even after zero. Empty product is one. Input may be unaligned;
   output and written must not alias input or each other. Single worker;
   no partial output, written=0 on failure; scoped TLS restored. */
int gtc_product_i64_le_limited(const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t capacity,size_t* written);
/* Optional ABI 10 packed arbitrary-width product. Exactly count records:
   LE uint32 payload length (>=1), then canonical signed scalar payload.
   All framing bytes count toward the input budget. No trailing bytes.
   Values and worker limit checked as in parallel product; output disjoint.
   No partial publication, written=0 on failure; TLS restored. */
int gtc_product_packed_limited(const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,size_t workers,
    uint8_t* out,size_t capacity,size_t* written);
/* Optional ABI 10 reusable signed-int64 product scratch. Create sets hard
   count/bit ceilings, execute can narrow the bit/transport limits. Retains
   GMP storage but no input pointers; prior contents are not securely wiped.
   One caller at a time; synchronize execution/free externally. Trusted
   valid handle only, free exactly once. Same canonical output and exact
   admission as packed int64 product; written=0 on failure; TLS restored.
   Logical budgets are not physical allocator/RSS limits. */
int gtc_product_i64_workspace_create(size_t max_count,size_t max_bits,void** out);
void gtc_product_i64_workspace_free(void* handle);
int gtc_product_i64_workspace_execute(void* handle,const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t capacity,size_t* written);
/* Optional ABI 10 reusable framed arbitrary-width product workspace.
   Same framing and logical budgets as gtc_product_packed_limited, single
   worker, hard count/bit ceilings set at creation. Retains scratch and
   offsets, not input pointers. Valid owned handle, externally serialize
   execute/free; free once. Storage not securely erased. On failure
   *written=0 and output untouched; transport limits restored. */
int gtc_product_wide_workspace_create(size_t max_count,size_t max_bits,void** out);
void gtc_product_wide_workspace_free(void* handle);
int gtc_product_wide_workspace_execute(void* handle,const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t capacity,size_t* written);
/* Optional ABI 10 grouped workspace execution: same owned handle and
   limits as normal wide workspace. Groups equal trimmed magnitudes
   (exact bytes and residual shift), uses exact powers and a bounded
   weighted tree. All original input factors are validated and charged.
   Explicit opt-in; sorting overhead may regress unique inputs. */
int gtc_product_wide_workspace_execute_grouped(void* handle,const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t capacity,size_t* written);
/* Optional ABI 10 adaptive wide product: bounded structural sampling
   selects ordinary or exact grouped execution. Fingerprints are routing
   hints only, never an equality test. Same ownership and limits as wide
   workspace; single worker, no automatic fallback after rejection. */
int gtc_product_wide_workspace_execute_adaptive(void* handle,const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t capacity,size_t* written);
/* Optional ABI 10 explicit factor/exponent products on a wide workspace.
   Each record is LE uint32 payload length, LE uint32 positive exponent,
   then canonical signed-magnitude payload. count counts records, but the
   sum of exponents must fit the workspace's max_count. All framed bytes
   are charged; every base is validated even after zero. No expansion or
   sorting. Same owned handle, single-worker, exact output, no partial
   publication and restored transport limits. */
int gtc_product_wide_workspace_execute_powers(void* handle,const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t capacity,size_t* written);
/* Optional ABI 10 scalar sparse probe. Same canonical scalar and
   resource contract as gtc_mul_integer_limited. For both widths >=4096
   bits, bounded set-bit scan can select exact shifts/additions; otherwise
   or if neither operand qualifies, use the existing GMP route. */
int gtc_mul_integer_sparse_limited(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t capacity,size_t* written);
/* Optional ABI 10 signed-run sparse scalar product. Same admission and
   publication as gtc_mul_integer_limited. Encode a run [l,h) of set
   bits as 2^h-2^l; bounded signed terms, exact shift/add/subtract,
   GMP fallback if neither operand qualifies. No constant-time claim. */
int gtc_mul_integer_signed_sparse_limited(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t capacity,size_t* written);
/* Optional ABI 10 bounded signed sparse-by-sparse convolution. Uses
   non-adjacent signed digits, exact carry and subtraction when both
   representations qualify; otherwise signed-digit Horner/GMP fallback.
   Same scalar admission contract. */
int gtc_mul_integer_convolution_limited(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t capacity,size_t* written);
/* Optional ABI 10 compressed non-adjacent signed-digit multiplication.
   Each input: global sign byte (0/1), then 0..16 records of LE uint32
   exponent and digit sign byte (0=+1, 1=-1). Strictly increasing,
   nonadjacent exponents, highest digit positive, zero is one zero byte.
   Exact factor/result bit limits, actual encoded byte budget, at most
   256 term pairs; dense canonical signed-magnitude output. Both inputs
   validated even for zero. Output/written disjoint from inputs; atomic
   failure, written=0, scoped limits restored. No physical RAM quota. */
int gtc_mul_signed_packed_limited(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t capacity,size_t* written);
/* Optional ABI 10 adaptive wide product with reusable per-worker GMP scratch.
   Workers 1..4. Single owner, serialize calls/free, same limits as adaptive
   execution. Jobs finish before output; worker threads are retained until free. */
int gtc_product_wide_workspace_execute_parallel(void* handle,const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,size_t workers,uint8_t* out,size_t cap,size_t* written);
/* Optional ABI 10 sparse workspace: one owner, serialize execution/free.
   Mode 0: global sign + <=256 canonical NAF records (LE32 exponent,
   sign byte), compressed output in same format; maximum 65536 pairs.
   Mode 1: sorted distinct LE32 degree + signed LE16 coefficient, <=256
   records, degree <=2^24, nonzero coefficients; output sorted LE32
   degree + signed LE64 coefficient (may contain 65536 records).
   max_bits bounds integer mode, not polynomial coefficient/degree.
   Chain uses LE32 length before each NAF operand, <=100000 factors,
   <=1000000 cumulative pairs, <=256 terms per intermediate. Zero is
   one zero byte, empty chain is one. Actual input/output bytes charged.
   Workers 1..4, atomic publication, written=0 on failure; no dense
   materialization in integer mode, no secure erasure or RAM quota.
   Input/output/written disjoint; valid owned handles only. */
int gtc_sparse_arithmetic_create(void** out);
void gtc_sparse_arithmetic_free(void* handle);
int gtc_sparse_arithmetic_execute(void* handle,const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t mode,size_t max_bits,size_t workers,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written);
int gtc_sparse_arithmetic_chain(void* handle,const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t workers,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written);
/* Optional ABI 10 hybrid exact integer multiplication. A tag byte 0
   precedes canonical NAF with <=4096 terms, tag 1 precedes canonical
   dense signed magnitude. Both formats reusable as input. Select sparse
   convolution for <=1000000 pairs, otherwise GMP; dense also selected if
   NAF result exceeds 4096 terms or is larger than dense. Widths <=2^24
   bits, actual encoded byte budgets, atomic failure. Workspace workers
   are retained idle until destruction; do not fork an active workspace.
   Serialize calls/free. Input/output/written disjoint. */
int gtc_sparse_arithmetic_hybrid(void* handle,const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t workers,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written);
/* Optional ABI 10 recompressing hybrid product. Same tagged format and
   limits as hybrid; bounded 64-term NAF probes on dense operands/results,
   sparse Horner for qualifying mixed inputs, no retry after rejection. */
int gtc_sparse_arithmetic_recompress(void* handle,const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t workers,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written);
/* Optional ABI 10 exact-size allocated arithmetic results.
   Caller receives malloc-owned bytes on success and must free using
   gtc_arithmetic_buffer_free. On error: null output, written=0.
   No dense output reservation, computation retry or retained result.
   Inputs and output pointer slots must be disjoint.
   Polynomial: LE32 count then each record has dim LE32 exponents,
   LE32 coefficient payload length, canonical nonzero signed magnitude.
   Sorted distinct exponent tuples, dim 1..16, exponents <=2^31-1,
   <=100000 live terms, <=1000000 pairs, <=2^29 estimated bit work,
   coefficient bit ceiling <=2^24, aggregate coefficient bits <=2^27
   per input and output. Exact arbitrary-precision GMP coefficients. */
int gtc_sparse_arithmetic_owned(void* handle,const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t workers,size_t max_input,size_t max_output,int recompress,uint8_t** out,size_t* written);
int gtc_polynomial_exact_owned(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t dim,size_t max_terms,size_t max_pairs,size_t max_bits,size_t max_input,size_t max_output,uint8_t** out,size_t* written);
void gtc_arithmetic_buffer_free(void* out);
/* Optional CPU neural integer primitives. All arrays contiguous,
   lengths in elements; disjoint input/output storage. Three spatial
   axes, leading singleton axes for 1D/2D; N,C,D,H,W and O,C/groups,KD,KH,KW.
   Symmetric signed int8 weights, activation zero point, int64 output.
   Padding is activation zero point. Work/shape admission before writes.
   Packed INT4 linear uses low nibble first, zero unused high nibble.
   No bias/scale, no GPU or gradient ABI. */
int gtc_neural_conv_i8(const int8_t* x,const int8_t* w,int64_t* y,const size_t* shape,const size_t* kernel,const size_t* stride,const size_t* pad,const size_t* dilation,size_t batch,size_t ci,size_t co,size_t groups,size_t xn,size_t wn,size_t yn,int zero);
int gtc_neural_linear_i4(const int8_t* x,const uint8_t* w,int64_t* y,size_t rows,size_t in,size_t out,size_t xn,size_t wn,size_t yn,int zero);
/* Optional CPU FP64 tied-row linear forward/backward. Contiguous,
   disjoint arrays, lengths in elements; map entries index unique weight
   rows. Gradients are for shared parameters, not independent dense rows.
   Standard floating-point rounding; no higher-order gradient ABI.
   At most 10M elements per array and 200M unique-row dot products' terms. */
int gtc_neural_tied_forward_f64(const double* x,const double* w,const uint32_t* map,double* y,size_t rows,size_t in,size_t unique,size_t out,size_t xn,size_t wn,size_t mn,size_t yn);
int gtc_neural_tied_backward_f64(const double* x,const double* w,const uint32_t* map,const double* dy,double* dx,double* dw,size_t rows,size_t in,size_t unique,size_t out,size_t xn,size_t wn,size_t mn,size_t yn,size_t dxn,size_t dwn);
/* Optional CPU INT8 linear and immutable prepared integer weight plans.
   Native weights copied in 16-output/4-input tiles; INT4 expands to int8
   runtime storage. Plan input width <=65536, 10M padded weight bytes,
   200M terms per execute. Output int64; zero point applies to activations.
   Prepared convolution is ungrouped 1D/2D/3D; bounded 64-patch tiles.
   Disjoint contiguous buffers, valid handles only; no concurrent free.
   Runtime CPU dispatch; GTC_NEURAL_PORTABLE disables intrinsics. */
int gtc_neural_linear_i8(const int8_t* x,const int8_t* w,int64_t* y,size_t rows,size_t in,size_t out,size_t xn,size_t wn,size_t yn,int zero);
int gtc_neural_plan_create(const uint8_t* w,size_t n,size_t o,size_t wn,int bits,void** handle);
void gtc_neural_plan_free(void* handle);
int gtc_neural_plan_execute(const void* handle,const int8_t* x,int64_t* y,size_t rows,size_t xn,size_t yn,int zero);
int gtc_neural_plan_conv(const void* handle,const int8_t* x,int64_t* y,const size_t* shape,const size_t* kernel,const size_t* stride,const size_t* pad,const size_t* dilation,size_t batch,size_t ci,size_t xn,size_t yn,int zero);
/* Bounded nibble-packed runtime weight plans and FP64 attention.
   Valid contiguous disjoint buffers; caller owns lifetime and serializes
   free. Attention buffers have b*m*d, b*n*d, b*n*e, b*m*e elements,
   respectively; gradients match those shapes. Aligned causal m=n.
   No arbitrary masks, dropout or higher derivatives. FP rounding applies. */
int gtc_packed4_create(const uint8_t*w,size_t n,size_t o,size_t wn,void**out);
void gtc_packed4_free(void*p);
size_t gtc_packed4_storage(const void*h);
int gtc_packed4_run(const void*h,const int8_t*x,int64_t*y,size_t rows,size_t xn,size_t yn,int zero);
int gtc_packed4_requant(const void*h,const int8_t*x,const int32_t*bias,int8_t*y,size_t rows,size_t xn,size_t yn,size_t bn,int zero,int output_zero,unsigned shift,int relu);
int gtc_attention64(const double*q,const double*k,const double*v,double*y,size_t b,size_t m,size_t n,size_t d,size_t e,int causal);
int gtc_attention64_backward(const double*q,const double*k,const double*v,const double*dy,double*dq,double*dk,double*dv,size_t b,size_t m,size_t n,size_t d,size_t e,int causal);
/* FP64 1D/2D/3D convolution forward or first-order backward.
   NCDHW, grouped O(C/groups)KDHW; zero padding; contiguous disjoint
   arrays. Leading singleton axes for 1D/2D. In forward dy/dx/dw
   unused; in backward y unused. Explicit logical work limits. */
int gtc_conv64(const double*x,const double*w,const double*dy,double*y,double*dx,double*dw,const size_t*shape,const size_t*kernel,const size_t*stride,const size_t*pad,const size_t*dilation,size_t batch,size_t ci,size_t co,size_t groups,size_t xn,size_t wn,size_t yn,int backward);
/* Exact signed row expansion, contiguous disjoint buffers. ids/signs
   have out entries; signs null means all positive. Reject invalid
   indices, signs or possible INT64_MIN negation before any writes.
   xn=rows*unique, yn=rows*out, each <=10M elements. */
int gtc_neural_signed_gather_i64(const int64_t* x,const int64_t* ids,const int64_t* signs,int64_t* y,size_t rows,size_t unique,size_t out,size_t xn,size_t yn);
/* Whole sequential packed INT4 graph, <=64 layers. All pointers valid
   and disjoint, widths/zeros have layers+1 entries, other arrays layers.
   Caller retains and serializes plans, output published only on success.
   Each layer has the existing packed requantization work limits.
   Causal group attention: contiguous finite FP64 q,k [n,d], v,y [n,e].
   Single sequence/head, no gradients or arbitrary mask; prefix only. */
int gtc_int4_graph(const void* const* plans,const int32_t* const* biases,const size_t* widths,const int* zeros,const unsigned* shifts,const int* relus,size_t layers,const int8_t*x,int8_t*y,size_t rows,size_t xn,size_t yn);
int gtc_causal_group64(const double*q,const double*k,const double*v,double*y,size_t n,size_t d,size_t e,size_t*unique);
int gtc_contract(const size_t *as, size_t ar, const char *const *av, size_t an,
                 const size_t *bs, size_t br, const char *const *bv, size_t bn,
                 const size_t *aa, const size_t *ba, size_t k, uint64_t work,
                 char **out);
/* ABI v2 additional operations. Integer arrays use canonical decimal tokens.
   CRT outputs x, modulus (two lines); bounded recovery outputs one integer.
   Prime field operations require a prime <= 2^31-1. */
int gtc_valuation(const char *x, uint32_t p, int64_t *out);
int gtc_padic_abs(const char *x, uint32_t p, char **out);
int gtc_crt(const char *const *residues, const char *const *moduli,
            size_t count, char **out);
int gtc_crt_recover(const char *const *residues, const char *const *moduli,
                    size_t count, const char *lower, const char *upper, char **out);
/* Unique reduced a/b under 2*A*B < m, 1 <= B < m. Inputs are decimal integers. */
int gtc_rational_reconstruct(const char *residue, const char *modulus,
                             const char *numerator_bound, const char *denominator_bound, char **out);
int gtc_finite_field_rank(const char *const *values, size_t count, size_t rows,
                          size_t cols, uint32_t p, uint64_t work, size_t *out);
/* Entry cap 0 means no cap if constrained == 0. Output: cost, tree expression. */
int gtc_chain_plan(const size_t *dims, size_t count, int constrained,
                   size_t cap, char **out);
/* ABI v4: plan and execute a chain entirely natively. All original input
   entries remain live; temporary matrix entries are counted until released.
   objective: 0 = minimum work, legacy split tie-break; 1 = minimum live entries;
   2 = minimum work under live cap, then minimum peak (bounded Pareto search).
   Schedule tuples (left,right,right_first) retain mathematical operand order.
   Output: work, peak live entries, schedule, then execution result entries.
   Modes 0/1 reject the selected plan if it exceeds the cap. Mode 2 considers
   the cap during planning and rejects if search resources are exhausted.
   Execution checks the multiplication budget before computing. */
int gtc_chain_live_plan(const size_t *dims, size_t count, int objective,
                        size_t live_cap, char **out);
int gtc_chain_execute(const size_t *dims, size_t count,
                      const char *const *values, size_t value_count,
                      int objective, size_t live_cap, uint64_t work, char **out);
/* Small Smith diagonal invariants, not transformation certificates. */
int gtc_smith_invariants(const char *const *values, size_t count, size_t rows,
                         size_t cols, uint64_t work, char **out);
/* Interleaved rational coordinates; output two base-16 numerator/denominator
   strings, to preserve large exact interval endpoints without decimal limits. */
int gtc_planar_cost_interval(const char *const *coordinates, size_t sites,
                             uint64_t dimension, uint32_t precision, char **out);
/* Full bounded Smith form. Output D, U, V, row-major integer lines.
   1..32 rows/columns; logical scan/update and 4096-bit coefficient budgets.
   D = U*A*V; U and V are unimodular. No partial result on rejection. */
int gtc_smith_form(const char *const *values, size_t count, size_t rows,
                   size_t cols, uint64_t work, char **out);
/* Integral truncated p-adic ring Z/p^precision Z. Output canonical residue.
   operation 0 reduce, 1 add, 2 subtract, 3 multiply, 4 inverse, 5 divide.
   y is NULL only for reduce/inverse. Rational inputs must be p-integral;
   inverse/divisor must be a unit. Modulus uses at most 4096 bits. */
int gtc_padic_ring(const char *x, const char *y, uint32_t p, uint32_t precision,
                   int operation, char **out);
/* Bounded Q_p balls. Output valuation, signed absolute precision, unit
   (three decimal lines); p is part of the caller's domain. A zero-containing
   ball is v=N,u=0. Other balls require v<N and canonical p-unit u.
   Operations: 0 add, 1 sub, 2 mul, 3 inv (y=NULL), 4 div.
   Exponents in [-4095,4095], relative modulus at most 4096 bits. */
int gtc_padic_ball(const char *x, uint32_t p, int32_t precision, char **out);
int gtc_padic_ball_op(uint32_t p, int32_t av, int32_t an, const char *au,
                      int32_t bv, int32_t bn, const char *bu, int operation, char **out);
/* Canonical sorted unique nonzero coordinate entries; indices flattened by
   entry then axis. Null coordinates permitted for rank zero or empty input.
   Result lines alternate comma-separated coordinate (empty for scalar) and
   rational value. Cap applies to transient nonzero accumulator entries. */
int gtc_contract_sparse(const size_t *as, size_t ar, const size_t *ai, const char *const *av, size_t an,
                        const size_t *bs, size_t br, const size_t *bi, const char *const *bv, size_t bn,
                        const size_t *aa, const size_t *ba, size_t k, uint64_t work, size_t cap, char **out);
/* Output format: newline-separated canonical rationals in row-major order. */
/* Certified coarse mean directional width bounds, dimension 1..16.
   Input exact rational coordinates, row-major; output two hex rationals. */
int gtc_mean_width_bounds(const char *const *coords, size_t sites, size_t dim, char **out);
/* Exact batched dot products on caller-owned contiguous signed int64 arrays.
   count*width <= 100000; input budget charges both raw arrays in bytes.
   Outputs one decimal integer per row. Buffers must be naturally aligned;
   caller must not mutate during call. */
int gtc_dot_i64_batch(const int64_t *a, const int64_t *b, size_t count, size_t width,
                      uint64_t work, char **out);
/* Optional ABI 10 extension: canonical CSR int64 product. Arrays must be
   readable/writable, aligned and nonoverlapping. Row pointers have m+1/k+1/m+1
   elements; column/value arrays have an/bn/capacity entries. Sorted unique
   nonzero entries required. Status 1 if int64 bound not certified. Binary
   input/output limits include offsets, indices and coefficients. On failure
   all outputs and count unchanged. Insufficient output capacity is status 4. */
int gtc_csr_matmul_i64(size_t m, size_t k, size_t n,
    const uint32_t *ar, const uint32_t *ac, const int64_t *av, size_t an,
    const uint32_t *br, const uint32_t *bc, const int64_t *bv, size_t bn,
    uint64_t work, size_t cap, uint32_t *cr, uint32_t *cc, int64_t *cv,
    size_t capacity, size_t *count);
/* Optional ABI 10 reusable fixed-pattern CSR schedule. Pattern arrays have
   m+1/k+1 offsets and an/bn indices, canonical sorted unique coordinates.
   Copies a bounded schedule (at most 1,000,000 matching products and cap
   symbolic entries). Creation counts pattern bytes, not retained allocation.
   Success publishes a new owned handle and symbolic counts; failure leaves
   all outputs unchanged. Free once; no concurrent free/use. Concurrent
   executions may share an immutable handle with distinct output buffers.
   Execute values follow original pattern order, all nonzero int64 excluding
   INT64_MIN; arithmetic bound independently verified. Requires full symbolic
   support to fit cap, capacity and output bytes even after cancellation.
   Input budget counts numeric arrays; no partial output on failure. All raw
   buffers must be aligned, nonoverlapping as applicable and not concurrently
   modified. Handles and pointer lengths are trusted. */
int gtc_csr_plan_create(size_t m, size_t k, size_t n,
    const uint32_t *ar, const uint32_t *ac, size_t an,
    const uint32_t *br, const uint32_t *bc, size_t bn,
    uint64_t work, size_t cap, void **out, size_t *symbolic_nnz, size_t *products);
int gtc_csr_plan_execute(const void *handle,
    const int64_t *av, size_t an, const int64_t *bv, size_t bn,
    uint64_t work, size_t cap, uint32_t *cr, uint32_t *cc, int64_t *cv,
    size_t capacity, size_t *count);
void gtc_csr_plan_free(void *handle);
/* Optional ABI 10: right-associated CSR matrix chain applied to a dense
   int64 vector. length 1..128; dims has length+1 entries, and rows/cols/
   values/counts each have length entries. Canonical nonzero CSR operands;
   dense vector may contain zeros. Work counts aggregate stored coefficients,
   input bytes count all CSR arrays and vector, output bytes bound one vector
   of the widest dimension. Each stage independently certifies signed-int64
   partial sums. Output is dense, length dims[0]; unchanged on failure.
   All arrays and pointer lengths are trusted; aligned, readable/writable
   as applicable and not modified during execution; output nonoverlapping. */
int gtc_csr_chain_apply_i64(size_t length,const size_t *dims,
    const uint32_t *const *rows,const uint32_t *const *cols,
    const int64_t *const *values,const size_t *counts,
    const int64_t *vector,size_t vector_length,uint64_t work,
    int64_t *out,size_t out_length);
/* Optional ABI 10: owned immutable numeric chain snapshot. Creation
   copies canonical CSR patterns and coefficients; length 1..128. Charges
   original CSR payload and aggregate stored-coefficient work. Returns
   logical retained array bytes (not allocator overhead). Handle and bytes
   unchanged on failure. Execution charges vector input and one widest
   vector of output bytes, rechecks work and exact stage bounds. Dense output
   unchanged on failure. Concurrent execution requires separate outputs;
   never free concurrently. Source arrays may be released after creation.
   All pointers/lengths trusted, aligned, nonoverlapping as applicable and
   not mutated during the call. Free each successful handle once. */
int gtc_csr_chain_plan_create(size_t length,const size_t *dims,
    const uint32_t *const *rows,const uint32_t *const *cols,
    const int64_t *const *values,const size_t *counts,uint64_t work,
    void **handle,size_t *retained_payload);
int gtc_csr_chain_plan_execute(const void *handle,const int64_t *vector,
    size_t vector_length,uint64_t work,int64_t *out,size_t out_length);
void gtc_csr_chain_plan_free(void *handle);
/* Optional ABI 10: batch action of an owned numeric chain on a row-major
   block of 1..128 dense int64 vectors. Element (i,j) is buffer[i*count+j].
   Input/output lengths count all elements. Work counts stored coefficients
   times count. Input bytes charge the entire block; output bytes must cover
   a widest-dimension block; actual scratch allocation is additional.
   All lanes and every intermediate arithmetic stage must be certified;
   failure leaves the entire output unchanged. Handles and buffer lengths
   trusted; aligned, nonoverlapping and not concurrently modified. */
int gtc_csr_chain_plan_execute_batch(const void *handle,
    const int64_t *vectors,size_t vector_count,size_t input_length,
    uint64_t work,int64_t *out,size_t output_length);
/* Optional ABI 10: projected endpoint chain plan. Same creation input as
   dense plan, but input rows are the sorted distinct columns referenced by
   the rightmost matrix (all omitted input coordinates are defined as zero).
   Output rows are the leftmost compact stage's active rows, all rows for
   noncompact stages, or no rows for an empty stage. Structural output may
   contain numeric zeros. Query counts with null buffers and zero capacities,
   then copy coordinates with sufficient capacities. Coordinate copy charges
   logical uint32 output bytes. Handle lifetime as for dense plans; free with
   gtc_csr_chain_plan_free. Dense and projected handles cannot be interchanged.
   Execute charges packed input bytes and max(output rows, intermediate
   scratch slots)*count*8 output bytes; actual two scratch blocks and retained
   allocation not fully charged. Work counts all original coefficients times
   count. All lanes transactional; empty endpoints may use null buffers.
   Raw buffers and count pointers aligned, trusted, nonoverlapping. */
int gtc_csr_chain_projected_create(size_t length,const size_t *dims,
    const uint32_t *const *rows,const uint32_t *const *cols,
    const int64_t *const *values,const size_t *counts,uint64_t work,
    void **handle,size_t *retained_payload);
int gtc_csr_chain_projected_coordinates(const void *handle,
    uint32_t *in,size_t in_capacity,uint32_t *out,size_t out_capacity,
    size_t *in_count,size_t *out_count);
int gtc_csr_chain_projected_execute(const void *handle,
    const int64_t *vectors,size_t vector_count,size_t input_length,
    uint64_t work,int64_t *out,size_t output_length);
/* Optional ABI 10: checked batch execution with explicit scoped logical byte
   limits. `projected` is 0 for ordinary or 1 for projected plans. Caller
   buffers must be aligned, nonoverlapping and writable for output; any failure
   leaves output unchanged. Equivalent to the existing checked execution with
   the two byte limits configured for this call. */
int gtc_csr_chain_execute_batch_bounded(const void *handle,
    const int64_t *vectors,size_t vector_count,size_t input_length,
    uint64_t work,int64_t *out,size_t output_length,int projected,
    size_t input_cap,size_t output_cap);
void gtc_free(char *p);
#ifdef __cplusplus
}
#endif
#endif
