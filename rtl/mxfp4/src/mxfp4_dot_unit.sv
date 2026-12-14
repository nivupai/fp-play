// The MXFP4 block dot-product unit: an exact block dot product followed by
// one fixed-point accumulator update. With a NaN scale the accumulator
// passes through unchanged and only is_nan is meaningful.
//
// dot_quarters and exponent are observation outputs of the first part,
// not clocked stages.
module mxfp4_dot_unit (
    input  logic [127:0] w,
    input  logic [127:0] x,
    input  logic [7:0]   w_scale,
    input  logic [7:0]   x_scale,
    input  logic [47:0] acc_in,
    output logic [47:0] acc_out,
    output logic               is_nan,
    output logic               overflow,
    output logic               inexact,
    output logic [13:0] dot_quarters,
    output logic [9:0]  exponent
);
    logic [47:0] updated;
    logic update_overflow;
    logic update_inexact;

    mxfp4_block_dot dot (
        .w(w),
        .x(x),
        .w_scale(w_scale),
        .x_scale(x_scale),
        .dot_quarters(dot_quarters),
        .exponent(exponent),
        .is_nan(is_nan)
    );

    mxfp4_accumulate accumulate (
        .acc_in(acc_in),
        .dot_quarters(dot_quarters),
        .exponent(exponent),
        .acc_out(updated),
        .overflow(update_overflow),
        .inexact(update_inexact)
    );

    always_comb begin
        acc_out = is_nan ? acc_in : updated;
        overflow = !is_nan && update_overflow;
        inexact = !is_nan && update_inexact;
    end
endmodule
